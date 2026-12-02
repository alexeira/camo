from __future__ import annotations

import json
import logging
import os
import signal
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, replace
from datetime import datetime, timezone

from activity import ActivityEngine, ActivityEvent, Zone, ZoneOccupancy, match_zone
from cats import Cats, load_cats
from detector import CatDetector, CatTracker, CropSampler, classify_cat, decode_jpeg
from motion import (
    ZoneChange,
    ZoneMotionTracker,
    build_compare_image,
    encode_webp,
    is_corrupt_frame,
)
from vlm import VlmVerifier

log = logging.getLogger("camo-vision")

HTTP_TIMEOUT = 5.0


@dataclass(frozen=True)
class Response:
    status: int
    headers: dict[str, str]
    body: bytes


class HttpClient:
    def __init__(self, base_url: str, timeout: float = HTTP_TIMEOUT) -> None:
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout

    def get(self, path: str, params: dict[str, str] | None = None) -> Response:
        return self._send(urllib.request.Request(self._url(path, params)))

    def post_json(self, path: str, params: dict[str, str], payload: dict) -> Response:
        return self._send_json("POST", path, params, payload)

    def put_json(self, path: str, params: dict[str, str], payload: dict) -> Response:
        return self._send_json("PUT", path, params, payload)

    def post_bytes(
        self, path: str, params: dict[str, str], data: bytes, content_type: str = "image/webp"
    ) -> Response:
        request = urllib.request.Request(
            self._url(path, params),
            data=data,
            headers={"Content-Type": content_type},
            method="POST",
        )
        return self._send(request)

    def _send_json(self, method: str, path: str, params: dict[str, str], payload: dict) -> Response:
        request = urllib.request.Request(
            self._url(path, params),
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
            method=method,
        )
        return self._send(request)

    def _url(self, path: str, params: dict[str, str] | None) -> str:
        query = f"?{urllib.parse.urlencode(params)}" if params else ""
        return f"{self._base_url}{path}{query}"

    def _send(self, request: urllib.request.Request) -> Response:
        try:
            with urllib.request.urlopen(request, timeout=self._timeout) as resp:
                return Response(resp.status, dict(resp.headers.items()), resp.read())
        except urllib.error.HTTPError as err:
            with err:
                return Response(err.code, dict(err.headers.items()), err.read())


class VisionWorker:
    def __init__(
        self,
        client,
        detector,
        tracker,
        sampler: CropSampler | None = None,
        activity: ActivityEngine | None = None,
        zones_refresh_seconds: float = 15.0,
        clock=time.monotonic,
        motion: ZoneMotionTracker | None = None,
        vlm: VlmVerifier | None = None,
        webp_quality: int = 75,
        async_vlm: bool = True,
        fallback_motion_events: bool = True,
        occupancy: ZoneOccupancy | None = None,
    ) -> None:
        self._client = client
        self._detector = detector
        self._tracker = tracker
        self._sampler = sampler
        self._activity = activity
        self._zones_refresh_seconds = zones_refresh_seconds
        self._clock = clock
        self._zones: dict[str, list[Zone]] = {}
        self._zones_refreshed_at: float | None = None
        self._last_timestamp: dict[str, str] = {}
        self._server_up: bool | None = None
        self._failing: set[str] = set()
        self._corrupt: set[str] = set()
        self._motion = motion
        self._vlm = vlm
        self._webp_quality = webp_quality
        self._async_vlm = async_vlm
        self._fallback_motion_events = fallback_motion_events
        self._occupancy = occupancy if occupancy is not None else ZoneOccupancy()
        self._occupancy_restored = False
        self._vlm_lock = threading.Lock()
        self._vlm_thread: threading.Thread | None = None

    def close(self, timeout: float = 30.0) -> None:
        with self._vlm_lock:
            thread = self._vlm_thread
        if thread is not None:
            thread.join(timeout)

    def poll_once(self) -> None:
        try:
            status = self._client.get("/api/status")
        except (OSError, urllib.error.URLError) as err:
            self._set_server_state(False, err)
            return
        if status.status != 200:
            self._set_server_state(False, f"status HTTP {status.status}")
            return
        self._set_server_state(True)
        if not self._occupancy_restored:
            self._restore_occupancy()

        try:
            cameras = json.loads(status.body).get("cameras") or []
        except (ValueError, AttributeError):
            log.warning("respuesta de /api/status inválida")
            return
        online = [c["id"] for c in cameras if c.get("online") and c.get("id")]

        self._tracker.prune(online)
        for cam_id in set(self._last_timestamp) - set(online):
            del self._last_timestamp[cam_id]
        self._failing &= set(online)
        self._corrupt &= set(online)
        if self._motion is not None:
            self._motion.prune(online)
        self._refresh_zones()

        for cam_id in online:
            try:
                self._process_camera(cam_id)
            except OSError as err:
                self._set_server_state(False, err)
                return

    def _restore_occupancy(self) -> None:
        self._occupancy_restored = True
        try:
            response = self._client.get("/api/events", {"limit": "200"})
            if response.status != 200:
                log.warning("historial de eventos respondió HTTP %s", response.status)
                return
            history = json.loads(response.body).get("events") or []
        except (OSError, urllib.error.URLError, ValueError, AttributeError) as err:
            log.warning("no se pudo leer el historial para restaurar zonas ocupadas: %s", err)
            return
        self._occupancy.restore(history, datetime.now(timezone.utc))

    def _process_camera(self, cam_id: str) -> None:
        snapshot = self._client.get("/api/snapshot", {"cam": cam_id})
        if snapshot.status != 200:
            return
        timestamp = next(
            (v for k, v in snapshot.headers.items() if k.lower() == "x-camo-timestamp"), ""
        )
        if timestamp and self._last_timestamp.get(cam_id) == timestamp:
            return

        image = None
        try:
            if hasattr(self._detector, "detect_image"):
                image = decode_jpeg(snapshot.body)
                if is_corrupt_frame(image):
                    self._last_timestamp[cam_id] = timestamp
                    if cam_id not in self._corrupt:
                        log.warning("cámara %s: cuadro corrupto descartado", cam_id)
                        self._corrupt.add(cam_id)
                    return
                self._corrupt.discard(cam_id)
                detections = self._detector.detect_image(image)
            else:
                detections = self._detector.detect_jpeg(snapshot.body)
            observations = (
                [classify_cat(image, d) for d in detections] if image is not None else None
            )
        except Exception as err:
            if cam_id not in self._failing:
                log.error("cámara %s: fallo de inferencia: %s", cam_id, err)
                self._failing.add(cam_id)
            return
        self._failing.discard(cam_id)
        self._last_timestamp[cam_id] = timestamp

        if observations is None:
            tracked = self._tracker.update(cam_id, detections)
        else:
            tracked = self._tracker.update(cam_id, detections, observations)
            self._sample_crops(cam_id, image, tracked)

        tracked = self._occupancy.apply(cam_id, tracked, self._zones.get(cam_id, []))
        boxes = [d.to_dict() for d in tracked]
        posted = self._client.post_json("/api/detections", {"cam": cam_id}, {"boxes": boxes})
        if posted.status >= 400:
            log.warning("cámara %s: POST /api/detections respondió HTTP %s", cam_id, posted.status)

        if self._activity is not None and observations is not None:
            self._publish_activity(cam_id, tracked, image)

        if self._motion is not None and image is not None:
            self._track_motion(cam_id, image, tracked)

    def _track_motion(self, cam_id: str, image, tracked) -> None:
        zones = self._zones.get(cam_id, [])
        fresh = self._tracker.fresh_track_ids
        covered = set()
        for det in tracked:
            if det.track_id in fresh:
                zone = match_zone(det, zones)
                if zone is not None:
                    covered.add(zone.id)
        try:
            change = self._motion.update(cam_id, image, zones, covered)
        except Exception as err:
            log.error("cámara %s: fallo del detector de movimiento: %s", cam_id, err)
            return
        if change is not None:
            self._dispatch_zone_change(change)

    def _dispatch_zone_change(self, change: ZoneChange) -> None:
        if not self._async_vlm:
            self._run_zone_change(change)
            return
        with self._vlm_lock:
            if self._vlm_thread is not None and self._vlm_thread.is_alive():
                log.info("cambio en %s descartado: verificación en curso", change.zone.name)
                return
            self._vlm_thread = threading.Thread(
                target=self._run_zone_change, args=(change,), daemon=True, name="camo-vlm"
            )
            self._vlm_thread.start()

    def _run_zone_change(self, change: ZoneChange) -> None:
        try:
            self._handle_zone_change(change)
        except Exception as err:
            log.error("cámara %s: fallo al procesar cambio de zona: %s", change.camera_id, err)

    def _handle_zone_change(self, change: ZoneChange) -> None:
        compare = build_compare_image(change.before_image, change.after_image, change.zone)
        zone = change.zone
        if self._vlm is not None:
            result = self._vlm.verify_zone_change(change.camera_id, zone, compare)
            if result.status == "ok":
                if result.transition == "left":
                    if not zone.exit_action:
                        log.info(
                            "salida de %s descartada: sin frase de salida (%s)",
                            zone.name,
                            result.reason,
                        )
                        return
                    self._post_zone_event(
                        change,
                        compare,
                        ActivityEvent(
                            result.cat,
                            change.camera_id,
                            "vlm_zone_exit",
                            zone.exit_action,
                            zone.name,
                            result.confidence,
                        ),
                    )
                    return
                if result.transition != "entered" or result.cat == "none":
                    log.info("movimiento en %s descartado por VLM: %s", zone.name, result.reason)
                    return
                self._post_zone_event(
                    change,
                    compare,
                    ActivityEvent(
                        result.cat,
                        change.camera_id,
                        "vlm_zone",
                        zone.action or f"Está en {zone.name}.",
                        zone.name,
                        result.confidence,
                    ),
                )
                return
            log.warning("VLM %s en %s: %s", result.status, zone.name, result.reason)
        if self._fallback_motion_events:
            self._post_zone_event(
                change,
                compare,
                ActivityEvent(
                    "gato",
                    change.camera_id,
                    "motion",
                    f"Movimiento en {zone.name}.",
                    zone.name,
                    min(1.0, change.score),
                ),
            )

    def _post_zone_event(self, change: ZoneChange, compare, event: ActivityEvent) -> None:
        prefix = f"{change.camera_id}_{event.cat}"
        event = replace(
            event,
            image_url=self._upload_webp(
                prefix, encode_webp(change.after_image, quality=self._webp_quality)
            ),
            compare_url=self._upload_webp(
                f"{prefix}_compare",
                encode_webp(compare, max_width=compare.width, quality=self._webp_quality),
            ),
        )
        self._post_event(event)

    def _post_event(self, event: ActivityEvent) -> None:
        self._occupancy.record_event(event)
        posted = self._client.post_json("/api/events", {}, event.to_dict())
        if posted.status >= 400:
            log.warning("POST /api/events respondió HTTP %s", posted.status)
        else:
            log.info("evento %s: %s", event.cat, event.text)

    def _upload_webp(self, prefix: str, data: bytes) -> str:
        post_bytes = getattr(self._client, "post_bytes", None)
        if post_bytes is None:
            return ""
        try:
            response = post_bytes("/api/media", {"prefix": prefix}, data)
            if not 200 <= response.status < 300:
                log.warning("POST /api/media respondió HTTP %s", response.status)
                return ""
            return str(json.loads(response.body).get("url", ""))
        except Exception as err:
            log.warning("no se pudo subir la imagen %s: %s", prefix, err)
            return ""

    def _refresh_zones(self) -> None:
        if self._activity is None and self._motion is None:
            return
        now = self._clock()
        if (
            self._zones_refreshed_at is not None
            and now - self._zones_refreshed_at < self._zones_refresh_seconds
        ):
            return
        self._zones_refreshed_at = now
        try:
            response = self._client.get("/api/zones")
            if response.status != 200:
                return
            by_camera: dict[str, list[Zone]] = {}
            for item in json.loads(response.body).get("zones") or []:
                zone = Zone.from_dict(item)
                by_camera.setdefault(zone.camera_id, []).append(zone)
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as err:
            log.warning("no se pudieron refrescar las zonas: %s", err)
            return
        self._zones = by_camera

    def _publish_activity(self, cam_id: str, tracked, image=None) -> None:
        fresh = self._tracker.fresh_track_ids
        seen = [d for d in tracked if d.track_id in fresh]
        try:
            events = self._activity.process(cam_id, seen, self._zones.get(cam_id, []))
        except Exception as err:
            log.error("cámara %s: fallo del motor de actividad: %s", cam_id, err)
            return
        if not events:
            return
        image_url, compare_url = self._upload_capture(cam_id, events, image)
        for event in events:
            self._post_event(replace(event, image_url=image_url, compare_url=compare_url))

    def _upload_capture(self, cam_id: str, events: list[ActivityEvent], image) -> tuple[str, str]:
        if image is None:
            return "", ""
        prefix = f"{cam_id}_{events[0].cat}"
        image_url = self._upload_webp(prefix, encode_webp(image, quality=self._webp_quality))
        zone = next((z for z in self._zones.get(cam_id, []) if z.name == events[0].zone), None)
        baseline = self._motion.get_baseline(cam_id) if self._motion is not None else None
        if zone is None or baseline is None:
            return image_url, ""
        compare = build_compare_image(baseline, image, zone)
        compare_url = self._upload_webp(
            f"{prefix}_compare",
            encode_webp(compare, max_width=compare.width, quality=self._webp_quality),
        )
        return image_url, compare_url

    def _sample_crops(self, cam_id: str, image, tracked) -> None:
        if self._sampler is None:
            return
        fresh = self._tracker.fresh_track_ids
        for det in tracked:
            if det.track_id in fresh:
                self._sampler.maybe_save(cam_id, det.label, image, det)

    def _set_server_state(self, up: bool, reason: object = None) -> None:
        if self._server_up == up:
            return
        self._server_up = up
        if up:
            log.info("camo-server disponible")
        else:
            log.warning("camo-server no disponible: %s", reason)


def load_config(env=os.environ) -> dict:
    return {
        "server_url": env.get("CAMO_SERVER_URL", "http://127.0.0.1:8080"),
        "model_path": env.get("CAMO_MODEL_PATH", "/var/lib/camo/models/yolo11s.onnx"),
        "conf_threshold": float(env.get("CAMO_CONF_THRESHOLD", "0.25")),
        "iou_threshold": float(env.get("CAMO_IOU_THRESHOLD", "0.45")),
        "poll_interval": float(env.get("CAMO_POLL_INTERVAL", "0.35")),
        "hold_seconds": float(env.get("CAMO_HOLD_SECONDS", "1.0")),
        "ort_threads": int(env.get("CAMO_ORT_THREADS", "2")),
        "crop_dir": env.get("CAMO_CROP_DIR", ""),
        "motion_enabled": _flag(env.get("CAMO_MOTION_ENABLED", "0")),
        "vlm_enabled": _flag(env.get("CAMO_VLM_ENABLED", "0")),
        "vlm_base_url": env.get("CAMO_VLM_BASE_URL", ""),
        "vlm_model": env.get("CAMO_VLM_MODEL", ""),
        "vlm_api_key": env.get("CAMO_VLM_API_KEY", ""),
        "vlm_daily_limit": int(env.get("CAMO_VLM_DAILY_LIMIT", "80")),
        "vlm_max_tokens": int(env.get("CAMO_VLM_MAX_TOKENS", "1500")),
        "vlm_timeout": float(env.get("CAMO_VLM_TIMEOUT", "25")),
        "vlm_min_interval": float(env.get("CAMO_VLM_MIN_INTERVAL", "30")),
        "cats_path": env.get("CAMO_CATS_PATH", "/etc/camo/cats.json"),
    }


def _flag(value: str) -> bool:
    return value.strip().lower() in ("1", "true", "yes", "on")


def build_vlm(config: dict, cats: Cats = Cats()) -> VlmVerifier | None:
    if not config["vlm_enabled"]:
        return None
    if not (config["vlm_base_url"] and config["vlm_model"]):
        log.warning("VLM habilitado sin CAMO_VLM_BASE_URL o CAMO_VLM_MODEL: desactivado")
        return None
    if not config["motion_enabled"]:
        log.warning("VLM habilitado sin CAMO_MOTION_ENABLED: no recibirá cambios de zona")
    return VlmVerifier(
        config["vlm_base_url"],
        config["vlm_model"],
        api_key=config["vlm_api_key"],
        timeout=config["vlm_timeout"],
        max_tokens=config["vlm_max_tokens"],
        daily_limit=config["vlm_daily_limit"],
        min_interval=config["vlm_min_interval"],
        cats=cats,
    )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = load_config()
    cats = load_cats(config["cats_path"])
    log.info("gatos identificados: %s", ", ".join(cats.ids) or "ninguno")
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())

    detector = CatDetector(
        config["model_path"],
        conf_threshold=config["conf_threshold"],
        iou_threshold=config["iou_threshold"],
        num_threads=config["ort_threads"],
    )
    worker = VisionWorker(
        HttpClient(config["server_url"]),
        detector,
        CatTracker(config["hold_seconds"], cats=cats),
        CropSampler(config["crop_dir"]),
        ActivityEngine(cats=cats),
        motion=ZoneMotionTracker() if config["motion_enabled"] else None,
        vlm=build_vlm(config, cats),
        occupancy=ZoneOccupancy(cats),
    )
    log.info("worker iniciado: %s, modelo %s", config["server_url"], config["model_path"])
    while not stop.is_set():
        started = time.monotonic()
        worker.poll_once()
        remaining = config["poll_interval"] - (time.monotonic() - started)
        if remaining > 0:
            stop.wait(remaining)
    worker.close()
    log.info("worker detenido")


if __name__ == "__main__":
    main()
