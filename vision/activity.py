from __future__ import annotations

import logging
import math
import re
import time
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from typing import Callable

from cats import GENERIC, Cats
from detector import Detection

log = logging.getLogger("camo-vision")

FOOT_FRACTION = 0.78
OVERLAP_MIN = 0.25
EXIT_SECONDS = 3.0
REST_GRACE_SECONDS = 10.0
REST_KEY = "rest"


@dataclass(frozen=True)
class Zone:
    id: str
    camera_id: str
    name: str
    action: str
    x1: float
    y1: float
    x2: float
    y2: float
    exit_action: str = ""

    @classmethod
    def from_dict(cls, data: dict) -> Zone:
        return cls(
            id=str(data["id"]),
            camera_id=str(data["cameraId"]),
            name=str(data.get("name", "")),
            action=str(data.get("action", "")),
            x1=float(data["x1"]),
            y1=float(data["y1"]),
            x2=float(data["x2"]),
            y2=float(data["y2"]),
            exit_action=str(data.get("exitAction", "")),
        )

    def to_dict(self) -> dict:
        data = {
            "id": self.id,
            "cameraId": self.camera_id,
            "name": self.name,
            "action": self.action,
            "x1": self.x1,
            "y1": self.y1,
            "x2": self.x2,
            "y2": self.y2,
        }
        if self.exit_action:
            data["exitAction"] = self.exit_action
        return data

    def area(self) -> float:
        return (self.x2 - self.x1) * (self.y2 - self.y1)


@dataclass(frozen=True)
class ActivityEvent:
    cat: str
    camera_id: str
    kind: str
    text: str
    zone: str = ""
    confidence: float = 0.0
    image_url: str = ""
    compare_url: str = ""

    def to_dict(self) -> dict:
        data = {
            "cat": self.cat,
            "cameraId": self.camera_id,
            "kind": self.kind,
            "text": self.text,
            "zone": self.zone,
            "confidence": round(self.confidence, 3),
        }
        if self.image_url:
            data["imageUrl"] = self.image_url
        if self.compare_url:
            data["compareUrl"] = self.compare_url
        return data


def _intersection(box: Detection, zone: Zone) -> float:
    width = min(box.x2, zone.x2) - max(box.x1, zone.x1)
    height = min(box.y2, zone.y2) - max(box.y1, zone.y1)
    return max(0.0, width) * max(0.0, height)


def match_zone(box: Detection, zones: list[Zone]) -> Zone | None:
    cx = (box.x1 + box.x2) / 2
    foot_y = box.y1 + FOOT_FRACTION * (box.y2 - box.y1)
    box_area = (box.x2 - box.x1) * (box.y2 - box.y1)

    def best(candidates: list[Zone]) -> Zone | None:
        if not candidates:
            return None
        return max(candidates, key=lambda z: (_intersection(box, z), -z.area()))

    containing = [z for z in zones if z.x1 <= cx <= z.x2 and z.y1 <= foot_y <= z.y2]
    if containing:
        return best(containing)
    if box_area <= 0:
        return None
    return best([z for z in zones if _intersection(box, z) / box_area >= OVERLAP_MIN])


ENTRY_KINDS = ("zone", "vlm_zone")
EXIT_KINDS = ("zone_exit", "vlm_zone_exit")
RESTORE_WINDOW = timedelta(hours=12)


def _parse_timestamp(raw: str) -> datetime | None:
    # The Go server writes nanoseconds; fromisoformat accepts at most microseconds.
    trimmed = re.sub(r"(\.\d{6})\d+", r"\1", raw.strip()).replace("Z", "+00:00")
    try:
        parsed = datetime.fromisoformat(trimmed)
    except ValueError:
        return None
    return parsed if parsed.tzinfo is not None else None


@dataclass
class _Occupant:
    cat: str
    since: float
    outside_since: float | None = None
    outside_seen_at: float = 0.0


class ZoneOccupancy:
    """El gato que entró a una zona y no salió fija la identidad de lo que se
    detecta ahí: YOLO pierde al gato chico contra el fondo y el color del cuadro miente."""

    def __init__(self, cats: Cats = Cats(), clock: Callable[[], float] = time.monotonic) -> None:
        self._cats = cats
        self._clock = clock
        self._occupants: dict[tuple[str, str], _Occupant] = {}

    def record_event(self, event: ActivityEvent) -> None:
        self._record(event.kind, event.camera_id, event.zone, event.cat)

    def restore(self, history: list[dict], now: datetime) -> None:
        recent: list[tuple[datetime, dict]] = []
        for item in history:
            created = _parse_timestamp(str(item.get("createdAt", "")))
            if created is not None and now - created <= RESTORE_WINDOW:
                recent.append((created, item))
        for _, item in sorted(recent, key=lambda pair: pair[0]):
            self._record(
                str(item.get("kind", "")),
                str(item.get("cameraId", "")),
                str(item.get("zone", "")),
                str(item.get("cat", "")),
            )

    def _record(self, kind: str, cam_id: str, zone_name: str, cat: str) -> None:
        if kind in ENTRY_KINDS:
            self.occupy(cam_id, zone_name, cat)
        elif kind in EXIT_KINDS:
            self.release(cam_id, zone_name, cat)

    def occupy(self, cam_id: str, zone_name: str, cat: str) -> None:
        if not zone_name or cat not in self._cats.ids:
            return
        key = (cam_id, zone_name)
        current = self._occupants.get(key)
        if current is not None and current.cat == cat:
            return
        self._occupants[key] = _Occupant(cat, self._clock())
        log.info("zona %s ocupada por %s", zone_name, cat)

    def release(self, cam_id: str, zone_name: str, cat: str) -> None:
        key = (cam_id, zone_name)
        current = self._occupants.get(key)
        if current is None or current.cat != cat:
            return
        del self._occupants[key]
        log.info(
            "zona %s libre tras %.0f s: %s salió",
            zone_name,
            self._clock() - current.since,
            cat,
        )

    def apply(
        self, cam_id: str, detections: list[Detection], zones: list[Zone]
    ) -> list[Detection]:
        now = self._clock()
        labelled: list[Detection] = []
        for det in detections:
            zone = match_zone(det, zones)
            occupant = self._occupants.get((cam_id, zone.name)) if zone is not None else None
            if occupant is not None:
                occupant.outside_since = None
                labelled.append(det if det.label == occupant.cat else self._as(det, occupant.cat))
                continue
            occupied = self._occupied_by(det.label)
            if occupied is None:
                labelled.append(det)
                continue
            occupant = self._occupants[occupied]
            if self._moved_away(occupant, now):
                del self._occupants[occupied]
                log.info("zona %s libre: %s se movió fuera", occupied[1], occupant.cat)
                labelled.append(det)
                continue
            labelled.append(self._as(det, self._other_cat(det.label)))
        return labelled

    def _occupied_by(self, cat: str) -> tuple[str, str] | None:
        return next((key for key, item in self._occupants.items() if item.cat == cat), None)

    def _moved_away(self, occupant: _Occupant, now: float) -> bool:
        if occupant.outside_since is None or now - occupant.outside_seen_at > EXIT_SECONDS:
            occupant.outside_since = now
        occupant.outside_seen_at = now
        return now - occupant.outside_since >= EXIT_SECONDS

    def _other_cat(self, cat: str) -> str:
        others = [other for other in self._cats.ids if other != cat]
        return others[0] if len(others) == 1 else GENERIC

    def _as(self, det: Detection, label: str) -> Detection:
        return replace(det, label=label, color=self._cats.color(label))


@dataclass
class _CatState:
    last_camera: str | None = None
    last_seen_at: float | None = None
    active_zone: str | None = None
    outside_since: float | None = None
    pending_zone: str | None = None
    pending_since: float = 0.0
    pending_cam: str | None = None
    pending_cam_since: float = 0.0
    pending_cam_kind: str = ""
    still_anchor: tuple[float, float] | None = None
    still_since: float = 0.0
    cooldowns: dict[str, float] = field(default_factory=dict)
    exit_cooldowns: dict[str, float] = field(default_factory=dict)

    def reset_zone_tracking(self) -> None:
        self.active_zone = None
        self.outside_since = None
        self.pending_zone = None


class ActivityEngine:
    def __init__(
        self,
        dwell_seconds: float = 2.0,
        seen_dwell_seconds: float = 1.5,
        cooldown_seconds: float = 180.0,
        away_reset_seconds: float = 300.0,
        rest_seconds: float = 300.0,
        rest_cooldown_seconds: float = 1800.0,
        rest_move_threshold: float = 0.04,
        clock: Callable[[], float] = time.monotonic,
        cats: Cats = Cats(),
    ) -> None:
        self._identified = cats.ids
        self._dwell = dwell_seconds
        self._seen_dwell = seen_dwell_seconds
        self._cooldown = cooldown_seconds
        self._away_reset = away_reset_seconds
        self._rest = rest_seconds
        self._rest_cooldown = rest_cooldown_seconds
        self._rest_move = rest_move_threshold
        self._clock = clock
        self._cats: dict[str, _CatState] = {}

    def process(
        self, cam_id: str, detections: list[Detection], zones: list[Zone]
    ) -> list[ActivityEvent]:
        now = self._clock()
        best: dict[str, Detection] = {}
        for det in detections:
            if det.label in self._identified and (
                det.label not in best or det.confidence > best[det.label].confidence
            ):
                best[det.label] = det

        events: list[ActivityEvent] = []
        for cat in self._identified:
            if cat in best:
                events.extend(self._process_cat(cat, cam_id, best[cat], zones, now))
        return events

    def _process_cat(
        self, cat: str, cam_id: str, det: Detection, zones: list[Zone], now: float
    ) -> list[ActivityEvent]:
        st = self._cats.setdefault(cat, _CatState())
        events: list[ActivityEvent] = []
        gap = math.inf if st.last_seen_at is None else now - st.last_seen_at
        away = gap >= self._away_reset

        if gap >= EXIT_SECONDS:
            st.reset_zone_tracking()
            st.pending_cam = None
        if gap > REST_GRACE_SECONDS:
            st.still_anchor = None

        if st.pending_cam != cam_id:
            if st.last_camera == cam_id and not away:
                st.pending_cam = None
            else:
                st.pending_cam = cam_id
                st.pending_cam_since = now
                st.pending_cam_kind = "seen" if st.last_camera is None or away else "camera_change"
                st.reset_zone_tracking()
                st.still_anchor = None

        zone = match_zone(det, zones)
        zone_events = self._track_zone(cat, cam_id, det, zone, zones, st, now)
        if zone_events:
            events.extend(zone_events)
            if st.pending_cam == cam_id:
                st.last_camera, st.pending_cam = cam_id, None

        if st.pending_cam == cam_id and self._announce_due(st, zone, now):
            events.append(self._announcement(cat, cam_id, det, st))
            st.last_camera, st.pending_cam = cam_id, None

        if st.last_camera == cam_id:
            rest_event = self._track_rest(cat, cam_id, det, zone, st, now)
            if rest_event is not None:
                events.append(rest_event)

        st.last_seen_at = now
        return events

    def _announce_due(self, st: _CatState, zone: Zone | None, now: float) -> bool:
        if now - st.pending_cam_since < self._seen_dwell:
            return False
        zone_settling = (
            zone is not None
            and st.pending_zone == zone.id
            and now - st.pending_since < self._dwell
        )
        return not zone_settling

    @staticmethod
    def _announcement(cat: str, cam_id: str, det: Detection, st: _CatState) -> ActivityEvent:
        text = f"Apareció en {cam_id}." if st.pending_cam_kind == "seen" else f"Pasó a {cam_id}."
        return ActivityEvent(cat, cam_id, st.pending_cam_kind, text, confidence=det.confidence)

    def _track_zone(
        self,
        cat: str,
        cam_id: str,
        det: Detection,
        zone: Zone | None,
        zones: list[Zone],
        st: _CatState,
        now: float,
    ) -> list[ActivityEvent]:
        if zone is None:
            st.pending_zone = None
            return self._track_exit(cat, cam_id, det, zones, st, now)
        if zone.id == st.active_zone:
            st.outside_since = None
            st.pending_zone = None
            return []
        events: list[ActivityEvent] = []
        if st.active_zone is not None:
            events.extend(self._track_exit(cat, cam_id, det, zones, st, now))
        if st.pending_zone != zone.id:
            st.pending_zone, st.pending_since = zone.id, now
        if now - st.pending_since < self._dwell:
            return events

        st.active_zone, st.outside_since, st.pending_zone = zone.id, None, None
        if st.cooldowns.get(zone.id, -math.inf) > now:
            return events
        st.cooldowns[zone.id] = now + self._cooldown
        text = zone.action or f"Está en {zone.name}."
        events.append(
            ActivityEvent(cat, cam_id, "zone", text, zone=zone.name, confidence=det.confidence)
        )
        return events

    def _track_exit(
        self,
        cat: str,
        cam_id: str,
        det: Detection,
        zones: list[Zone],
        st: _CatState,
        now: float,
    ) -> list[ActivityEvent]:
        if st.active_zone is None:
            return []
        if st.outside_since is None:
            st.outside_since = now
            return []
        if now - st.outside_since < EXIT_SECONDS:
            return []
        zone_id = st.active_zone
        st.active_zone, st.outside_since = None, None
        zone = next((z for z in zones if z.id == zone_id), None)
        if zone is None or not zone.exit_action:
            return []
        if st.exit_cooldowns.get(zone_id, -math.inf) > now:
            return []
        st.exit_cooldowns[zone_id] = now + self._cooldown
        return [
            ActivityEvent(
                cat,
                cam_id,
                "zone_exit",
                zone.exit_action,
                zone=zone.name,
                confidence=det.confidence,
            )
        ]

    def _track_rest(
        self, cat: str, cam_id: str, det: Detection, zone: Zone | None, st: _CatState, now: float
    ) -> ActivityEvent | None:
        center = ((det.x1 + det.x2) / 2, (det.y1 + det.y2) / 2)
        if st.still_anchor is None or math.dist(center, st.still_anchor) >= self._rest_move:
            st.still_anchor, st.still_since = center, now
            return None
        if now - st.still_since < self._rest or st.cooldowns.get(REST_KEY, -math.inf) > now:
            return None
        st.cooldowns[REST_KEY] = now + self._rest_cooldown
        place = zone.name if zone is not None else cam_id
        return ActivityEvent(
            cat,
            cam_id,
            "resting",
            f"Descansando en {place}.",
            zone=zone.name if zone is not None else "",
            confidence=det.confidence,
        )
