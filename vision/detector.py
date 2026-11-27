from __future__ import annotations

import io
import logging
import math
import os
import re
import time
from dataclasses import asdict, dataclass
from typing import Callable

import numpy as np
from PIL import Image

from cats import DEFAULT_COLOR, GENERIC, PROFILE_GREY, PROFILE_ORANGE, Cats

log = logging.getLogger("camo-vision")

NUM_FEATURES = 84
COCO_CAT = 15
COCO_DOG = 16
COCO_PET_CLASSES = (COCO_CAT, COCO_DOG)
PAD_COLOR = 114


@dataclass(frozen=True)
class Detection:
    label: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float
    color: str = DEFAULT_COLOR
    track_id: str = ""

    def to_dict(self) -> dict:
        data = asdict(self)
        track_id = data.pop("track_id")
        if track_id:
            data["trackId"] = track_id
        return data


def letterbox(
    image_rgb: np.ndarray, size: int | tuple[int, int] = 640
) -> tuple[np.ndarray, float, float, float]:
    target_h, target_w = (size, size) if isinstance(size, int) else size
    height, width = image_rgb.shape[:2]
    scale = min(target_w / width, target_h / height)
    new_w = max(1, round(width * scale))
    new_h = max(1, round(height * scale))
    resized = np.asarray(
        Image.fromarray(image_rgb).resize((new_w, new_h), Image.BILINEAR), dtype=np.uint8
    )
    canvas = np.full((target_h, target_w, 3), PAD_COLOR, dtype=np.uint8)
    pad_x = (target_w - new_w) // 2
    pad_y = (target_h - new_h) // 2
    canvas[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized
    tensor = canvas.astype(np.float32) / 255.0
    tensor = np.ascontiguousarray(tensor.transpose(2, 0, 1)[None])
    return tensor, scale, float(pad_x), float(pad_y)


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / union) if union > 0 else 0.0


def _nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> list[int]:
    kept: list[int] = []
    for idx in np.argsort(-scores):
        if all(_iou(boxes[idx], boxes[k]) <= iou_threshold for k in kept):
            kept.append(int(idx))
    return kept


def parse_yolo_output(
    output: np.ndarray,
    img_w: int,
    img_h: int,
    scale: float,
    pad_x: float,
    pad_y: float,
    *,
    class_ids: tuple[int, ...] = COCO_PET_CLASSES,
    class_id: int | None = None,
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.45,
    label: str = GENERIC,
    color: str = DEFAULT_COLOR,
) -> list[Detection]:
    preds = np.squeeze(np.asarray(output, dtype=np.float32), axis=0) if output.ndim == 3 else np.asarray(output, dtype=np.float32)
    if preds.ndim != 2:
        raise ValueError(f"salida YOLO con forma inesperada: {output.shape}")
    if preds.shape[0] == NUM_FEATURES:
        preds = preds.T
    elif preds.shape[1] != NUM_FEATURES:
        raise ValueError(f"salida YOLO sin eje de {NUM_FEATURES} features: {output.shape}")

    ids = (class_id,) if class_id is not None else class_ids
    scores = preds[:, [4 + c for c in ids]].max(axis=1)
    keep = scores >= conf_threshold
    preds, scores = preds[keep], scores[keep]
    if preds.shape[0] == 0:
        return []

    cx, cy, w, h = preds[:, 0], preds[:, 1], preds[:, 2], preds[:, 3]
    x1 = (cx - w / 2 - pad_x) / scale
    y1 = (cy - h / 2 - pad_y) / scale
    x2 = (cx + w / 2 - pad_x) / scale
    y2 = (cy + h / 2 - pad_y) / scale
    boxes = np.stack(
        [
            np.clip(x1 / img_w, 0.0, 1.0),
            np.clip(y1 / img_h, 0.0, 1.0),
            np.clip(x2 / img_w, 0.0, 1.0),
            np.clip(y2 / img_h, 0.0, 1.0),
        ],
        axis=1,
    )

    valid = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
    boxes, scores = boxes[valid], scores[valid]

    return [
        Detection(label, float(scores[i]), *(float(v) for v in boxes[i]), color=color)
        for i in _nms(boxes, scores, iou_threshold)
    ]


def decode_jpeg(jpeg_bytes: bytes) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(jpeg_bytes)).convert("RGB"))


class CatDetector:
    def __init__(
        self,
        model_path: str,
        *,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        num_threads: int = 2,
        label: str = GENERIC,
        color: str = DEFAULT_COLOR,
    ) -> None:
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = num_threads
        options.inter_op_num_threads = 1
        self._session = ort.InferenceSession(
            model_path, sess_options=options, providers=["CPUExecutionProvider"]
        )
        model_input = self._session.get_inputs()[0]
        self._input_name = model_input.name
        height, width = model_input.shape[2:4]
        self._input_size = (
            (height, width)
            if isinstance(height, int) and isinstance(width, int) and height > 0 and width > 0
            else (640, 640)
        )
        self._conf_threshold = conf_threshold
        self._iou_threshold = iou_threshold
        self._label = label
        self._color = color

    def detect_jpeg(self, jpeg_bytes: bytes) -> list[Detection]:
        return self.detect_image(decode_jpeg(jpeg_bytes))

    def detect_image(self, image_rgb: np.ndarray) -> list[Detection]:
        img_h, img_w = image_rgb.shape[:2]
        tensor, scale, pad_x, pad_y = letterbox(image_rgb, self._input_size)
        output = self._session.run(None, {self._input_name: tensor})[0]
        return parse_yolo_output(
            output,
            img_w,
            img_h,
            scale,
            pad_x,
            pad_y,
            conf_threshold=self._conf_threshold,
            iou_threshold=self._iou_threshold,
            label=self._label,
            color=self._color,
        )


class DetectionSmoother:
    def __init__(self, hold_seconds: float = 1.5, clock: Callable[[], float] = time.monotonic) -> None:
        self._hold_seconds = hold_seconds
        self._clock = clock
        self._last: dict[str, tuple[float, list[Detection]]] = {}

    def update(self, cam_id: str, detections: list[Detection]) -> list[Detection]:
        now = self._clock()
        if detections:
            self._last[cam_id] = (now, detections)
            return detections
        held = self._last.get(cam_id)
        if held is not None and now - held[0] <= self._hold_seconds:
            return held[1]
        self._last.pop(cam_id, None)
        return []

    def prune(self, active_ids) -> None:
        active = set(active_ids)
        for cam_id in [c for c in self._last if c not in active]:
            del self._last[cam_id]


ORANGE_HUE_RANGE = (8.0, 48.0)
INTERIOR_RADIUS = 0.42
MIN_CROP_SIDE = 12
WB_GAIN_RANGE = (0.70, 1.45)
WB_STRIDE = 4


def _white_balance_gains(image_rgb: np.ndarray) -> np.ndarray:
    pixels = image_rgb[::WB_STRIDE, ::WB_STRIDE].reshape(-1, 3).astype(np.float32)
    lum = pixels @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    usable = pixels[(lum > 20) & (lum < 245)]
    means = (usable if usable.shape[0] else pixels).mean(axis=0)
    gains = means.mean() / np.maximum(means, 1e-6)
    return np.clip(gains, *WB_GAIN_RANGE)


def _rgb_to_hue_sat_val(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    scaled = rgb / 255.0
    r, g, b = scaled[:, 0], scaled[:, 1], scaled[:, 2]
    top = scaled.max(axis=1)
    delta = top - scaled.min(axis=1)
    safe = np.where(delta > 0, delta, 1.0)
    hue = np.where(
        top == r,
        ((g - b) / safe) % 6.0,
        np.where(top == g, (b - r) / safe + 2.0, (r - g) / safe + 4.0),
    )
    hue = np.where(delta > 0, hue * 60.0, 0.0) % 360.0
    sat = np.where(top > 0, delta / np.where(top > 0, top, 1.0), 0.0)
    return hue, sat, top


def classify_cat(
    image_rgb: np.ndarray,
    box: Detection,
    *,
    orange_threshold: float = 0.06,
    grey_threshold: float = 0.22,
) -> tuple[str, float]:
    img_h, img_w = image_rgb.shape[:2]
    x1, x2 = int(round(box.x1 * img_w)), int(round(box.x2 * img_w))
    y1, y2 = int(round(box.y1 * img_h)), int(round(box.y2 * img_h))
    if x2 - x1 < MIN_CROP_SIDE or y2 - y1 < MIN_CROP_SIDE:
        return GENERIC, 0.0

    crop = image_rgb[y1:y2, x1:x2].astype(np.float32)
    crop_h, crop_w = crop.shape[:2]
    ys, xs = np.mgrid[0:crop_h, 0:crop_w]
    nx = (xs + 0.5) / crop_w - 0.5
    ny = (ys + 0.5) / crop_h - 0.5
    inside = (nx / INTERIOR_RADIUS) ** 2 + (ny / INTERIOR_RADIUS) ** 2 <= 1.0
    if not inside.any():
        return GENERIC, 0.0

    balanced = np.clip(crop[inside] * _white_balance_gains(image_rgb), 0.0, 255.0)
    hue, sat, val = _rgb_to_hue_sat_val(balanced)
    r, g, b = balanced[:, 0], balanced[:, 1], balanced[:, 2]

    orange = (
        (hue >= ORANGE_HUE_RANGE[0])
        & (hue <= ORANGE_HUE_RANGE[1])
        & (sat >= 0.24)
        & (val >= 0.22)
        & (r - g >= 8)
        & (r - b >= 18)
    )
    grey = (val >= 0.14) & (val <= 0.62) & (sat <= 0.18) & (np.abs(r - b) <= 18)
    orange_ratio = float(orange.mean())
    grey_ratio = float(grey.mean())
    p90_rb = float(np.percentile(r - b, 90))

    if orange_ratio >= orange_threshold and p90_rb >= 24.0:
        return PROFILE_ORANGE, min(1.0, orange_ratio / 0.15)
    if orange_ratio <= 0.035 and grey_ratio >= grey_threshold:
        return PROFILE_GREY, min(1.0, grey_ratio / 0.50)
    return GENERIC, 0.0


IOU_MATCH_MIN = 0.15
CENTER_MATCH_MAX = 0.22
IDENTITY_DECAY = 0.85
IDENTITY_LIMIT = 3.0
IDENTITY_THRESHOLD = 0.25


@dataclass
class _Track:
    track_id: str
    box: Detection
    last_seen: float
    identity_score: float = 0.0

    def label(self, cats: Cats) -> str:
        if self.identity_score >= IDENTITY_THRESHOLD:
            profile = PROFILE_ORANGE
        elif self.identity_score <= -IDENTITY_THRESHOLD:
            profile = PROFILE_GREY
        else:
            return GENERIC
        cat = cats.for_profile(profile)
        return cat.id if cat else GENERIC

    def detection(self, cats: Cats) -> Detection:
        label = self.label(cats)
        return Detection(
            label,
            self.box.confidence,
            self.box.x1,
            self.box.y1,
            self.box.x2,
            self.box.y2,
            color=cats.color(label),
            track_id=self.track_id,
        )


def _center_distance(a: Detection, b: Detection) -> float:
    return math.hypot((a.x1 + a.x2) / 2 - (b.x1 + b.x2) / 2, (a.y1 + a.y2) / 2 - (b.y1 + b.y2) / 2)


def _box_iou(a: Detection, b: Detection) -> float:
    return _iou(np.array([a.x1, a.y1, a.x2, a.y2]), np.array([b.x1, b.y1, b.x2, b.y2]))


class CatTracker:
    def __init__(
        self,
        hold_seconds: float = 1.0,
        clock: Callable[[], float] = time.monotonic,
        cats: Cats = Cats(),
    ) -> None:
        self._hold_seconds = hold_seconds
        self._cats = cats
        self._clock = clock
        self._tracks: dict[str, list[_Track]] = {}
        self._next_seq: dict[str, int] = {}
        self.fresh_track_ids: set[str] = set()

    def update(
        self,
        cam_id: str,
        detections: list[Detection],
        observations: list[tuple[str, float]] | None = None,
    ) -> list[Detection]:
        now = self._clock()
        observed = observations if observations is not None else [(GENERIC, 0.0)] * len(detections)
        tracks = self._tracks.setdefault(cam_id, [])

        pairs = []
        for d_idx, det in enumerate(detections):
            for t_idx, track in enumerate(tracks):
                iou = _box_iou(det, track.box)
                if iou >= IOU_MATCH_MIN:
                    pairs.append((2.0 + iou, d_idx, t_idx))
                    continue
                distance = _center_distance(det, track.box)
                if distance <= CENTER_MATCH_MAX:
                    pairs.append((1.0 - distance / CENTER_MATCH_MAX, d_idx, t_idx))
        pairs.sort(key=lambda p: p[0], reverse=True)

        det_to_track: dict[int, _Track] = {}
        used: set[int] = set()
        for _, d_idx, t_idx in pairs:
            if d_idx in det_to_track or t_idx in used:
                continue
            det_to_track[d_idx] = tracks[t_idx]
            used.add(t_idx)

        fresh: set[str] = set()
        for d_idx, det in enumerate(detections):
            track = det_to_track.get(d_idx)
            if track is None:
                seq = self._next_seq.get(cam_id, 0) + 1
                self._next_seq[cam_id] = seq
                track = _Track(f"{cam_id}-{seq}", det, now)
                tracks.append(track)
            profile, strength = observed[d_idx]
            evidence = strength if profile == PROFILE_ORANGE else -strength if profile == PROFILE_GREY else 0.0
            track.identity_score = max(
                -IDENTITY_LIMIT, min(IDENTITY_LIMIT, track.identity_score * IDENTITY_DECAY + evidence)
            )
            track.box, track.last_seen = det, now
            fresh.add(track.track_id)

        tracks[:] = [t for t in tracks if now - t.last_seen <= self._hold_seconds]
        if not tracks:
            self._tracks.pop(cam_id, None)
        self.fresh_track_ids = fresh
        return [t.detection(self._cats) for t in tracks]

    def prune(self, active_ids) -> None:
        active = set(active_ids)
        for cam_id in [c for c in self._tracks if c not in active]:
            del self._tracks[cam_id]
        for cam_id in [c for c in self._next_seq if c not in active]:
            del self._next_seq[cam_id]


class CropSampler:
    def __init__(
        self,
        crop_dir: str | None,
        *,
        min_interval_seconds: float = 60.0,
        max_files: int = 200,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._crop_dir = crop_dir or None
        self._min_interval = min_interval_seconds
        self._max_files = max_files
        self._clock = clock
        self._last: dict[tuple[str, str], float] = {}
        self._error_logged = False

    def maybe_save(self, cam_id: str, label: str, image_rgb: np.ndarray, box: Detection) -> None:
        if not self._crop_dir:
            return
        key = (cam_id, label)
        now = self._clock()
        last = self._last.get(key)
        if last is not None and now - last < self._min_interval:
            return
        self._last[key] = now
        try:
            self._save(cam_id, label, image_rgb, box)
            self._trim()
        except OSError as err:
            if not self._error_logged:
                self._error_logged = True
                log.error("no se pudo guardar el recorte en %s: %s", self._crop_dir, err)

    def _save(self, cam_id: str, label: str, image_rgb: np.ndarray, box: Detection) -> None:
        img_h, img_w = image_rgb.shape[:2]
        pad_x, pad_y = (box.x2 - box.x1) * 0.1, (box.y2 - box.y1) * 0.1
        left = max(0, int((box.x1 - pad_x) * img_w))
        top = max(0, int((box.y1 - pad_y) * img_h))
        right = min(img_w, int(math.ceil((box.x2 + pad_x) * img_w)))
        bottom = min(img_h, int(math.ceil((box.y2 + pad_y) * img_h)))
        if right <= left or bottom <= top:
            return
        safe_cam = re.sub(r"[^A-Za-z0-9-]", "_", cam_id)
        name = f"{int(time.time() * 1000)}_{safe_cam}_{label}_{box.confidence:.2f}.jpg"
        os.makedirs(self._crop_dir, exist_ok=True)
        Image.fromarray(image_rgb[top:bottom, left:right]).save(
            os.path.join(self._crop_dir, name), "JPEG", quality=85
        )

    def _trim(self) -> None:
        files = sorted(f for f in os.listdir(self._crop_dir) if f.endswith(".jpg"))
        for name in files[: max(0, len(files) - self._max_files)]:
            os.remove(os.path.join(self._crop_dir, name))
