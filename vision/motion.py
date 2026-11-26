from __future__ import annotations

import io
import math
import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from activity import Zone

SMALL_SIZE = (320, 180)
HEADER_HEIGHT = 30
HEADER_FONT_SIZE = 18
HEADER_FONT_PATHS = (
    "/usr/share/fonts/noto/NotoSans-Regular.ttf",
    "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/TTF/DejaVuSans.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
)
DIVIDER_WIDTH = 2
MIN_CROP_SPAN = 0.25
LUMA_WEIGHTS = np.array([0.299, 0.587, 0.114], dtype=np.float32)


def _rgb_uint8(image) -> np.ndarray:
    if isinstance(image, Image.Image):
        return np.asarray(image.convert("RGB"))
    array = np.asarray(image)
    if array.ndim == 2:
        array = np.stack([array] * 3, axis=-1)
    return array[:, :, :3]


def _as_pil(image) -> Image.Image:
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    return Image.fromarray(np.ascontiguousarray(_rgb_uint8(image), dtype=np.uint8)).copy()


def is_corrupt_frame(
    image,
    block_size: int = 16,
    dev_threshold: float = 18.0,
    max_outlier_ratio: float = 0.025,
) -> bool:
    rgb = _rgb_uint8(image)
    bh, bw = rgb.shape[0] // block_size, rgb.shape[1] // block_size
    if bh < 3 or bw < 3:
        return False
    cropped = rgb[: bh * block_size, : bw * block_size]
    blocks = cropped.reshape(bh, block_size, bw, block_size, 3).mean(axis=(1, 3), dtype=np.float32)
    rg = blocks[:, :, 0] - blocks[:, :, 1]
    bg = blocks[:, :, 2] - blocks[:, :, 1]

    def neighbours(channel: np.ndarray) -> np.ndarray:
        return (
            channel[:-2, 1:-1] + channel[2:, 1:-1] + channel[1:-1, :-2] + channel[1:-1, 2:]
        ) / 4

    dev = np.maximum(
        np.abs(rg[1:-1, 1:-1] - neighbours(rg)), np.abs(bg[1:-1, 1:-1] - neighbours(bg))
    )
    return bool(np.mean(dev > dev_threshold) > max_outlier_ratio)


def _fit_width(image: Image.Image, max_width: int) -> Image.Image:
    if image.width <= max_width:
        return image
    height = max(1, round(image.height * max_width / image.width))
    return image.resize((max_width, height), Image.LANCZOS)


def encode_webp(image, max_width: int = 1280, quality: int = 75, method: int = 4) -> bytes:
    fitted = _fit_width(_as_pil(image), max_width)
    buffer = io.BytesIO()
    fitted.save(buffer, "WEBP", quality=quality, method=method)
    return buffer.getvalue()


def encode_jpeg(image, max_width: int = 1024, quality: int = 82) -> bytes:
    fitted = _fit_width(_as_pil(image), max_width)
    buffer = io.BytesIO()
    fitted.save(buffer, "JPEG", quality=quality)
    return buffer.getvalue()


def _span(low: float, high: float, minimum: float) -> tuple[float, float]:
    low, high = max(0.0, low), min(1.0, high)
    if high - low >= minimum:
        return low, high
    center = (low + high) / 2
    low, high = center - minimum / 2, center + minimum / 2
    if low < 0.0:
        low, high = 0.0, high - low
    if high > 1.0:
        low, high = low - (high - 1.0), 1.0
    return max(0.0, low), min(1.0, high)


def _crop_to_zone(image: Image.Image, zone: Zone | None, pad: float) -> Image.Image:
    if zone is None:
        return image
    x1, x2 = _span(zone.x1 - pad, zone.x2 + pad, MIN_CROP_SPAN)
    y1, y2 = _span(zone.y1 - pad, zone.y2 + pad, MIN_CROP_SPAN)
    left, right = math.floor(x1 * image.width), math.ceil(x2 * image.width)
    top, bottom = math.floor(y1 * image.height), math.ceil(y2 * image.height)
    return image.crop((left, top, max(right, left + 1), max(bottom, top + 1)))


def _header_font():
    for path in HEADER_FONT_PATHS:
        try:
            return ImageFont.truetype(path, HEADER_FONT_SIZE), True
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=HEADER_FONT_SIZE), False
    except TypeError:
        return ImageFont.load_default(), False


def _draw_label(draw: ImageDraw.ImageDraw, text: str, left: int, width: int, font) -> None:
    box = draw.textbbox((0, 0), text, font=font)
    x = left + (width - (box[2] - box[0])) / 2 - box[0]
    y = (HEADER_HEIGHT - (box[3] - box[1])) / 2 - box[1]
    draw.text((x, y), text, fill=(245, 245, 245), font=font)


def build_compare_image(
    before,
    after,
    zone: Zone | None = None,
    pad: float = 0.08,
    panel_width: int = 640,
) -> Image.Image:
    left = _crop_to_zone(_as_pil(before), zone, pad)
    right = _crop_to_zone(_as_pil(after), zone, pad)
    width = max(1, min(panel_width, left.width))
    height = max(1, round(left.height * width / left.width))
    left = left.resize((width, height), Image.LANCZOS)
    right = right.resize((width, height), Image.LANCZOS)

    canvas = Image.new("RGB", (width * 2 + DIVIDER_WIDTH, HEADER_HEIGHT + height), (24, 24, 27))
    canvas.paste(left, (0, HEADER_HEIGHT))
    canvas.paste(right, (width + DIVIDER_WIDTH, HEADER_HEIGHT))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((width, 0, width + DIVIDER_WIDTH - 1, canvas.height), fill=(250, 250, 250))
    font, unicode_ok = _header_font()
    _draw_label(draw, "ANTES", 0, width, font)
    _draw_label(draw, "DESPUÉS" if unicode_ok else "DESPUES", width + DIVIDER_WIDTH, width, font)
    return canvas


def encode_compare_webp(before, after, zone: Zone | None = None, quality: int = 75) -> bytes:
    compare = build_compare_image(before, after, zone)
    return encode_webp(compare, max_width=compare.width, quality=quality)


@dataclass(frozen=True, eq=False)
class ZoneChange:
    camera_id: str
    zone: Zone
    before_image: Image.Image
    after_image: Image.Image
    score: float


@dataclass
class _CameraState:
    baseline: Image.Image
    small: np.ndarray
    luma: float
    baseline_updated_at: float
    pending: dict[str, float] = field(default_factory=dict)
    cooldown_until: dict[str, float] = field(default_factory=dict)
    yolo_at: dict[str, float] = field(default_factory=dict)


def _downscale(image: Image.Image) -> np.ndarray:
    return np.asarray(image.resize(SMALL_SIZE, Image.BILINEAR), dtype=np.float32)


def _mean_luma(small: np.ndarray) -> float:
    return float((small @ LUMA_WEIGHTS).mean())


class ZoneMotionTracker:
    def __init__(
        self,
        settle_seconds: float = 2.5,
        cooldown_seconds: float = 180.0,
        yolo_suppress_seconds: float = 15.0,
        baseline_refresh_seconds: float = 120.0,
        pixel_diff_threshold: float = 22.0,
        changed_ratio_threshold: float = 0.07,
        global_luma_jump: float = 18.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._settle = settle_seconds
        self._cooldown = cooldown_seconds
        self._yolo_suppress = yolo_suppress_seconds
        self._refresh = baseline_refresh_seconds
        self._pixel_diff = pixel_diff_threshold
        self._ratio = changed_ratio_threshold
        self._luma_jump = global_luma_jump
        self._clock = clock
        self._cameras: dict[str, _CameraState] = {}

    def prune(self, active_cameras) -> None:
        keep = set(active_cameras)
        for cam_id in set(self._cameras) - keep:
            del self._cameras[cam_id]

    def mark_yolo_covered(self, cam_id: str, zone_ids) -> None:
        state = self._cameras.get(cam_id)
        if state is None:
            return
        now = self._clock()
        for zone_id in zone_ids:
            state.yolo_at[zone_id] = now

    def has_baseline(self, cam_id: str) -> bool:
        return cam_id in self._cameras

    def get_baseline(self, cam_id: str) -> Image.Image | None:
        state = self._cameras.get(cam_id)
        return None if state is None else state.baseline

    def update(
        self, cam_id: str, image, zones: list[Zone], covered_zone_ids=()
    ) -> ZoneChange | None:
        now = self._clock()
        frame = _as_pil(image)
        small = _downscale(frame)
        state = self._cameras.get(cam_id)
        if state is None:
            self._cameras[cam_id] = _CameraState(frame, small, _mean_luma(small), now)
            return None

        luma = _mean_luma(small)
        if abs(luma - state.luma) > self._luma_jump:
            self._set_baseline(state, frame, small, luma, now)
            state.pending.clear()
            return None

        for zone_id in covered_zone_ids:
            state.yolo_at[zone_id] = now

        known = {zone.id for zone in zones}
        for zone_id in set(state.pending) - known:
            del state.pending[zone_id]

        ready: list[tuple[float, Zone]] = []
        for zone in zones:
            if self._suppressed(state, zone.id, now):
                state.pending.pop(zone.id, None)
                continue
            ratio = self._changed_ratio(state.small, small, zone)
            if ratio < self._ratio:
                state.pending.pop(zone.id, None)
                continue
            started = state.pending.setdefault(zone.id, now)
            if now - started >= self._settle:
                ready.append((ratio, zone))

        if ready:
            score, zone = max(ready, key=lambda item: item[0])
            change = ZoneChange(cam_id, zone, state.baseline.copy(), frame.copy(), score)
            state.cooldown_until[zone.id] = now + self._cooldown
            self._set_baseline(state, frame.copy(), small, luma, now)
            state.pending.clear()
            return change

        if not state.pending and now - state.baseline_updated_at >= self._refresh:
            self._set_baseline(state, frame, small, luma, now)
        return None

    def _suppressed(self, state: _CameraState, zone_id: str, now: float) -> bool:
        yolo_at = state.yolo_at.get(zone_id)
        if yolo_at is not None and now - yolo_at < self._yolo_suppress:
            return True
        return now < state.cooldown_until.get(zone_id, -math.inf)

    @staticmethod
    def _set_baseline(
        state: _CameraState, frame: Image.Image, small: np.ndarray, luma: float, now: float
    ) -> None:
        state.baseline, state.small, state.luma, state.baseline_updated_at = frame, small, luma, now

    def _changed_ratio(self, base: np.ndarray, current: np.ndarray, zone: Zone) -> float:
        width, height = SMALL_SIZE
        x1 = max(0, math.floor(zone.x1 * width))
        x2 = min(width, max(x1 + 1, math.ceil(zone.x2 * width)))
        y1 = max(0, math.floor(zone.y1 * height))
        y2 = min(height, max(y1 + 1, math.ceil(zone.y2 * height)))
        roi_base = base[y1:y2, x1:x2]
        roi_now = current[y1:y2, x1:x2]
        if roi_now.size == 0:
            return 0.0
        diff = np.abs(
            (roi_now - roi_now.mean(axis=(0, 1))) - (roi_base - roi_base.mean(axis=(0, 1)))
        ).mean(axis=2)
        return float(np.mean(diff >= self._pixel_diff))
