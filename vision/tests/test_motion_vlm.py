import base64
import datetime
import io
import json
import sys
import tempfile
import threading
import unittest
import urllib.error
from dataclasses import replace
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PIL import Image  # noqa: E402

from activity import ActivityEngine, ActivityEvent, Zone  # noqa: E402
from detector import CatTracker, Detection  # noqa: E402
from motion import (  # noqa: E402
    ZoneChange,
    ZoneMotionTracker,
    build_compare_image,
    encode_compare_webp,
    encode_jpeg,
    encode_webp,
    is_corrupt_frame,
)
from vlm import VlmResult, VlmVerifier  # noqa: E402
from worker import HttpClient, Response, VisionWorker  # noqa: E402
from cats import PROFILE_GREY, PROFILE_ORANGE, Cat, Cats  # noqa: E402

def cats_with_photos(folder, *ids):
    return Cats(tuple(replace(cat, photo=str(Path(folder) / f"{cat.id}.png")) for cat in TEST_CATS.cats if cat.id in ids))


TEST_CATS = Cats(
    (
        Cat("luna", "Luna", PROFILE_ORANGE, "#f97316"),
        Cat("milo", "Milo", PROFILE_GREY, "#cbd5e1"),
    )
)



class Clock:
    def __init__(self, now=1000.0):
        self.now = now

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


FOOD = Zone("food", "pieza", "Comida", "Fue a comer.", 0.20, 0.20, 0.80, 0.90)
PLAIN = Zone("plain", "pieza", "Patio", "", 0.20, 0.20, 0.80, 0.90)


def gray(value=100, size=(320, 180)):
    return Image.new("RGB", size, (value, value, value))


def with_patch(base, box=(0.30, 0.30, 0.55, 0.60), color=(255, 255, 255)):
    image = base.copy()
    w, h = image.size
    image.paste(color, (int(box[0] * w), int(box[1] * h), int(box[2] * w), int(box[3] * h)))
    return image


def scrambled_blocks(width=160, height=96, seed=7):
    rng = np.random.default_rng(seed)
    colors = rng.integers(0, 256, size=(height // 16, width // 16, 3), dtype=np.uint8)
    return np.kron(colors, np.ones((16, 16, 1), dtype=np.uint8))


def jpeg(array_or_image, quality=95):
    image = array_or_image if isinstance(array_or_image, Image.Image) else Image.fromarray(array_or_image)
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=quality)
    return buffer.getvalue()


class IsCorruptFrameTest(unittest.TestCase):
    def test_uniform_frame_is_clean(self):
        self.assertFalse(is_corrupt_frame(gray(120, (160, 96))))

    def test_smooth_gradient_is_clean(self):
        ramp = np.tile(np.linspace(40, 200, 160, dtype=np.uint8), (96, 1))
        self.assertFalse(is_corrupt_frame(np.stack([ramp] * 3, axis=-1)))

    def test_scrambled_chroma_blocks_are_corrupt(self):
        self.assertTrue(is_corrupt_frame(scrambled_blocks()))

    def test_accepts_pil_images(self):
        self.assertTrue(is_corrupt_frame(Image.fromarray(scrambled_blocks())))

    def test_too_small_frame_is_never_corrupt(self):
        self.assertFalse(is_corrupt_frame(scrambled_blocks(32, 32)))

    def test_isolated_outlier_below_ratio_is_clean(self):
        frame = np.full((720, 1280, 3), 120, dtype=np.uint8)
        frame[320:336, 640:656] = (250, 20, 20)
        self.assertFalse(is_corrupt_frame(frame))


class EncodeTest(unittest.TestCase):
    def test_webp_downsizes_wide_images_only(self):
        wide = Image.open(io.BytesIO(encode_webp(gray(90, (2000, 1000)))))
        self.assertEqual((wide.format, wide.size), ("WEBP", (1280, 640)))
        small = Image.open(io.BytesIO(encode_webp(gray(90, (400, 300)))))
        self.assertEqual(small.size, (400, 300))

    def test_webp_accepts_numpy_arrays(self):
        decoded = Image.open(io.BytesIO(encode_webp(np.zeros((30, 40, 3), dtype=np.uint8))))
        self.assertEqual(decoded.size, (40, 30))

    def test_jpeg_downsizes_to_1024(self):
        decoded = Image.open(io.BytesIO(encode_jpeg(gray(90, (2048, 1024)))))
        self.assertEqual((decoded.format, decoded.size), ("JPEG", (1024, 512)))


class BuildCompareImageTest(unittest.TestCase):
    def test_full_frame_layout(self):
        compare = build_compare_image(gray(50, (1000, 500)), gray(200, (1000, 500)))
        self.assertEqual(compare.mode, "RGB")
        panel_width = (compare.width - 2) // 2
        self.assertEqual(panel_width, 640)
        self.assertEqual(compare.width, 640 * 2 + 2)
        self.assertEqual(compare.getpixel((640, 100)), (250, 250, 250))
        self.assertEqual(compare.getpixel((320, compare.height - 5)), (50, 50, 50))
        self.assertEqual(compare.getpixel((642 + 320, compare.height - 5)), (200, 200, 200))

    def test_header_strip_has_label_pixels(self):
        compare = build_compare_image(gray(0, (400, 300)), gray(0, (400, 300)))
        header = np.asarray(compare.crop((0, 0, compare.width, 28)))
        self.assertTrue((header > 200).any())

    def test_never_upscales_small_frames(self):
        compare = build_compare_image(gray(10, (200, 100)), gray(10, (200, 100)))
        self.assertEqual(compare.width, 200 * 2 + 2)

    def test_zone_crop_keeps_minimum_context(self):
        tiny = Zone("z", "pieza", "Tazón", "", 0.50, 0.50, 0.52, 0.52)
        before = gray(0, (800, 400))
        after = gray(0, (800, 400))
        after.paste((255, 255, 255), (0, 0, 800, 4))
        compare = build_compare_image(before, after, tiny, panel_width=400)
        panel_width = (compare.width - 2) // 2
        self.assertGreaterEqual(panel_width, 200)
        self.assertGreaterEqual(compare.height - 30, 100)

    def test_zone_crop_excludes_outside_area(self):
        zone = Zone("z", "pieza", "Cama", "", 0.0, 0.0, 0.3, 0.3)
        after = gray(0, (1000, 1000))
        after.paste((255, 0, 0), (600, 600, 1000, 1000))
        compare = build_compare_image(after, after, zone, panel_width=500)
        body = np.asarray(compare.crop((0, 30, compare.width, compare.height)))
        self.assertFalse(((body[:, :, 0] > 200) & (body[:, :, 1] < 50)).any())

    def test_encode_compare_webp_is_decodable(self):
        data = encode_compare_webp(gray(10), gray(240), FOOD)
        self.assertEqual(Image.open(io.BytesIO(data)).format, "WEBP")


class ZoneMotionTrackerTest(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.base = gray(100)
        self.changed = with_patch(self.base)

    def tracker(self, **kwargs):
        return ZoneMotionTracker(clock=self.clock, **kwargs)

    def feed(self, tracker, image, advance, zones=(FOOD,), covered=()):
        self.clock.advance(advance)
        return tracker.update("pieza", image, list(zones), covered)

    def test_first_frame_sets_baseline(self):
        tracker = self.tracker()
        self.assertFalse(tracker.has_baseline("pieza"))
        self.assertIsNone(tracker.get_baseline("pieza"))
        self.assertIsNone(self.feed(tracker, self.base, 0))
        self.assertTrue(tracker.has_baseline("pieza"))
        self.assertEqual(tracker.get_baseline("pieza").mode, "RGB")

    def test_sustained_change_emits_zone_change(self):
        tracker = self.tracker()
        self.feed(tracker, self.base, 0)
        self.assertIsNone(self.feed(tracker, self.changed, 1.0))
        self.assertIsNone(self.feed(tracker, self.changed, 1.0))
        change = self.feed(tracker, self.changed, 1.6)
        self.assertIsInstance(change, ZoneChange)
        self.assertEqual((change.camera_id, change.zone), ("pieza", FOOD))
        self.assertGreaterEqual(change.score, 0.07)
        self.assertEqual(change.before_image.getpixel((100, 100)), (100, 100, 100))
        self.assertEqual(change.after_image.getpixel((100, 100)), (255, 255, 255))
        self.assertEqual(tracker.get_baseline("pieza").getpixel((100, 100)), (255, 255, 255))

    def test_brief_change_does_not_emit(self):
        tracker = self.tracker()
        self.feed(tracker, self.base, 0)
        self.assertIsNone(self.feed(tracker, self.changed, 1.0))
        self.assertIsNone(self.feed(tracker, self.base, 1.0))
        self.assertIsNone(self.feed(tracker, self.changed, 1.0))
        self.assertIsNone(self.feed(tracker, self.changed, 1.5))

    def test_global_luma_jump_resets_baseline_without_firing(self):
        tracker = self.tracker()
        self.feed(tracker, self.base, 0)
        self.assertIsNone(self.feed(tracker, self.changed, 1.0))
        bright = gray(160)
        self.assertIsNone(self.feed(tracker, bright, 1.0))
        self.assertEqual(tracker.get_baseline("pieza").getpixel((5, 5)), (160, 160, 160))
        for _ in range(4):
            self.assertIsNone(self.feed(tracker, bright, 1.0))

    def test_gentle_uniform_light_shift_is_tolerated(self):
        tracker = self.tracker()
        self.feed(tracker, self.base, 0)
        shifted = gray(112)
        for _ in range(5):
            self.assertIsNone(self.feed(tracker, shifted, 1.0))

    def test_cooldown_blocks_repeat_then_allows(self):
        tracker = self.tracker(cooldown_seconds=50.0, baseline_refresh_seconds=10_000)
        self.feed(tracker, self.base, 0)
        self.feed(tracker, self.changed, 1.0)
        self.assertIsNotNone(self.feed(tracker, self.changed, 3.0))
        for _ in range(6):
            self.assertIsNone(self.feed(tracker, self.base, 1.0))
        self.clock.advance(50.0)
        self.assertIsNone(self.feed(tracker, self.base, 0))
        self.assertIsNotNone(self.feed(tracker, self.base, 3.0))

    def test_default_cooldown_allows_exit_after_twenty_seconds(self):
        tracker = self.tracker(baseline_refresh_seconds=10_000)
        self.feed(tracker, self.base, 0)
        self.feed(tracker, self.changed, 1.0)
        self.assertIsNone(self.feed(tracker, self.changed, 1.0))
        self.assertIsNotNone(self.feed(tracker, self.changed, 1.6))
        self.assertIsNone(self.feed(tracker, self.base, 1.0))
        self.assertIsNone(self.feed(tracker, self.base, 15.0))
        self.assertIsNone(self.feed(tracker, self.base, 1.0))
        self.assertIsNone(self.feed(tracker, self.base, 3.0))
        self.assertIsNotNone(self.feed(tracker, self.base, 3.0))

    def test_recent_yolo_detection_suppresses_zone(self):
        tracker = self.tracker(baseline_refresh_seconds=10_000)
        self.feed(tracker, self.base, 0)
        tracker.mark_yolo_covered("pieza", ["food"])
        for _ in range(5):
            self.assertIsNone(self.feed(tracker, self.changed, 1.0))
        self.clock.advance(15.0)
        self.assertIsNone(self.feed(tracker, self.changed, 0))
        self.assertIsNotNone(self.feed(tracker, self.changed, 3.0))

    def test_covered_zone_ids_in_update_suppress(self):
        tracker = self.tracker(baseline_refresh_seconds=10_000)
        self.feed(tracker, self.base, 0)
        for _ in range(5):
            self.assertIsNone(self.feed(tracker, self.changed, 1.0, covered=("food",)))

    def test_periodic_baseline_refresh_when_idle(self):
        tracker = self.tracker(baseline_refresh_seconds=120.0)
        self.feed(tracker, self.base, 0)
        self.assertIsNone(self.feed(tracker, gray(104), 130.0))
        self.assertEqual(tracker.get_baseline("pieza").getpixel((5, 5)), (104, 104, 104))

    def test_highest_score_zone_wins(self):
        small = Zone("small", "pieza", "Rincón", "", 0.30, 0.30, 0.90, 0.40)
        tracker = self.tracker()
        self.feed(tracker, self.base, 0)
        zones = (small, FOOD)
        self.feed(tracker, self.changed, 1.0, zones)
        change = self.feed(tracker, self.changed, 3.0, zones)
        self.assertIsNotNone(change)
        self.assertIn(change.zone.id, ("small", "food"))

    def test_prune_forgets_inactive_cameras(self):
        tracker = self.tracker()
        self.feed(tracker, self.base, 0)
        tracker.prune([])
        self.assertFalse(tracker.has_baseline("pieza"))

    def test_accepts_numpy_frames(self):
        tracker = self.tracker()
        self.assertIsNone(self.feed(tracker, np.asarray(self.base), 0))
        self.assertIsInstance(tracker.get_baseline("pieza"), Image.Image)


def completion(text):
    return json.dumps({"choices": [{"message": {"content": text}}]}).encode()


class FakeHttpResponse:
    def __init__(self, body):
        self.body = body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self):
        return self.body


class FakeOpener:
    def __init__(self, *items):
        self.items = list(items)
        self.requests = []
        self.timeouts = []

    def __call__(self, request, timeout=None):
        self.requests.append(request)
        self.timeouts.append(timeout)
        item = self.items.pop(0)
        if isinstance(item, Exception):
            raise item
        return FakeHttpResponse(item)

    def body(self, index=-1):
        return json.loads(self.requests[index].data)


class VlmVerifierTest(unittest.TestCase):
    def verifier(self, *items, **kwargs):
        self.opener = FakeOpener(*items)
        params = {"min_interval": 0.0, "opener": self.opener, "cats": TEST_CATS}
        params.update(kwargs)
        return VlmVerifier("http://vlm.local/v1", "visor-1", **params)

    def verify(self, verifier):
        return verifier.verify_zone_change("pieza", FOOD, gray(90, (300, 200)))

    def test_plain_json_response(self):
        verifier = self.verifier(
            completion('{"present": true, "cat": "luna", "confidence": 0.93, "reason": "naranja"}')
        )
        self.assertEqual(
            self.verify(verifier), VlmResult("ok", "luna", True, 0.93, "naranja", "entered")
        )

    def test_left_transition_is_reported(self):
        text = '{"transition": "left", "cat": "luna", "confidence": 0.8, "reason": "se fue"}'
        result = self.verify(self.verifier(completion(text)))
        self.assertEqual((result.transition, result.present, result.cat), ("left", False, "luna"))

    def test_entered_transition_with_none_cat_stays_none(self):
        text = '{"transition": "entered", "cat": "none", "confidence": 0.7, "reason": "x"}'
        result = self.verify(self.verifier(completion(text)))
        self.assertEqual((result.transition, result.cat), ("entered", "none"))

    def test_prompt_requests_transition(self):
        self.verify(self.verifier(completion('{"transition": "none", "cat": "none"}')))
        prompt = self.opener.body()["messages"][0]["content"][0]["text"]
        self.assertIn('"transition": "entered"|"left"|"none"', prompt)

    def test_fenced_json_response(self):
        text = 'Claro:\n```json\n{"present": true, "cat": "milo", "confidence": 0.8, "reason": "gris"}\n```'
        result = self.verify(self.verifier(completion(text)))
        self.assertEqual((result.status, result.cat, result.present), ("ok", "milo", True))

    def test_json_embedded_in_text(self):
        text = 'Mi análisis: {"present": true, "cat": "gato", "confidence": 0.6, "reason": "x"} fin.'
        result = self.verify(self.verifier(completion(text)))
        self.assertEqual((result.status, result.cat), ("ok", "gato"))

    def test_none_cat_means_absent(self):
        text = '{"present": false, "cat": "none", "confidence": 0.9, "reason": "vacío"}'
        result = self.verify(self.verifier(completion(text)))
        self.assertEqual((result.status, result.cat, result.present), ("ok", "none", False))

    def test_cat_name_is_normalized(self):
        text = '{"present": true, "cat": " LUNA ", "confidence": 2, "reason": ""}'
        result = self.verify(self.verifier(completion(text)))
        self.assertEqual((result.cat, result.confidence), ("luna", 1.0))

    def test_unknown_cat_label_becomes_generic_cat_when_present(self):
        text = '{"present": true, "cat": "tabby", "confidence": 0.5, "reason": ""}'
        self.assertEqual(self.verify(self.verifier(completion(text))).cat, "gato")

    def test_http_error_returns_error_result(self):
        err = urllib.error.HTTPError("http://vlm.local", 500, "boom", {}, None)
        result = self.verify(self.verifier(err))
        self.assertEqual((result.status, result.cat, result.present), ("error", "none", False))

    def test_network_error_returns_error_result(self):
        result = self.verify(self.verifier(urllib.error.URLError("sin red")))
        self.assertEqual(result.status, "error")

    def test_invalid_json_returns_error_result(self):
        self.assertEqual(self.verify(self.verifier(completion("no hay json"))).status, "error")
        self.assertEqual(self.verify(self.verifier(b"<html>")).status, "error")
        self.assertEqual(self.verify(self.verifier(b'{"choices": []}')).status, "error")

    def test_request_shape_and_headers(self):
        verifier = self.verifier(
            completion('{"present": false, "cat": "none", "confidence": 0, "reason": ""}'),
            api_key="sk-secreta",
            max_tokens=999,
            timeout=7.0,
        )
        self.verify(verifier)
        request = self.opener.requests[0]
        self.assertEqual(request.full_url, "http://vlm.local/v1/chat/completions")
        self.assertEqual(request.get_method(), "POST")
        self.assertEqual(request.get_header("User-agent"), "camo-vision/1.0")
        self.assertEqual(request.get_header("Authorization"), "Bearer sk-secreta")
        self.assertEqual(self.opener.timeouts, [7.0])
        body = self.opener.body()
        self.assertEqual((body["model"], body["max_tokens"], body["temperature"]), ("visor-1", 999, 0.1))
        parts = body["messages"][0]["content"]
        urls = [p["image_url"]["url"] for p in parts if p["type"] == "image_url"]
        self.assertEqual(len(urls), 1)
        self.assertTrue(urls[0].startswith("data:image/jpeg;base64,"))
        Image.open(io.BytesIO(base64.b64decode(urls[0].split(",", 1)[1]))).verify()

    def test_no_authorization_header_without_key(self):
        verifier = self.verifier(completion('{"present": false, "cat": "none"}'))
        self.verify(verifier)
        self.assertIsNone(self.opener.requests[0].get_header("Authorization"))

    def test_endpoint_variants(self):
        for base, expected in (
            ("http://h", "http://h/v1/chat/completions"),
            ("http://h/v1/", "http://h/v1/chat/completions"),
            ("http://h/v1/chat/completions", "http://h/v1/chat/completions"),
        ):
            opener = FakeOpener(completion("{}"))
            VlmVerifier(base, "m", min_interval=0, opener=opener).verify_zone_change(
                "pieza", FOOD, gray()
            )
            self.assertEqual(opener.requests[0].full_url, expected)

    def test_api_key_is_never_logged(self):
        err = urllib.error.HTTPError("http://vlm.local", 401, "no autorizado", {}, None)
        verifier = self.verifier(err, api_key="sk-secreta")
        with self.assertLogs("camo-vision", level="WARNING") as logs:
            self.verify(verifier)
        self.assertNotIn("sk-secreta", "\n".join(logs.output))

    def test_daily_limit_and_reset_on_new_day(self):
        day = {"value": datetime.date(2026, 1, 1)}
        ok = completion('{"present": true, "cat": "luna", "confidence": 1, "reason": ""}')
        verifier = self.verifier(ok, ok, ok, daily_limit=2, date_fn=lambda: day["value"])
        self.assertEqual(self.verify(verifier).status, "ok")
        self.assertEqual(self.verify(verifier).status, "ok")
        skipped = self.verify(verifier)
        self.assertEqual(
            (skipped.status, skipped.cat, skipped.present, skipped.confidence),
            ("skipped", "none", False, 0.0),
        )
        self.assertEqual(len(self.opener.requests), 2)
        day["value"] = datetime.date(2026, 1, 2)
        self.assertEqual(self.verify(verifier).status, "ok")

    def test_min_interval_between_calls(self):
        clock = Clock()
        ok = completion('{"present": true, "cat": "luna", "confidence": 1, "reason": ""}')
        verifier = self.verifier(ok, ok, min_interval=30.0, clock=clock)
        self.assertEqual(self.verify(verifier).status, "ok")
        clock.advance(10)
        self.assertEqual(self.verify(verifier).status, "skipped")
        clock.advance(25)
        self.assertEqual(self.verify(verifier).status, "ok")

    def test_references_are_resized_and_attached(self):
        with tempfile.TemporaryDirectory() as refs:
            Image.new("RGB", (800, 600), (200, 120, 40)).save(Path(refs) / "luna.png")
            Image.new("RGB", (100, 100), (120, 120, 120)).save(Path(refs) / "milo.png")
            verifier = self.verifier(
                completion('{"present": false, "cat": "none"}'), cats=cats_with_photos(refs, "luna", "milo")
            )
        self.verify(verifier)
        parts = self.opener.body()["messages"][0]["content"]
        urls = [p["image_url"]["url"] for p in parts if p["type"] == "image_url"]
        self.assertEqual(len(urls), 3)
        self.assertTrue(urls[0].startswith("data:image/png;base64,"))
        sizes = [
            Image.open(io.BytesIO(base64.b64decode(u.split(",", 1)[1]))).size for u in urls[:2]
        ]
        self.assertEqual(sizes, [(256, 192), (100, 100)])

    def test_missing_photos_are_tolerated(self):
        with tempfile.TemporaryDirectory() as refs:
            Image.new("RGB", (50, 50)).save(Path(refs) / "luna.png")
            partial = self.verifier(
                completion('{"present": false, "cat": "none"}'), cats=cats_with_photos(refs, "luna", "milo")
            )
            self.verify(partial)
            self.assertEqual(self.count_images(), 2)
        absent = self.verifier(
            completion('{"present": false, "cat": "none"}'), cats=cats_with_photos("/no/existe", "luna", "milo")
        )
        self.assertEqual(self.verify(absent).status, "ok")
        self.assertEqual(self.count_images(), 1)

    def test_prompt_lists_configured_cats(self):
        self.verify(self.verifier(completion('{"present": false, "cat": "none"}')))
        prompt = self.opener.body()["messages"][0]["content"][0]["text"]
        self.assertIn("Luna y Milo son los gatos de la casa", prompt)
        self.assertIn('"cat": "luna"|"milo"|"gato"|"none"', prompt)

    def test_without_cats_prompt_is_generic_and_names_fall_back(self):
        verifier = self.verifier(
            completion('{"present": true, "cat": "luna", "confidence": 0.9, "reason": "x"}'), cats=Cats()
        )
        self.assertEqual(self.verify(verifier).cat, "gato")
        prompt = self.opener.body()["messages"][0]["content"][0]["text"]
        self.assertNotIn("de la casa", prompt)
        self.assertIn('"cat": "gato"|"none"', prompt)

    def count_images(self):
        parts = self.opener.body()["messages"][0]["content"]
        return sum(1 for p in parts if p["type"] == "image_url")


class FakeClient:
    def __init__(self):
        self.frame = jpeg(np.asarray(gray(100, (160, 96))))
        self.timestamp = 0
        self.media = []
        self.events = []
        self.detections = []
        self.zones = [
            {"id": "food", "cameraId": "pieza", "name": "Comida", "action": "Fue a comer.",
             "exitAction": "Se bajó del refri.", "x1": 0.2, "y1": 0.2, "x2": 0.8, "y2": 0.9}
        ]
        self.media_status = 201

    def get(self, path, params=None):
        if path == "/api/status":
            body = json.dumps({"cameras": [{"id": "pieza", "online": True}]}).encode()
            return Response(200, {}, body)
        if path == "/api/snapshot":
            return Response(200, {"X-Camo-Timestamp": str(self.timestamp)}, self.frame)
        if path == "/api/zones":
            return Response(200, {}, json.dumps({"zones": self.zones}).encode())
        return Response(404, {}, b"")

    def post_json(self, path, params, payload):
        if path == "/api/events":
            self.events.append(payload)
        elif path == "/api/detections":
            self.detections.append(payload)
        return Response(200, {}, b"{}")

    def post_bytes(self, path, params, data, content_type="image/webp"):
        self.media.append((params["prefix"], data, content_type))
        name = f"{params['prefix']}-{len(self.media)}.webp"
        body = json.dumps({"name": name, "url": f"/api/media/{name}", "bytes": len(data)}).encode()
        return Response(self.media_status, {}, body)


class ScriptedDetector:
    def __init__(self, detections=()):
        self.detections = list(detections)
        self.calls = 0

    def detect_image(self, image_rgb):
        self.calls += 1
        return list(self.detections)


class FakeVlm:
    def __init__(self, result):
        self.result = result
        self.calls = []

    def verify_zone_change(self, camera_id, zone, compare_image):
        self.calls.append((camera_id, zone, compare_image))
        return self.result


def ok_result(cat="milo", present=True, confidence=0.88, transition=None):
    if transition is None:
        transition = "entered" if present else "none"
    return VlmResult("ok", cat, present, confidence, "razón", transition)


class WorkerIntegrationTest(unittest.TestCase):
    def setUp(self):
        self.client = FakeClient()
        self.clock = Clock()
        self.detector = ScriptedDetector()
        patcher = mock.patch("worker.classify_cat", return_value=(PROFILE_ORANGE, 1.0))
        patcher.start()
        self.addCleanup(patcher.stop)

    def make_worker(self, motion=True, vlm=None, **kwargs):
        tracker = ZoneMotionTracker(clock=self.clock, baseline_refresh_seconds=10_000) if motion else None
        self.motion = tracker
        return VisionWorker(
            self.client,
            self.detector,
            CatTracker(clock=self.clock, cats=TEST_CATS),
            activity=ActivityEngine(clock=self.clock, cats=TEST_CATS),
            clock=self.clock,
            motion=tracker,
            vlm=vlm,
            async_vlm=False,
            **kwargs,
        )

    def poll(self, worker, advance, frame=None):
        self.clock.advance(advance)
        self.client.timestamp += 1
        if frame is not None:
            self.client.frame = frame
        worker.poll_once()

    def motion_scenario(self, worker):
        base = np.asarray(gray(100, (160, 96)))
        changed = np.asarray(with_patch(gray(100, (160, 96))))
        self.poll(worker, 0, jpeg(base))
        self.poll(worker, 1.0, jpeg(changed))
        self.poll(worker, 1.0, jpeg(changed))
        self.poll(worker, 1.6, jpeg(changed))

    def test_corrupt_frame_is_ignored_and_warned_once_per_burst(self):
        worker = self.make_worker()
        corrupt = jpeg(scrambled_blocks())
        with self.assertLogs("camo-vision", level="WARNING") as logs:
            self.poll(worker, 0, corrupt)
            self.poll(worker, 0.4, corrupt)
        self.assertEqual(sum("corrupto" in line for line in logs.output), 1)
        self.assertEqual(self.detector.calls, 0)
        self.assertEqual(self.client.detections, [])
        self.assertFalse(self.motion.has_baseline("pieza"))

        self.poll(worker, 0.4, jpeg(np.asarray(gray(100, (160, 96)))))
        self.assertEqual(self.detector.calls, 1)
        self.assertTrue(self.motion.has_baseline("pieza"))
        with self.assertLogs("camo-vision", level="WARNING") as logs:
            self.poll(worker, 0.4, corrupt)
        self.assertEqual(sum("corrupto" in line for line in logs.output), 1)

    def test_yolo_event_uploads_capture_and_attaches_image_url(self):
        self.detector.detections = [Detection("gato", 0.9, 0.4, 0.4, 0.6, 0.8)]
        worker = self.make_worker(motion=False)
        self.poll(worker, 0)
        self.poll(worker, 2.0)
        [event] = self.client.events
        self.assertEqual(event["kind"], "zone")
        self.assertTrue(event["imageUrl"].startswith("/api/media/pieza_luna"))
        self.assertNotIn("compareUrl", event)
        [(prefix, data, content_type)] = self.client.media
        self.assertEqual((prefix, content_type), ("pieza_luna", "image/webp"))
        self.assertEqual(Image.open(io.BytesIO(data)).format, "WEBP")

    def test_yolo_event_includes_compare_when_motion_has_baseline(self):
        self.detector.detections = [Detection("gato", 0.9, 0.4, 0.4, 0.6, 0.8)]
        worker = self.make_worker()
        self.poll(worker, 0)
        self.poll(worker, 2.0)
        [event] = self.client.events
        self.assertIn("imageUrl", event)
        self.assertIn("compareUrl", event)
        self.assertEqual([m[0] for m in self.client.media], ["pieza_luna", "pieza_luna_compare"])

    def test_event_is_posted_without_image_url_when_upload_fails(self):
        self.detector.detections = [Detection("gato", 0.9, 0.4, 0.4, 0.6, 0.8)]
        self.client.media_status = 500
        worker = self.make_worker(motion=False)
        self.poll(worker, 0)
        self.poll(worker, 2.0)
        [event] = self.client.events
        self.assertNotIn("imageUrl", event)

    def test_motion_with_vlm_milo_posts_vlm_zone_event(self):
        vlm = FakeVlm(ok_result("milo", confidence=0.88))
        worker = self.make_worker(vlm=vlm)
        self.motion_scenario(worker)
        self.assertEqual(len(vlm.calls), 1)
        camera_id, zone, compare = vlm.calls[0]
        self.assertEqual((camera_id, zone.id), ("pieza", "food"))
        self.assertIsInstance(compare, Image.Image)
        [event] = self.client.events
        self.assertEqual(
            {k: event[k] for k in ("cat", "cameraId", "kind", "text", "zone", "confidence")},
            {"cat": "milo", "cameraId": "pieza", "kind": "vlm_zone", "text": "Fue a comer.",
             "zone": "Comida", "confidence": 0.88},
        )
        self.assertTrue(event["imageUrl"].startswith("/api/media/pieza_milo"))
        self.assertIn("_compare", event["compareUrl"])

    def test_vlm_left_posts_exit_event(self):
        vlm = FakeVlm(ok_result("milo", present=False, transition="left", confidence=0.8))
        worker = self.make_worker(vlm=vlm)
        self.motion_scenario(worker)
        [event] = self.client.events
        self.assertEqual(
            {k: event[k] for k in ("cat", "cameraId", "kind", "text", "zone", "confidence")},
            {"cat": "milo", "cameraId": "pieza", "kind": "vlm_zone_exit",
             "text": "Se bajó del refri.", "zone": "Comida", "confidence": 0.8},
        )
        self.assertIn("imageUrl", event)
        self.assertIn("compareUrl", event)

    def test_vlm_left_without_exit_action_is_discarded(self):
        self.client.zones[0].pop("exitAction")
        vlm = FakeVlm(ok_result("milo", present=False, transition="left"))
        worker = self.make_worker(vlm=vlm)
        self.motion_scenario(worker)
        self.assertEqual(len(vlm.calls), 1)
        self.assertEqual(self.client.events, [])
        self.assertEqual(self.client.media, [])

    def test_vlm_none_suppresses_false_positive(self):
        vlm = FakeVlm(ok_result("none", present=False, confidence=0.9))
        worker = self.make_worker(vlm=vlm)
        self.motion_scenario(worker)
        self.assertEqual(len(vlm.calls), 1)
        self.assertEqual(self.client.events, [])
        self.assertEqual(self.client.media, [])

    def test_vlm_error_falls_back_to_motion_event(self):
        vlm = FakeVlm(VlmResult("error", "none", False, 0.0, "timeout"))
        worker = self.make_worker(vlm=vlm)
        self.motion_scenario(worker)
        [event] = self.client.events
        self.assertEqual(
            {k: event[k] for k in ("cat", "kind", "text", "zone")},
            {"cat": "gato", "kind": "motion", "text": "Movimiento en Comida.", "zone": "Comida"},
        )
        self.assertLessEqual(event["confidence"], 1.0)
        self.assertIn("imageUrl", event)
        self.assertIn("compareUrl", event)

    def test_vlm_skipped_falls_back_to_motion_event(self):
        vlm = FakeVlm(VlmResult("skipped", "none", False, 0.0, "límite"))
        worker = self.make_worker(vlm=vlm)
        self.motion_scenario(worker)
        self.assertEqual([e["kind"] for e in self.client.events], ["motion"])

    def test_fallback_can_be_disabled(self):
        vlm = FakeVlm(VlmResult("error", "none", False, 0.0, "timeout"))
        worker = self.make_worker(vlm=vlm, fallback_motion_events=False)
        self.motion_scenario(worker)
        self.assertEqual(self.client.events, [])

    def test_without_vlm_motion_event_is_posted(self):
        worker = self.make_worker(vlm=None)
        self.motion_scenario(worker)
        [event] = self.client.events
        self.assertEqual((event["kind"], event["cat"]), ("motion", "gato"))

    def test_without_vlm_and_fallback_disabled_nothing_is_posted(self):
        worker = self.make_worker(vlm=None, fallback_motion_events=False)
        self.motion_scenario(worker)
        self.assertEqual(self.client.events, [])

    def test_async_dispatch_drops_changes_while_one_is_running(self):
        gate = threading.Event()
        started = threading.Event()

        class BlockingVlm(FakeVlm):
            def verify_zone_change(inner, camera_id, zone, compare_image):
                started.set()
                gate.wait(5)
                return super().verify_zone_change(camera_id, zone, compare_image)

        vlm = BlockingVlm(ok_result("luna"))
        worker = self.make_worker(vlm=vlm)
        worker._async_vlm = True
        change = ZoneChange("pieza", FOOD, gray(10, (160, 96)), gray(240, (160, 96)), 0.5)
        worker._dispatch_zone_change(change)
        self.assertTrue(started.wait(5))
        worker._dispatch_zone_change(change)
        gate.set()
        worker.close(timeout=5)
        self.assertEqual(len(vlm.calls), 1)
        self.assertEqual(len(self.client.events), 1)

    def test_zone_change_errors_do_not_propagate(self):
        class ExplodingVlm:
            def verify_zone_change(self, *args):
                raise RuntimeError("fallo")

        worker = self.make_worker(vlm=ExplodingVlm())
        change = ZoneChange("pieza", FOOD, gray(10, (160, 96)), gray(240, (160, 96)), 0.5)
        with self.assertLogs("camo-vision", level="ERROR"):
            worker._dispatch_zone_change(change)


class EventSerializationTest(unittest.TestCase):
    def test_urls_only_when_present(self):
        bare = ActivityEvent("luna", "pieza", "zone", "t").to_dict()
        self.assertNotIn("imageUrl", bare)
        self.assertNotIn("compareUrl", bare)
        full = ActivityEvent(
            "luna", "pieza", "zone", "t", image_url="/api/media/a.webp", compare_url="/api/media/b.webp"
        ).to_dict()
        self.assertEqual((full["imageUrl"], full["compareUrl"]), ("/api/media/a.webp", "/api/media/b.webp"))


class HttpClientPostBytesTest(unittest.TestCase):
    def test_sends_raw_bytes_with_content_type(self):
        seen = {}

        class Fake:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            status = 201
            headers = {}

            def read(self):
                return b"{}"

        def fake_urlopen(request, timeout=None):
            seen.update(url=request.full_url, data=request.data, type=request.get_header("Content-type"),
                        method=request.get_method())
            return Fake()

        with mock.patch("worker.urllib.request.urlopen", fake_urlopen):
            response = HttpClient("http://srv/").post_bytes("/api/media", {"prefix": "a_b"}, b"RIFF")
        self.assertEqual(response.status, 201)
        self.assertEqual(
            seen,
            {"url": "http://srv/api/media?prefix=a_b", "data": b"RIFF", "type": "image/webp",
             "method": "POST"},
        )


if __name__ == "__main__":
    unittest.main()
