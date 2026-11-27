import io
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PIL import Image  # noqa: E402

from cats import DEFAULT_COLOR, PROFILE_GREY, PROFILE_ORANGE, Cat, Cats  # noqa: E402
from detector import (  # noqa: E402
    CatTracker,
    CropSampler,
    Detection,
    DetectionSmoother,
    classify_cat,
    letterbox,
    parse_yolo_output,
)
from worker import HttpClient, VisionWorker  # noqa: E402

TEST_CATS = Cats(
    (
        Cat("luna", "Luna", PROFILE_ORANGE, "#f97316"),
        Cat("milo", "Milo", PROFILE_GREY, "#cbd5e1"),
    )
)


def make_rows(rows):
    """rows: lista de (cx, cy, w, h, class_id, score) -> matriz [N, 84]."""
    out = np.zeros((len(rows), 84), dtype=np.float32)
    for i, (cx, cy, w, h, cls, score) in enumerate(rows):
        out[i, :4] = (cx, cy, w, h)
        out[i, 4 + cls] = score
    return out


class LetterboxTest(unittest.TestCase):
    def test_landscape(self):
        tensor, scale, pad_x, pad_y = letterbox(np.zeros((720, 1280, 3), np.uint8))
        self.assertEqual(tensor.shape, (1, 3, 640, 640))
        self.assertEqual(tensor.dtype, np.float32)
        self.assertAlmostEqual(scale, 0.5)
        self.assertEqual((pad_x, pad_y), (0.0, 140.0))
        self.assertAlmostEqual(float(tensor[0, 0, 0, 0]), 114 / 255.0, places=5)
        self.assertAlmostEqual(float(tensor[0, 0, 320, 320]), 0.0)

    def test_portrait(self):
        tensor, scale, pad_x, pad_y = letterbox(np.full((1280, 720, 3), 255, np.uint8))
        self.assertAlmostEqual(scale, 0.5)
        self.assertEqual((pad_x, pad_y), (140.0, 0.0))
        self.assertAlmostEqual(float(tensor[0, 0, 320, 0]), 114 / 255.0, places=5)
        self.assertAlmostEqual(float(tensor[0, 0, 320, 320]), 1.0, places=5)

    def test_square(self):
        tensor, scale, pad_x, pad_y = letterbox(np.zeros((640, 640, 3), np.uint8))
        self.assertEqual((scale, pad_x, pad_y), (1.0, 0.0, 0.0))
        self.assertEqual(float(tensor.max()), 0.0)

    def test_rectangular_480x640(self):
        tensor, scale, pad_x, pad_y = letterbox(np.zeros((720, 1280, 3), np.uint8), (480, 640))
        self.assertEqual(tensor.shape, (1, 3, 480, 640))
        self.assertAlmostEqual(scale, 0.5)
        self.assertEqual((pad_x, pad_y), (0.0, 60.0))
        self.assertAlmostEqual(float(tensor[0, 0, 0, 0]), 114 / 255.0, places=5)
        self.assertAlmostEqual(float(tensor[0, 0, 240, 320]), 0.0)


class ParseYoloOutputTest(unittest.TestCase):
    ARGS = (1280, 720, 0.5, 0.0, 140.0)

    def parse(self, rows, layout="rows", **kwargs):
        matrix = make_rows(rows)
        if layout == "features":
            matrix = matrix.T
        return parse_yolo_output(matrix[None], *self.ARGS, **kwargs)

    def test_both_layouts(self):
        rows = [(320, 320, 100, 100, 15, 0.9)]
        for layout in ("rows", "features"):
            self.assertEqual(len(self.parse(rows, layout)), 1, layout)

    def test_two_dimensional_inputs(self):
        matrix = make_rows([(320, 320, 100, 100, 15, 0.9)])
        self.assertEqual(len(parse_yolo_output(matrix, *self.ARGS)), 1)
        self.assertEqual(len(parse_yolo_output(matrix.T, *self.ARGS)), 1)

    def test_filters_class(self):
        rows = [(320, 320, 100, 100, 0, 0.9), (320, 320, 100, 100, 2, 0.9)]
        self.assertEqual(self.parse(rows), [])

    def test_accepts_cat_and_dog(self):
        rows = [(150, 320, 100, 100, 15, 0.6), (500, 320, 100, 100, 16, 0.9)]
        self.assertEqual([round(d.confidence, 1) for d in self.parse(rows)], [0.9, 0.6])

    def test_single_class_override(self):
        rows = [(150, 320, 100, 100, 15, 0.6), (500, 320, 100, 100, 16, 0.9)]
        dets = self.parse(rows, class_id=15)
        self.assertEqual([round(d.confidence, 1) for d in dets], [0.6])

    def test_same_box_scoring_cat_and_dog_is_one_detection(self):
        out = make_rows([(320, 320, 200, 200, 15, 0.4)])
        out[0, 4 + 16] = 0.7
        dets = parse_yolo_output(out[None], *self.ARGS)
        self.assertEqual(len(dets), 1)
        self.assertAlmostEqual(dets[0].confidence, 0.7, places=5)

    def test_confidence_threshold(self):
        rows = [(320, 320, 100, 100, 15, 0.24)]
        self.assertEqual(self.parse(rows), [])
        self.assertEqual(len(self.parse(rows, conf_threshold=0.2)), 1)

    def test_exact_unletterbox(self):
        # caja en el espacio 640: x 160..480, y 240..400 -> imagen 1280x720
        [det] = self.parse([(320, 320, 320, 160, 15, 0.8)])
        self.assertAlmostEqual(det.x1, 320 / 1280, places=5)
        self.assertAlmostEqual(det.x2, 960 / 1280, places=5)
        self.assertAlmostEqual(det.y1, 200 / 720, places=5)
        self.assertAlmostEqual(det.y2, 520 / 720, places=5)
        self.assertEqual(det.label, "gato")
        self.assertAlmostEqual(det.confidence, 0.8, places=5)

    def test_exact_unletterbox_rectangular_480x640(self):
        [det] = parse_yolo_output(
            make_rows([(320, 240, 320, 160, 15, 0.8)])[None], 1280, 720, 0.5, 0.0, 60.0
        )
        self.assertAlmostEqual(det.x1, 320 / 1280, places=5)
        self.assertAlmostEqual(det.x2, 960 / 1280, places=5)
        self.assertAlmostEqual(det.y1, 200 / 720, places=5)
        self.assertAlmostEqual(det.y2, 520 / 720, places=5)

    def test_clamps_to_unit_range(self):
        [det] = self.parse([(320, 320, 800, 800, 15, 0.8)])
        self.assertEqual((det.x1, det.y1, det.x2, det.y2), (0.0, 0.0, 1.0, 1.0))

    def test_discards_degenerate_boxes(self):
        self.assertEqual(self.parse([(320, 320, 0, 0, 15, 0.9)]), [])
        self.assertEqual(self.parse([(320, 10, 100, 20, 15, 0.9)]), [])

    def test_nms_merges_overlapping(self):
        rows = [(320, 320, 200, 200, 15, 0.9), (324, 322, 200, 200, 15, 0.6)]
        dets = self.parse(rows)
        self.assertEqual(len(dets), 1)
        self.assertAlmostEqual(dets[0].confidence, 0.9, places=5)

    def test_nms_keeps_separate_cats(self):
        rows = [(150, 320, 100, 100, 15, 0.6), (500, 320, 100, 100, 15, 0.9)]
        dets = self.parse(rows)
        self.assertEqual([round(d.confidence, 1) for d in dets], [0.9, 0.6])

    def test_rejects_unknown_shape(self):
        with self.assertRaises(ValueError):
            parse_yolo_output(np.zeros((1, 10, 20), np.float32), *self.ARGS)

    def test_to_dict(self):
        d = Detection("gato", 0.5, 0.1, 0.2, 0.3, 0.4).to_dict()
        self.assertEqual(d["color"], "#e2e8f0")
        self.assertEqual(set(d), {"label", "confidence", "x1", "y1", "x2", "y2", "color"})

    def test_to_dict_includes_track_id_only_when_set(self):
        d = Detection("luna", 0.5, 0.1, 0.2, 0.3, 0.4, track_id="pieza-3").to_dict()
        self.assertEqual(d["trackId"], "pieza-3")
        self.assertNotIn("track_id", d)


class SmootherTest(unittest.TestCase):
    def setUp(self):
        self.now = 100.0
        self.smoother = DetectionSmoother(1.5, clock=lambda: self.now)
        self.cat = [Detection("gato", 0.9, 0.1, 0.1, 0.5, 0.5)]

    def test_holds_within_window(self):
        self.smoother.update("a", self.cat)
        self.now += 1.4
        self.assertEqual(self.smoother.update("a", []), self.cat)

    def test_expires_after_window(self):
        self.smoother.update("a", self.cat)
        self.now += 1.6
        self.assertEqual(self.smoother.update("a", []), [])
        self.now += 0.1
        self.assertEqual(self.smoother.update("a", []), [])

    def test_new_detection_replaces_held(self):
        self.smoother.update("a", self.cat)
        other = [Detection("gato", 0.7, 0.2, 0.2, 0.6, 0.6)]
        self.assertEqual(self.smoother.update("a", other), other)

    def test_cameras_are_independent_and_prune(self):
        self.smoother.update("a", self.cat)
        self.smoother.update("b", self.cat)
        self.smoother.prune(["b"])
        self.assertEqual(self.smoother.update("a", []), [])
        self.assertEqual(self.smoother.update("b", []), self.cat)


def jpeg_bytes(width=64, height=48, color=(128, 128, 128)):
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buffer, "JPEG")
    return buffer.getvalue()


class FakeDetector:
    def __init__(self, results):
        self.results = list(results)
        self.calls = 0

    def detect_jpeg(self, jpeg_bytes):
        self.calls += 1
        return self.results.pop(0)


class FakeImageDetector(FakeDetector):
    def detect_image(self, image_rgb):
        self.calls += 1
        return self.results.pop(0)


class FakeServer:
    def __init__(self):
        self.cameras = [{"id": "pieza", "online": True}, {"id": "off", "online": False}]
        self.snapshot_status = 200
        self.timestamp = "2026-01-01T00:00:00.000000001Z"
        self.snapshot_requests = []
        self.posts = []
        self.body = b"jpeg"
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                if self.path == "/api/status":
                    body = json.dumps({"cameras": owner.cameras}).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                elif self.path.startswith("/api/snapshot"):
                    owner.snapshot_requests.append(self.path)
                    if owner.snapshot_status != 200:
                        self.send_response(owner.snapshot_status)
                        self.send_header("Content-Length", "0")
                        self.end_headers()
                        return
                    body = owner.body
                    self.send_response(200)
                    self.send_header("X-Camo-Timestamp", owner.timestamp)
                else:
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                length = int(self.headers["Content-Length"])
                owner.posts.append((self.path, json.loads(self.rfile.read(length))))
                self.send_response(200)
                self.send_header("Content-Length", "0")
                self.end_headers()

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_port}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


class VisionWorkerTest(unittest.TestCase):
    def setUp(self):
        self.server = FakeServer()
        self.addCleanup(self.server.close)
        self.cat = Detection("gato", 0.87, 0.45, 0.62, 0.66, 0.79)

    def worker(self, results):
        self.detector = FakeDetector(results)
        return VisionWorker(HttpClient(self.server.url), self.detector, DetectionSmoother())

    def tracking_worker(self, results, sampler=None):
        self.server.body = jpeg_bytes()
        self.detector = FakeImageDetector(results)
        return VisionWorker(
            HttpClient(self.server.url), self.detector, CatTracker(clock=lambda: 0.0), sampler
        )

    def test_posts_expected_json_for_online_cameras_only(self):
        worker = self.worker([[self.cat]])
        worker.poll_once()
        self.assertEqual(self.server.snapshot_requests, ["/api/snapshot?cam=pieza"])
        self.assertEqual(
            self.server.posts,
            [("/api/detections?cam=pieza", {"boxes": [self.cat.to_dict()]})],
        )
        self.assertEqual(
            self.server.posts[0][1]["boxes"][0],
            {"label": "gato", "confidence": 0.87, "x1": 0.45, "y1": 0.62,
             "x2": 0.66, "y2": 0.79, "color": "#e2e8f0"},
        )

    def test_skips_repeated_timestamp(self):
        worker = self.worker([[self.cat], [self.cat]])
        worker.poll_once()
        worker.poll_once()
        self.assertEqual(self.detector.calls, 1)
        self.assertEqual(len(self.server.posts), 1)
        self.server.timestamp = "2026-01-01T00:00:01Z"
        worker.poll_once()
        self.assertEqual(self.detector.calls, 2)
        self.assertEqual(len(self.server.posts), 2)

    def test_handles_missing_snapshot(self):
        worker = self.worker([])
        for status in (503, 404):
            self.server.snapshot_status = status
            worker.poll_once()
        self.assertEqual(self.detector.calls, 0)
        self.assertEqual(self.server.posts, [])

    def test_empty_frame_is_held_by_smoother(self):
        worker = self.worker([[self.cat], []])
        worker.poll_once()
        self.server.timestamp = "2026-01-01T00:00:01Z"
        worker.poll_once()
        self.assertEqual(self.server.posts[1][1]["boxes"], [self.cat.to_dict()])

    def test_posts_label_color_and_track_id(self):
        worker = self.tracking_worker([[self.cat]])
        worker.poll_once()
        [(path, payload)] = self.server.posts
        self.assertEqual(path, "/api/detections?cam=pieza")
        self.assertEqual(
            payload["boxes"],
            [{"label": "gato", "confidence": 0.87, "x1": 0.45, "y1": 0.62, "x2": 0.66,
              "y2": 0.79, "color": DEFAULT_COLOR, "trackId": "pieza-1"}],
        )

    def test_track_id_is_stable_across_frames(self):
        moved = Detection("gato", 0.8, 0.46, 0.62, 0.67, 0.79)
        worker = self.tracking_worker([[self.cat], [moved]])
        worker.poll_once()
        self.server.timestamp = "2026-01-01T00:00:01Z"
        worker.poll_once()
        ids = [p[1]["boxes"][0]["trackId"] for p in self.server.posts]
        self.assertEqual(ids, ["pieza-1", "pieza-1"])

    def test_saves_sample_crops(self):
        with tempfile.TemporaryDirectory() as crop_dir:
            sampler = CropSampler(crop_dir)
            worker = self.tracking_worker([[self.cat]], sampler)
            worker.poll_once()
            [name] = os.listdir(crop_dir)
            self.assertTrue(name.endswith("_pieza_gato_0.87.jpg"))

    def test_survives_unreachable_server(self):
        worker = self.worker([])
        self.server.close()
        worker.poll_once()
        worker.poll_once()
        self.assertEqual(self.detector.calls, 0)


def cat_frame(cat_pixels, background=(128, 128, 128), tint=(1.0, 1.0, 1.0)):
    """Fotograma 200x200 con un gato en x 50..150, y 50..150 (mitad del color del gato, mitad blanco)."""
    image = np.full((200, 200, 3), background, dtype=np.float32)
    patch = np.empty((100, 100, 3), dtype=np.float32)
    patch[:] = (235, 232, 228)
    patch[:, :60] = cat_pixels
    image[50:150, 50:150] = patch
    return np.clip(image * np.array(tint, dtype=np.float32), 0, 255).astype(np.uint8)


CAT_BOX = Detection("gato", 0.9, 0.25, 0.25, 0.75, 0.75)
ORANGE_FUR = (205, 120, 45)
GREY_FUR = (105, 108, 112)


class ClassifyCatTest(unittest.TestCase):
    def test_orange_and_white_is_luna(self):
        label, strength = classify_cat(cat_frame(ORANGE_FUR), CAT_BOX)
        self.assertEqual(label, PROFILE_ORANGE)
        self.assertGreater(strength, 0.0)

    def test_grey_and_white_is_milo(self):
        label, strength = classify_cat(cat_frame(GREY_FUR), CAT_BOX)
        self.assertEqual(label, PROFILE_GREY)
        self.assertGreater(strength, 0.0)

    def test_grey_and_white_under_warm_light_is_still_milo(self):
        frame = cat_frame(GREY_FUR, tint=(1.22, 1.0, 0.72))
        self.assertEqual(classify_cat(frame, CAT_BOX)[0], PROFILE_GREY)

    def test_orange_under_warm_light_is_still_luna(self):
        frame = cat_frame(ORANGE_FUR, tint=(1.15, 1.0, 0.8))
        self.assertEqual(classify_cat(frame, CAT_BOX)[0], PROFILE_ORANGE)

    def test_ambiguous_colors_are_generic_cat(self):
        self.assertEqual(classify_cat(cat_frame((40, 80, 160)), CAT_BOX), ("gato", 0.0))

    def test_tiny_box_is_generic_cat(self):
        tiny = Detection("gato", 0.9, 0.5, 0.5, 0.52, 0.52)
        self.assertEqual(classify_cat(cat_frame(ORANGE_FUR), tiny), ("gato", 0.0))


def box(x1, y1, x2, y2, confidence=0.9):
    return Detection("gato", confidence, x1, y1, x2, y2)


class CatTrackerTest(unittest.TestCase):
    def setUp(self):
        self.now = 100.0
        self.tracker = CatTracker(1.0, clock=lambda: self.now, cats=TEST_CATS)

    def test_matches_by_iou(self):
        [first] = self.tracker.update("a", [box(0.2, 0.2, 0.5, 0.5)])
        self.now += 0.3
        [second] = self.tracker.update("a", [box(0.22, 0.2, 0.52, 0.5)])
        self.assertEqual(first.track_id, "a-1")
        self.assertEqual(second.track_id, "a-1")

    def test_matches_by_center_distance_when_moving_fast(self):
        self.tracker.update("a", [box(0.10, 0.2, 0.20, 0.3)])
        self.now += 0.3
        [moved] = self.tracker.update("a", [box(0.28, 0.2, 0.38, 0.3)])
        self.assertEqual(moved.track_id, "a-1")

    def test_far_detection_starts_new_track(self):
        self.tracker.update("a", [box(0.1, 0.1, 0.2, 0.2)])
        dets = self.tracker.update("a", [box(0.1, 0.1, 0.2, 0.2), box(0.8, 0.8, 0.9, 0.9)])
        self.assertEqual(sorted(d.track_id for d in dets), ["a-1", "a-2"])

    def test_identity_is_stable_through_glitches(self):
        det = [box(0.2, 0.2, 0.5, 0.5)]
        for _ in range(5):
            self.now += 0.3
            self.tracker.update("a", det, [(PROFILE_GREY, 1.0)])
        self.now += 0.3
        [out] = self.tracker.update("a", det, [(PROFILE_ORANGE, 1.0)])
        self.assertEqual((out.label, out.color), ("milo", TEST_CATS.color("milo")))

    def test_identity_flips_with_sustained_evidence(self):
        det = [box(0.2, 0.2, 0.5, 0.5)]
        self.tracker.update("a", det, [(PROFILE_GREY, 1.0)])
        for _ in range(6):
            self.now += 0.3
            [out] = self.tracker.update("a", det, [(PROFILE_ORANGE, 1.0)])
        self.assertEqual((out.label, out.color), ("luna", TEST_CATS.color("luna")))

    def test_no_evidence_stays_generic(self):
        [out] = self.tracker.update("a", [box(0.2, 0.2, 0.5, 0.5)], [("gato", 0.0)])
        self.assertEqual((out.label, out.color), ("gato", DEFAULT_COLOR))

    def test_holds_last_box_then_expires(self):
        self.tracker.update("a", [box(0.2, 0.2, 0.5, 0.5)], [(PROFILE_ORANGE, 1.0)])
        self.now += 0.9
        [held] = self.tracker.update("a", [])
        self.assertEqual((held.label, held.x1), ("luna", 0.2))
        self.assertNotIn(held.track_id, self.tracker.fresh_track_ids)
        self.now += 0.2
        self.assertEqual(self.tracker.update("a", []), [])

    def test_prune_drops_inactive_cameras(self):
        self.tracker.update("a", [box(0.2, 0.2, 0.5, 0.5)])
        self.tracker.update("b", [box(0.2, 0.2, 0.5, 0.5)])
        self.tracker.prune(["b"])
        self.assertEqual(self.tracker.update("a", []), [])
        self.assertEqual(len(self.tracker.update("b", [])), 1)

    def test_cameras_have_independent_tracks(self):
        [a] = self.tracker.update("a", [box(0.2, 0.2, 0.5, 0.5)])
        [b] = self.tracker.update("b", [box(0.2, 0.2, 0.5, 0.5)])
        self.assertEqual((a.track_id, b.track_id), ("a-1", "b-1"))


class CropSamplerTest(unittest.TestCase):
    def setUp(self):
        self.now = 0.0
        self.image = cat_frame(ORANGE_FUR)

    def sampler(self, crop_dir, **kwargs):
        return CropSampler(crop_dir, clock=lambda: self.now, **kwargs)

    def test_disabled_without_directory(self):
        for crop_dir in (None, ""):
            self.sampler(crop_dir).maybe_save("a", "luna", self.image, CAT_BOX)

    def test_saves_jpeg_with_padding(self):
        with tempfile.TemporaryDirectory() as crop_dir:
            self.sampler(crop_dir).maybe_save("a", "luna", self.image, CAT_BOX)
            [name] = os.listdir(crop_dir)
            self.assertRegex(name, r"^\d+_a_luna_0\.90\.jpg$")
            with Image.open(os.path.join(crop_dir, name)) as crop:
                self.assertEqual(crop.format, "JPEG")
                self.assertEqual(crop.size, (120, 120))

    def test_throttles_per_camera_and_label(self):
        with tempfile.TemporaryDirectory() as crop_dir:
            sampler = self.sampler(crop_dir, min_interval_seconds=60.0)
            sampler.maybe_save("a", "luna", self.image, CAT_BOX)
            self.now = 59.0
            sampler.maybe_save("a", "luna", self.image, CAT_BOX)
            self.assertEqual(len(os.listdir(crop_dir)), 1)
            sampler.maybe_save("a", "milo", self.image, CAT_BOX)
            sampler.maybe_save("b", "luna", self.image, CAT_BOX)
            self.assertEqual(len(os.listdir(crop_dir)), 3)
            self.now = 61.0
            time.sleep(0.01)
            sampler.maybe_save("a", "luna", self.image, CAT_BOX)
            self.assertEqual(len(os.listdir(crop_dir)), 4)

    def test_keeps_only_max_files_dropping_oldest(self):
        with tempfile.TemporaryDirectory() as crop_dir:
            sampler = self.sampler(crop_dir, min_interval_seconds=0.0, max_files=3)
            for index in range(5):
                with open(os.path.join(crop_dir, f"{1000000000000 + index}_old.jpg"), "wb"):
                    pass
            sampler.maybe_save("a", "luna", self.image, CAT_BOX)
            names = sorted(os.listdir(crop_dir))
            self.assertEqual(len(names), 3)
            self.assertEqual(names[:2], ["1000000000003_old.jpg", "1000000000004_old.jpg"])

    def test_io_errors_do_not_raise(self):
        with tempfile.TemporaryDirectory() as parent:
            blocker = os.path.join(parent, "file")
            with open(blocker, "wb"):
                pass
            sampler = self.sampler(os.path.join(blocker, "crops"), min_interval_seconds=0.0)
            with self.assertLogs("camo-vision", level="ERROR") as logs:
                sampler.maybe_save("a", "luna", self.image, CAT_BOX)
                sampler.maybe_save("a", "luna", self.image, CAT_BOX)
            self.assertEqual(len(logs.records), 1)


if __name__ == "__main__":
    unittest.main()
