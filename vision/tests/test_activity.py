import io
import json
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PIL import Image  # noqa: E402

from activity import ActivityEngine, ActivityEvent, Zone, match_zone  # noqa: E402
from detector import CatTracker, Detection  # noqa: E402
from worker import HttpClient, VisionWorker  # noqa: E402
from cats import PROFILE_GREY, PROFILE_ORANGE, Cat, Cats  # noqa: E402

TEST_CATS = Cats(
    (
        Cat("luna", "Luna", PROFILE_ORANGE, "#f97316"),
        Cat("milo", "Milo", PROFILE_GREY, "#cbd5e1"),
    )
)



class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


def cat(label="luna", x1=0.40, y1=0.40, x2=0.60, y2=0.80, confidence=0.9):
    return Detection(label, confidence, x1, y1, x2, y2)


FOOD = Zone("food", "pieza", "Comida", "Fue a comer.", 0.30, 0.50, 0.70, 0.90)
BED = Zone("bed", "pieza", "Cama", "Se subió a la cama.", 0.0, 0.0, 0.25, 0.30)
PLAIN = Zone("plain", "pieza", "Patio", "", 0.30, 0.50, 0.70, 0.90)
FRIDGE = Zone(
    "fridge", "pieza", "Refri", "Se subió al refri.", 0.30, 0.50, 0.70, 0.90, "Se bajó del refri."
)
FAR = cat(x1=0.05, y1=0.05, x2=0.20, y2=0.28)


class MatchZoneTest(unittest.TestCase):
    def test_foot_point_inside_zone(self):
        self.assertEqual(match_zone(cat(), [BED, FOOD]), FOOD)

    def test_no_zone_when_far_and_overlap_small(self):
        self.assertIsNone(match_zone(cat(), [BED]))

    def test_overlap_threshold_matches_when_foot_is_outside(self):
        box = cat(x1=0.10, y1=0.10, x2=0.50, y2=0.50)
        zone = Zone("z", "pieza", "Mesa", "", 0.0, 0.0, 0.35, 0.35)
        self.assertEqual(match_zone(box, [zone]), zone)
        small = Zone("s", "pieza", "Borde", "", 0.0, 0.0, 0.15, 0.15)
        self.assertIsNone(match_zone(box, [small]))

    def test_prefers_larger_intersection_then_smaller_area(self):
        box = cat(x1=0.20, y1=0.40, x2=0.80, y2=0.80)
        wide = Zone("wide", "pieza", "Ancha", "", 0.0, 0.5, 1.0, 1.0)
        narrow = Zone("narrow", "pieza", "Angosta", "", 0.45, 0.5, 0.55, 1.0)
        self.assertEqual(match_zone(box, [narrow, wide]), wide)
        inside = cat()
        big = Zone("big", "pieza", "Grande", "", 0.0, 0.0, 1.0, 1.0)
        small = Zone("small", "pieza", "Chica", "", 0.3, 0.3, 0.7, 0.9)
        self.assertEqual(match_zone(inside, [big, small]), small)


class ActivityEngineTest(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.engine = ActivityEngine(clock=self.clock, cats=TEST_CATS)

    def run_for(self, cam, detections, zones, seconds, step=0.5):
        out = []
        elapsed = 0.0
        while elapsed <= seconds:
            out.extend(self.engine.process(cam, detections, zones))
            self.clock.advance(step)
            elapsed += step
        return out

    def texts(self, events):
        return [(e.cat, e.kind, e.text) for e in events]

    def test_zone_dwell_emits_once_with_action(self):
        events = self.run_for("pieza", [cat()], [FOOD], 5)
        self.assertEqual(self.texts(events), [("luna", "zone", "Fue a comer.")])
        self.assertEqual(events[0].zone, "Comida")

    def test_zone_without_action_uses_name(self):
        events = self.run_for("pieza", [cat()], [PLAIN], 3)
        self.assertEqual(events[0].text, "Está en Patio.")

    def test_zone_exit_emits_exit_action(self):
        self.run_for("pieza", [cat()], [FRIDGE], 3)
        events = self.run_for("pieza", [FAR], [FRIDGE], 4)
        self.assertEqual(self.texts(events), [("luna", "zone_exit", "Se bajó del refri.")])
        self.assertEqual(events[0].zone, "Refri")

    def test_zone_without_exit_action_emits_no_exit_event(self):
        self.run_for("pieza", [cat()], [FOOD], 3)
        self.assertEqual(self.run_for("pieza", [FAR], [FOOD], 5), [])

    def test_exit_cooldown_does_not_block_entry(self):
        self.engine = ActivityEngine(cooldown_seconds=4.0, clock=self.clock, cats=TEST_CATS)
        zones = [FRIDGE]
        self.run_for("pieza", [cat()], zones, 3)
        exits = self.run_for("pieza", [FAR], zones, 4)
        self.assertEqual([e.kind for e in exits], ["zone_exit"])
        again = self.run_for("pieza", [cat()], zones, 3)
        self.assertEqual([e.kind for e in again], ["zone"])

    def test_no_event_before_dwell(self):
        self.assertEqual(self.run_for("pieza", [cat()], [FOOD], 1.0), [])

    def test_ignores_generic_cat(self):
        self.assertEqual(self.run_for("pieza", [cat("gato")], [FOOD], 10), [])

    def test_two_cats_emit_independently(self):
        detections = [cat("luna"), cat("milo", x1=0.1, y1=0.1, x2=0.2, y2=0.28)]
        events = self.run_for("pieza", detections, [FOOD, BED], 4)
        self.assertEqual(
            {(e.cat, e.text) for e in events},
            {("luna", "Fue a comer."), ("milo", "Se subió a la cama.")},
        )

    def test_zone_change_emits_new_zone(self):
        first = self.run_for("pieza", [cat()], [FOOD, BED], 3)
        bed_cat = cat(x1=0.05, y1=0.05, x2=0.20, y2=0.28)
        second = self.run_for("pieza", [bed_cat], [FOOD, BED], 3)
        self.assertEqual([e.text for e in first], ["Fue a comer."])
        self.assertEqual([e.text for e in second], ["Se subió a la cama."])

    def test_cooldown_blocks_reentry_until_expired(self):
        zones = [FOOD, BED]
        self.run_for("pieza", [cat()], zones, 3)
        for _ in range(8):
            self.engine.process("pieza", [], zones)
            self.clock.advance(1.0)
        again = self.run_for("pieza", [cat()], zones, 3)
        self.assertEqual(again, [])
        self.clock.advance(200)
        later = self.run_for("pieza", [cat()], zones, 3)
        self.assertEqual([e.text for e in later], ["Fue a comer."])

    def test_staying_in_zone_does_not_repeat_after_cooldown(self):
        events = self.run_for("pieza", [cat()], [FOOD], 400, step=2.0)
        self.assertEqual([e.kind for e in events if e.kind == "zone"], ["zone"])

    def test_camera_change_announced_once_stable(self):
        self.run_for("pieza", [cat()], [], 2)
        events = self.run_for("comedor", [cat()], [], 3)
        self.assertEqual(self.texts(events), [("luna", "camera_change", "Pasó a comedor.")])

    def test_camera_flicker_is_not_announced(self):
        self.run_for("pieza", [cat()], [], 2)
        self.engine.process("comedor", [cat()], [])
        self.clock.advance(0.5)
        self.assertEqual(self.engine.process("pieza", [cat()], []), [])
        self.clock.advance(0.5)
        self.assertEqual(self.engine.process("comedor", [cat()], []), [])

    def test_first_sighting_and_reappearance_after_absence(self):
        first = self.run_for("pieza", [cat()], [], 2)
        self.assertEqual(self.texts(first), [("luna", "seen", "Apareció en pieza.")])
        self.clock.advance(301)
        back = self.run_for("pieza", [cat()], [], 2)
        self.assertEqual(self.texts(back), [("luna", "seen", "Apareció en pieza.")])

    def test_short_absence_is_not_reappearance(self):
        self.run_for("pieza", [cat()], [], 2)
        self.clock.advance(60)
        self.assertEqual(self.run_for("pieza", [cat()], [], 2), [])

    def test_zone_event_wins_over_simultaneous_seen_event(self):
        events = self.run_for("pieza", [cat()], [FOOD], 4)
        self.assertEqual(self.texts(events), [("luna", "zone", "Fue a comer.")])
        self.clock.advance(1)
        self.assertEqual(self.engine.process("pieza", [cat()], [FOOD]), [])

    def test_seen_event_is_emitted_when_zone_dwell_is_on_cooldown(self):
        self.engine = ActivityEngine(cooldown_seconds=1000.0, clock=self.clock, cats=TEST_CATS)
        self.run_for("pieza", [cat()], [FOOD], 3)
        self.clock.advance(301)
        events = self.run_for("pieza", [cat()], [FOOD], 3)
        self.assertEqual([e.kind for e in events], ["seen"])

    def test_resting_in_zone_after_long_stillness(self):
        zone = Zone("bed", "pieza", "cama", "Se subió a la cama.", 0.3, 0.5, 0.7, 0.9)
        events = self.run_for("pieza", [cat()], [zone], 310, step=2.0)
        self.assertIn(("luna", "resting", "Descansando en cama."), self.texts(events))
        self.assertEqual(sum(e.kind == "resting" for e in events), 1)

    def test_resting_without_zone_uses_camera(self):
        events = self.run_for("pieza", [cat()], [], 310, step=2.0)
        self.assertIn(("luna", "resting", "Descansando en pieza."), self.texts(events))

    def test_movement_prevents_resting(self):
        out = []
        for i in range(70):
            shift = 0.1 if i % 2 else 0.0
            out.extend(self.engine.process("pieza", [cat(x1=0.3 + shift, x2=0.5 + shift)], []))
            self.clock.advance(5.0)
        self.assertNotIn("resting", [e.kind for e in out])

    def test_rest_cooldown_limits_repeats(self):
        events = self.run_for("pieza", [cat()], [], 1500, step=2.0)
        self.assertEqual(sum(e.kind == "resting" for e in events), 1)


class ZoneDictTest(unittest.TestCase):
    def test_exit_action_round_trips(self):
        zone = Zone.from_dict(
            {"id": "z", "cameraId": "pieza", "name": "Refri", "action": "sube",
             "exitAction": "baja", "x1": 0, "y1": 0, "x2": 1, "y2": 1}
        )
        self.assertEqual(zone.exit_action, "baja")
        self.assertEqual(zone.to_dict()["exitAction"], "baja")

    def test_missing_exit_action_is_empty_and_omitted(self):
        zone = Zone.from_dict(
            {"id": "z", "cameraId": "pieza", "name": "Refri", "action": "sube",
             "x1": 0, "y1": 0, "x2": 1, "y2": 1}
        )
        self.assertEqual(zone.exit_action, "")
        self.assertNotIn("exitAction", zone.to_dict())


class ActivityEventTest(unittest.TestCase):
    def test_to_dict_uses_server_field_names(self):
        event = ActivityEvent("luna", "pieza", "zone", "Fue a comer.", "Comida", 0.87654)
        self.assertEqual(
            event.to_dict(),
            {"cat": "luna", "cameraId": "pieza", "kind": "zone", "text": "Fue a comer.",
             "zone": "Comida", "confidence": 0.877},
        )


def jpeg_bytes():
    buffer = io.BytesIO()
    Image.new("RGB", (64, 48), (120, 120, 120)).save(buffer, "JPEG")
    return buffer.getvalue()


class FakeActivityServer:
    def __init__(self):
        self.zones_status = 200
        self.zones = [
            {"id": "food", "cameraId": "pieza", "name": "Comida", "action": "Fue a comer.",
             "x1": 0.3, "y1": 0.5, "x2": 0.7, "y2": 0.9}
        ]
        self.timestamp = 0
        self.zone_requests = 0
        self.events = []
        owner = self
        body = jpeg_bytes()

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def reply(self, status, payload=b"", headers=()):
                self.send_response(status)
                for name, value in headers:
                    self.send_header(name, value)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def do_GET(self):
                if self.path == "/api/status":
                    payload = json.dumps({"cameras": [{"id": "pieza", "online": True}]}).encode()
                    self.reply(200, payload)
                elif self.path.startswith("/api/snapshot"):
                    self.reply(200, body, [("X-Camo-Timestamp", str(owner.timestamp))])
                elif self.path == "/api/zones":
                    owner.zone_requests += 1
                    if owner.zones_status != 200:
                        self.reply(owner.zones_status)
                    else:
                        self.reply(200, json.dumps({"zones": owner.zones}).encode())
                else:
                    self.reply(404)

            def do_POST(self):
                raw = self.rfile.read(int(self.headers["Content-Length"]))
                if self.path.startswith("/api/media"):
                    self.reply(404)
                    return
                payload = json.loads(raw)
                if self.path == "/api/events":
                    owner.events.append(payload)
                self.reply(200)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_port}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


class FakeImageDetector:
    def detect_image(self, image_rgb):
        return [Detection("gato", 0.9, 0.4, 0.4, 0.6, 0.8)]


class WorkerActivityTest(unittest.TestCase):
    def setUp(self):
        self.server = FakeActivityServer()
        self.addCleanup(self.server.close)
        self.clock = Clock()
        patcher = mock.patch("worker.classify_cat", return_value=(PROFILE_ORANGE, 1.0))
        patcher.start()
        self.addCleanup(patcher.stop)
        self.worker = self.make_worker(15.0)

    def make_worker(self, zones_refresh_seconds):
        return VisionWorker(
            HttpClient(self.server.url),
            FakeImageDetector(),
            CatTracker(clock=self.clock, cats=TEST_CATS),
            activity=ActivityEngine(clock=self.clock, cats=TEST_CATS),
            zones_refresh_seconds=zones_refresh_seconds,
            clock=self.clock,
        )

    def poll(self, advance):
        self.clock.advance(advance)
        self.server.timestamp += 1
        self.worker.poll_once()

    def test_fetches_zones_and_posts_zone_event(self):
        self.poll(0)
        self.assertEqual(self.server.events, [])
        self.poll(2.0)
        self.assertEqual(self.server.zone_requests, 1)
        [event] = self.server.events
        self.assertEqual(
            {k: event[k] for k in ("cat", "cameraId", "kind", "text", "zone")},
            {"cat": "luna", "cameraId": "pieza", "kind": "zone", "text": "Fue a comer.",
             "zone": "Comida"},
        )

    def test_refreshes_zones_only_after_interval(self):
        self.poll(0)
        self.poll(1)
        self.assertEqual(self.server.zone_requests, 1)
        self.poll(15)
        self.assertEqual(self.server.zone_requests, 2)

    def test_zone_fetch_failure_keeps_cached_zones(self):
        self.worker = self.make_worker(1.0)
        self.poll(0)
        self.server.zones_status = 404
        self.poll(1.0)
        self.poll(1.0)
        self.assertEqual(self.server.zone_requests, 3)
        self.assertEqual([e["text"] for e in self.server.events], ["Fue a comer."])

    def test_without_zones_posts_arrival_event(self):
        self.server.zones = []
        self.poll(0)
        self.poll(1.6)
        self.assertEqual([e["text"] for e in self.server.events], ["Apareció en pieza."])


if __name__ == "__main__":
    unittest.main()
