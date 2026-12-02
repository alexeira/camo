import io
import json
import sys
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PIL import Image  # noqa: E402

from activity import (  # noqa: E402
    EXIT_SECONDS,
    ActivityEngine,
    ActivityEvent,
    Zone,
    ZoneOccupancy,
)
from cats import GENERIC, PROFILE_GREY, PROFILE_ORANGE, Cat, Cats  # noqa: E402
from detector import CatTracker, Detection  # noqa: E402
from worker import Response, VisionWorker  # noqa: E402

TEST_CATS = Cats(
    (
        Cat("mochi", "Mochi", PROFILE_ORANGE, "#f97316"),
        Cat("cosito", "Cosito", PROFILE_GREY, "#cbd5e1"),
    )
)

ONLY_MOCHI = Cats((Cat("mochi", "Mochi", PROFILE_ORANGE, "#f97316"),))

REFRI = Zone(
    "refri",
    "comedor",
    "Refri",
    "Se subió al refri.",
    0.30,
    0.50,
    0.70,
    0.90,
    "Se bajó del refri.",
)

ON_FRIDGE = Detection("gato", 0.9, 0.40, 0.40, 0.60, 0.80)
OFF_FRIDGE = Detection("gato", 0.9, 0.05, 0.05, 0.20, 0.28)
ON_PIEZA = Detection("gato", 0.9, 0.40, 0.40, 0.60, 0.80)


class Clock:
    def __init__(self, now=1000.0):
        self.now = now

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


def box_key(box):
    return tuple(round(value, 3) for value in (box.x1, box.y1, box.x2, box.y2))


def labelled(label, box):
    return Detection(label, box.confidence, box.x1, box.y1, box.x2, box.y2)


def frame():
    buffer = io.BytesIO()
    Image.new("RGB", (160, 96), (100, 100, 100)).save(buffer, "JPEG")
    return buffer.getvalue()


class ZoneOccupancyTest(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.occupancy = ZoneOccupancy(TEST_CATS, clock=self.clock)

    def apply(self, detections, zones=None):
        return self.occupancy.apply("comedor", detections, [REFRI] if zones is None else zones)

    def test_occupied_zone_labels_every_cat_inside(self):
        self.occupancy.occupy("comedor", "Refri", "mochi")
        [grey] = self.apply([labelled("cosito", ON_FRIDGE)])
        self.assertEqual((grey.label, grey.color), ("mochi", "#f97316"))
        [generic] = self.apply([labelled(GENERIC, ON_FRIDGE)])
        self.assertEqual((generic.label, generic.color), ("mochi", "#f97316"))

    def test_detection_outside_the_zone_keeps_its_label(self):
        self.occupancy.occupy("comedor", "Refri", "mochi")
        [away] = self.apply([labelled("cosito", OFF_FRIDGE)])
        self.assertEqual(away.label, "cosito")

    def test_zone_exit_releases_only_for_its_occupant(self):
        self.occupancy.occupy("comedor", "Refri", "mochi")
        self.occupancy.record_event(
            ActivityEvent("cosito", "comedor", "zone_exit", "Se bajó.", "Refri")
        )
        self.occupancy.record_event(
            ActivityEvent("mochi", "comedor", "zone_exit", "Se bajó.", "Cama")
        )
        [still] = self.apply([labelled("cosito", ON_FRIDGE)])
        self.assertEqual(still.label, "mochi")

        self.occupancy.record_event(
            ActivityEvent("mochi", "comedor", "zone_exit", "Se bajó.", "Refri")
        )
        [free] = self.apply([labelled("cosito", ON_FRIDGE)])
        self.assertEqual(free.label, "cosito")

    def test_vlm_entry_occupies_and_vlm_exit_releases(self):
        self.occupancy.record_event(ActivityEvent(GENERIC, "comedor", "vlm_zone", "x", "Refri"))
        [generic_entry] = self.apply([labelled("cosito", ON_FRIDGE)])
        self.assertEqual(generic_entry.label, "cosito")

        self.occupancy.record_event(ActivityEvent("cosito", "comedor", "vlm_zone", "x", "Refri"))
        [entry] = self.apply([labelled("mochi", ON_FRIDGE)])
        self.assertEqual(entry.label, "cosito")

        self.occupancy.record_event(
            ActivityEvent("cosito", "comedor", "vlm_zone_exit", "x", "Refri")
        )
        [released] = self.apply([labelled("mochi", ON_FRIDGE)])
        self.assertEqual(released.label, "mochi")

    def test_absence_does_not_release_the_zone(self):
        self.occupancy.occupy("comedor", "Refri", "mochi")
        for _ in range(10):
            self.apply([])
            self.clock.advance(1.0)
        [grey] = self.apply([labelled("cosito", ON_FRIDGE)])
        self.assertEqual(grey.label, "mochi")

    def test_sustained_identity_outside_releases_the_zone(self):
        self.occupancy.occupy("comedor", "Refri", "mochi")
        away = labelled("mochi", OFF_FRIDGE)
        self.assertEqual(self.apply([away])[0].label, "cosito")
        self.clock.advance(EXIT_SECONDS / 3)
        self.assertEqual(self.apply([away])[0].label, "cosito")
        self.clock.advance(EXIT_SECONDS / 3)
        self.assertEqual(self.apply([away])[0].label, "cosito")
        self.clock.advance(EXIT_SECONDS / 3)
        self.assertEqual(self.apply([away])[0].label, "mochi")
        self.assertEqual(self.apply([labelled("cosito", ON_FRIDGE)])[0].label, "cosito")

    def test_outside_evidence_restarts_after_a_long_gap(self):
        self.occupancy.occupy("comedor", "Refri", "mochi")
        away = labelled("mochi", OFF_FRIDGE)
        self.apply([away])
        self.clock.advance(EXIT_SECONDS * 2)
        self.assertEqual(self.apply([away])[0].label, "cosito")
        self.clock.advance(EXIT_SECONDS / 2)
        self.assertEqual(self.apply([away])[0].label, "cosito")

    def test_back_inside_resets_outside_evidence(self):
        self.occupancy.occupy("comedor", "Refri", "mochi")
        away = labelled("mochi", OFF_FRIDGE)
        self.apply([away])
        self.clock.advance(2.0)
        self.apply([labelled("mochi", ON_FRIDGE)])
        self.clock.advance(2.0)
        self.assertEqual(self.apply([away])[0].label, "cosito")

    def test_single_identified_cat_falls_back_to_generic(self):
        occupancy = ZoneOccupancy(ONLY_MOCHI, clock=self.clock)
        occupancy.occupy("comedor", "Refri", "mochi")
        [away] = occupancy.apply("comedor", [labelled("mochi", OFF_FRIDGE)], [])
        self.assertEqual(away.label, GENERIC)


class FakeClient:
    def __init__(self):
        self.cameras = ["comedor"]
        self.timestamps = {"comedor": 0, "pieza": 0}
        self.events = []
        self.detections = []
        self.zones = [REFRI.to_dict()]
        self.history = []

    def get(self, path, params=None):
        if path == "/api/status":
            cameras = [{"id": cam, "online": True} for cam in self.cameras]
            return Response(200, {}, json.dumps({"cameras": cameras}).encode())
        if path == "/api/snapshot":
            cam = params["cam"]
            return Response(200, {"X-Camo-Timestamp": str(self.timestamps[cam])}, frame())
        if path == "/api/zones":
            return Response(200, {}, json.dumps({"zones": self.zones}).encode())
        if path == "/api/events":
            return Response(200, {}, json.dumps({"events": self.history}).encode())
        return Response(404, {}, b"")

    def post_json(self, path, params, payload):
        if path == "/api/events":
            self.events.append(payload)
        elif path == "/api/detections":
            self.detections.append({"cam": params.get("cam"), **payload})
        return Response(200, {}, b"{}")

    def labels_for(self, cam):
        posted = [d for d in self.detections if d["cam"] == cam]
        if not posted:
            return []
        return [(box["label"], box["color"]) for box in posted[-1]["boxes"]]


class ScriptedDetector:
    def __init__(self, pending):
        self.pending = pending

    def detect_image(self, image_rgb):
        return list(self.pending.pop(0)) if self.pending else []


class Harness(unittest.TestCase):
    cameras = ("comedor",)

    def setUp(self):
        self.client = FakeClient()
        self.client.cameras = list(self.cameras)
        self.clock = Clock()
        self.pending = []
        self.detector = ScriptedDetector(self.pending)
        self.profiles = {}
        patcher = mock.patch("worker.classify_cat", side_effect=self.classify)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.worker = VisionWorker(
            self.client,
            self.detector,
            CatTracker(0.5, clock=self.clock, cats=TEST_CATS),
            activity=ActivityEngine(clock=self.clock, cats=TEST_CATS),
            clock=self.clock,
            occupancy=ZoneOccupancy(TEST_CATS, clock=self.clock),
        )

    def classify(self, image_rgb, box):
        return self.profiles.get(box_key(box), (GENERIC, 0.0))

    def set_profile(self, box, profile, strength=1.0):
        self.profiles[box_key(box)] = (profile, strength)

    def poll(self, advance=1.0, **boxes):
        self.clock.advance(advance)
        self.pending[:] = [list(boxes.get(cam, [])) for cam in self.client.cameras]
        for cam in self.client.cameras:
            self.client.timestamps[cam] += 1
        self.worker.poll_once()

    def occupy_fridge(self):
        self.set_profile(ON_FRIDGE, PROFILE_ORANGE)
        self.poll(0.0, comedor=[ON_FRIDGE])
        self.poll(2.0, comedor=[ON_FRIDGE])
        self.assertEqual(
            [(event["cat"], event["text"]) for event in self.client.events],
            [("mochi", "Se subió al refri.")],
        )


class OccupancyWorkerTest(Harness):
    def test_occupied_zone_overrides_the_colour_reading(self):
        self.occupy_fridge()
        self.set_profile(ON_FRIDGE, PROFILE_GREY)
        for _ in range(4):
            self.poll(1.0, comedor=[ON_FRIDGE])
        self.assertEqual(self.client.labels_for("comedor"), [("mochi", "#f97316")])
        self.assertEqual([event["cat"] for event in self.client.events], ["mochi"])

    def test_losing_the_cat_keeps_the_zone_occupied(self):
        self.occupy_fridge()
        for _ in range(5):
            self.poll(1.0, comedor=[])
        self.set_profile(ON_FRIDGE, PROFILE_GREY)
        self.poll(1.0, comedor=[ON_FRIDGE])
        self.assertEqual(self.client.labels_for("comedor"), [("mochi", "#f97316")])

    def test_mochi_seen_outside_for_exit_seconds_frees_the_zone(self):
        self.occupy_fridge()
        self.set_profile(OFF_FRIDGE, PROFILE_ORANGE)
        for _ in range(3):
            self.poll(1.0, comedor=[OFF_FRIDGE])
        self.assertEqual(self.client.labels_for("comedor"), [("cosito", "#cbd5e1")])
        self.poll(1.0, comedor=[OFF_FRIDGE])
        self.assertEqual(self.client.labels_for("comedor"), [("mochi", "#f97316")])

    def test_zone_exit_event_frees_the_zone(self):
        self.occupy_fridge()
        self.worker._post_event(
            ActivityEvent("mochi", "comedor", "zone_exit", "Se bajó del refri.", "Refri")
        )
        self.set_profile(ON_FRIDGE, PROFILE_GREY)
        self.poll(1.0, comedor=[ON_FRIDGE])
        self.poll(1.0, comedor=[ON_FRIDGE])
        self.assertEqual(self.client.labels_for("comedor"), [("cosito", "#cbd5e1")])

    def test_vlm_events_share_the_occupancy(self):
        self.worker._post_event(ActivityEvent("cosito", "comedor", "vlm_zone", "Está.", "Refri"))
        self.set_profile(ON_FRIDGE, PROFILE_ORANGE)
        self.poll(1.0, comedor=[ON_FRIDGE])
        self.assertEqual(self.client.labels_for("comedor"), [("cosito", "#cbd5e1")])
        self.worker._post_event(
            ActivityEvent("cosito", "comedor", "vlm_zone_exit", "Salió.", "Refri")
        )
        self.poll(1.0, comedor=[ON_FRIDGE])
        self.assertEqual(self.client.labels_for("comedor"), [("mochi", "#f97316")])


class SecondCameraOccupancyTest(Harness):
    cameras = ("comedor", "pieza")

    def test_mochi_outside_the_occupied_zone_is_not_in_two_places(self):
        self.occupy_fridge()
        self.set_profile(ON_PIEZA, PROFILE_ORANGE)
        self.poll(1.0, comedor=[], pieza=[ON_PIEZA])
        self.assertEqual(self.client.labels_for("pieza"), [("cosito", "#cbd5e1")])


def past_event(kind, cat, hours_ago, zone="Refri"):
    created = datetime.now(timezone.utc) - timedelta(hours=hours_ago)
    return {
        "cat": cat,
        "cameraId": "comedor",
        "zone": zone,
        "kind": kind,
        "createdAt": created.strftime("%Y-%m-%dT%H:%M:%S.%f000Z"),
    }


class RestoredOccupancyTest(Harness):
    def grey_on_fridge_label(self):
        self.set_profile(ON_FRIDGE, PROFILE_GREY)
        self.poll(1.0, comedor=[ON_FRIDGE])
        self.poll(1.0, comedor=[ON_FRIDGE])
        return self.client.labels_for("comedor")

    def test_entry_before_restart_still_occupies_the_zone(self):
        self.client.history = [past_event("zone", "mochi", 1)]
        self.assertEqual(self.grey_on_fridge_label(), [("mochi", "#f97316")])

    def test_exit_before_restart_leaves_the_zone_free(self):
        self.client.history = [
            past_event("vlm_zone_exit", "mochi", 0.5),
            past_event("zone", "mochi", 1),
        ]
        self.assertEqual(self.grey_on_fridge_label(), [("cosito", "#cbd5e1")])

    def test_entry_older_than_the_window_is_ignored(self):
        self.client.history = [past_event("zone", "mochi", 13)]
        self.assertEqual(self.grey_on_fridge_label(), [("cosito", "#cbd5e1")])


if __name__ == "__main__":
    unittest.main()
