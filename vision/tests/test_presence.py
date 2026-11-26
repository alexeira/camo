import json
import subprocess
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from presence import (  # noqa: E402
    Config,
    Controller,
    Presence,
    ip_for_mac,
    load_config,
    parse_arping,
    probe,
)

MAC = "aa:bb:cc:dd:ee:ff"

REPLY = """ARPING 192.168.100.50 from 192.168.100.8 wlan0
Unicast reply from 192.168.100.50 [AA:BB:CC:DD:EE:FF]  3.210ms
Sent 3 probes (1 broadcast(s))
Received 1 response(s)
"""

NO_REPLY = """ARPING 192.168.100.50 from 192.168.100.8 wlan0
Sent 3 probes (3 broadcast(s))
Received 0 response(s)
"""

OTHER_DEVICE = REPLY.replace("AA:BB:CC:DD:EE:FF", "11:22:33:44:55:66")


def config(**overrides) -> Config:
    base = dict(mac=MAC, ip="192.168.100.50", iface="wlan0", interval=30, away_after=600, unit="camo-vision.service")
    return Config(**{**base, **overrides})


class FakeSystem:
    def __init__(self, arping_output=NO_REPLY, arping_code=1, neigh="[]") -> None:
        self.arping_output = arping_output
        self.arping_code = arping_code
        self.neigh = neigh
        self.calls: list[list[str]] = []

    def __call__(self, cmd):
        self.calls.append(cmd)
        if cmd[0] == "arping":
            return subprocess.CompletedProcess(cmd, self.arping_code, self.arping_output, "")
        if cmd[0] == "ip":
            return subprocess.CompletedProcess(cmd, 0, self.neigh, "")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    def home(self) -> None:
        self.arping_output, self.arping_code = REPLY, 0

    def away(self) -> None:
        self.arping_output, self.arping_code = NO_REPLY, 1

    def unit_actions(self) -> list[str]:
        return [c[1] for c in self.calls if c[0] == "systemctl"]


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


class PresenceTest(unittest.TestCase):
    def test_away_until_first_reply(self):
        presence = Presence(away_after=600)
        self.assertFalse(presence.update(0, seen=False))
        self.assertTrue(presence.update(10, seen=True))

    def test_stays_home_through_grace_period(self):
        presence = Presence(away_after=600)
        presence.update(0, seen=True)
        self.assertTrue(presence.update(599, seen=False))
        self.assertFalse(presence.update(600, seen=False))


class ParsingTest(unittest.TestCase):
    def test_reply_from_expected_mac(self):
        self.assertTrue(parse_arping(REPLY, MAC))

    def test_no_reply(self):
        self.assertFalse(parse_arping(NO_REPLY, MAC))

    def test_reply_from_other_device_holding_the_ip(self):
        self.assertFalse(parse_arping(OTHER_DEVICE, MAC))

    def test_ip_for_mac_ignores_failed_and_ipv6_entries(self):
        neigh = json.dumps([
            {"dst": "192.168.100.9", "state": ["FAILED"]},
            {"dst": "fe80::1", "lladdr": MAC, "state": ["REACHABLE"]},
            {"dst": "192.168.100.50", "lladdr": MAC.upper(), "state": ["STALE"]},
        ])
        self.assertEqual(ip_for_mac(neigh, MAC), "192.168.100.50")

    def test_ip_for_mac_unknown(self):
        self.assertIsNone(ip_for_mac("[]", MAC))
        self.assertIsNone(ip_for_mac("not json", MAC))


class ProbeTest(unittest.TestCase):
    def test_uses_neighbor_table_when_ip_not_configured(self):
        system = FakeSystem(REPLY, 0, json.dumps([{"dst": "192.168.100.50", "lladdr": MAC, "state": ["REACHABLE"]}]))
        self.assertTrue(probe(config(ip=""), system))
        self.assertEqual(system.calls[-1][-1], "192.168.100.50")

    def test_not_seen_when_mac_absent_from_neighbor_table(self):
        system = FakeSystem(REPLY, 0)
        self.assertFalse(probe(config(ip=""), system))
        self.assertFalse(any(c[0] == "arping" for c in system.calls))

    def test_arping_error_counts_as_not_seen(self):
        self.assertFalse(probe(config(), FakeSystem("arping: socket: Operation not permitted", 2)))


class ControllerTest(unittest.TestCase):
    def setUp(self):
        self.system = FakeSystem()
        self.clock = Clock()
        self.controller = Controller(config(), self.system, self.clock)

    def tick_at(self, now):
        self.clock.now = now
        self.controller.tick()

    def test_starts_vision_when_phone_absent_at_boot(self):
        self.tick_at(0)
        self.assertEqual(self.system.unit_actions(), ["start"])

    def test_stops_on_arrival_and_starts_after_grace(self):
        self.system.home()
        self.tick_at(0)
        self.system.away()
        self.tick_at(300)
        self.tick_at(599)
        self.tick_at(600)
        self.assertEqual(self.system.unit_actions(), ["stop", "start"])

    def test_only_acts_on_transitions(self):
        self.system.home()
        for now in (0, 30, 60):
            self.tick_at(now)
        self.assertEqual(self.system.unit_actions(), ["stop"])

    def test_probe_exception_counts_as_not_seen(self):
        def broken(cmd):
            if cmd[0] == "arping":
                raise subprocess.TimeoutExpired(cmd, 15)
            return self.system(cmd)

        controller = Controller(config(), broken, self.clock)
        controller.tick()
        self.assertEqual(self.system.unit_actions(), ["start"])

    def test_release_restarts_vision_when_home(self):
        self.system.home()
        self.tick_at(0)
        self.controller.release()
        self.assertEqual(self.system.unit_actions(), ["stop", "start"])

    def test_release_is_noop_when_away(self):
        self.tick_at(0)
        self.controller.release()
        self.assertEqual(self.system.unit_actions(), ["start"])


class LoadConfigTest(unittest.TestCase):
    def test_defaults(self):
        cfg = load_config({"CAMO_PRESENCE_MAC": "AA:BB:CC:DD:EE:FF"})
        self.assertEqual(cfg, config(ip=""))

    def test_rejects_missing_or_invalid_mac(self):
        for env in ({}, {"CAMO_PRESENCE_MAC": "aa:bb"}):
            with self.assertRaises(SystemExit):
                load_config(env)


if __name__ == "__main__":
    unittest.main()
