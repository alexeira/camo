"""Detiene camo-vision mientras el iPhone está en la LAN de casa y lo arranca al salir.

Corre como root: arping de iputils necesita CAP_NET_RAW y systemctl debe
controlar una unit de sistema. Solo usa la biblioteca estándar para correr con
el python3 del sistema, fuera del venv de camo-vision.
"""

from __future__ import annotations

import json
import logging
import os
import re
import signal
import subprocess
import threading
import time
from dataclasses import dataclass
from typing import Callable

log = logging.getLogger("camo-presence")

REPLY_RE = re.compile(r"reply from (\S+) \[([0-9A-Fa-f:]{17})\]")
LIVE_NEIGH_STATES = {"REACHABLE", "STALE", "DELAY", "PROBE"}


@dataclass(frozen=True)
class Config:
    mac: str
    ip: str
    iface: str
    interval: float
    away_after: float
    unit: str


def load_config(env=os.environ) -> Config:
    mac = env.get("CAMO_PRESENCE_MAC", "").strip().lower()
    if not re.fullmatch(r"([0-9a-f]{2}:){5}[0-9a-f]{2}", mac):
        raise SystemExit("CAMO_PRESENCE_MAC falta o no es una MAC válida (aa:bb:cc:dd:ee:ff)")
    return Config(
        mac=mac,
        ip=env.get("CAMO_PRESENCE_IP", "").strip(),
        iface=env.get("CAMO_PRESENCE_IFACE", "wlan0"),
        interval=float(env.get("CAMO_PRESENCE_INTERVAL", "30")),
        away_after=float(env.get("CAMO_PRESENCE_AWAY_AFTER", "600")),
        unit=env.get("CAMO_PRESENCE_UNIT", "camo-vision.service"),
    )


class Presence:
    """Está en casa si el teléfono respondió dentro de los últimos `away_after` segundos.

    Sin ninguna respuesta desde el arranque se considera fuera, para que la
    detección quede activa cuando no hay certeza.
    """

    def __init__(self, away_after: float) -> None:
        self._away_after = away_after
        self._last_seen: float | None = None

    def update(self, now: float, seen: bool) -> bool:
        if seen:
            self._last_seen = now
        return self._last_seen is not None and now - self._last_seen < self._away_after


def parse_arping(output: str, mac: str) -> bool:
    return any(found.lower() == mac for _, found in REPLY_RE.findall(output))


def ip_for_mac(neigh_json: str, mac: str) -> str | None:
    try:
        entries = json.loads(neigh_json or "[]")
    except ValueError:
        return None
    for entry in entries:
        if (
            str(entry.get("lladdr", "")).lower() == mac
            and ":" not in str(entry.get("dst", ""))
            and LIVE_NEIGH_STATES & set(entry.get("state") or [])
        ):
            return entry["dst"]
    return None


Runner = Callable[[list[str]], subprocess.CompletedProcess]


def run(cmd: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=15)


def probe(config: Config, runner: Runner = run) -> bool:
    target = config.ip
    if not target:
        neigh = runner(["ip", "-j", "neigh", "show", "dev", config.iface])
        target = ip_for_mac(neigh.stdout, config.mac) or ""
    if not target:
        return False
    result = runner(["arping", "-c", "3", "-w", "5", "-I", config.iface, target])
    if result.returncode == 2:
        log.warning("arping falló: %s", (result.stderr or result.stdout).strip())
        return False
    return parse_arping(result.stdout, config.mac)


def set_unit(unit: str, active: bool, runner: Runner = run) -> None:
    action = "start" if active else "stop"
    result = runner(["systemctl", action, unit])
    if result.returncode != 0:
        log.error("systemctl %s %s falló: %s", action, unit, result.stderr.strip())


class Controller:
    def __init__(self, config: Config, runner: Runner = run, clock=time.monotonic) -> None:
        self._config = config
        self._runner = runner
        self._clock = clock
        self._presence = Presence(config.away_after)
        self._home: bool | None = None

    def tick(self) -> None:
        try:
            seen = probe(self._config, self._runner)
        except (OSError, subprocess.SubprocessError) as err:
            log.warning("no se pudo sondear el teléfono: %s", err)
            seen = False
        home = self._presence.update(self._clock(), seen)
        if home == self._home:
            return
        self._home = home
        log.info(
            "%s → camo-vision %s",
            "en casa" if home else "fuera",
            "detenido" if home else "activo",
        )
        set_unit(self._config.unit, active=not home, runner=self._runner)

    def release(self) -> None:
        if self._home:
            log.info("presencia detenida → camo-vision activo")
            set_unit(self._config.unit, active=True, runner=self._runner)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    config = load_config()
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())

    controller = Controller(config)
    log.info(
        "vigilando %s en %s (fuera tras %ds sin respuesta)",
        config.mac,
        config.iface,
        config.away_after,
    )
    while not stop.is_set():
        controller.tick()
        stop.wait(config.interval)
    controller.release()


if __name__ == "__main__":
    main()
