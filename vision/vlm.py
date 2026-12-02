from __future__ import annotations

import base64
import datetime
import io
import json
import logging
import re
import threading
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from PIL import Image

from activity import Zone
from cats import GENERIC, Cats
from motion import encode_jpeg

log = logging.getLogger("camo-vision")

REFERENCE_MAX_SIDE = 256
USER_AGENT = "camo-vision/1.0"
PROMPT = (
    "La imagen es una comparación de la cámara '{camera}', zona '{zone}': a la izquierda "
    "ANTES y a la derecha DESPUÉS. Clasifica la transición de la zona: 'entered' si en "
    "DESPUÉS hay un gato que no estaba en ANTES, 'left' si en ANTES había un gato que ya "
    "no está en DESPUÉS, 'none' si no cambió. "
    "{household}"
    'Responde SOLO con JSON estricto: {{"transition": "entered"|"left"|"none", '
    '"cat": {choices}, "confidence": 0.0-1.0, "reason": "..."}}'
)


def _valid_cats(cats: Cats) -> tuple[str, ...]:
    return (*cats.ids, GENERIC, "none")


def build_prompt(cats: Cats, camera: str, zone: str) -> str:
    names = [cat.name for cat in cats.cats]
    household = ""
    if names:
        joined = names[0] if len(names) == 1 else ", ".join(names[:-1]) + " y " + names[-1]
        verb = "es el gato" if len(names) == 1 else "son los gatos"
        household = f"{joined} {verb} de la casa; las imágenes de referencia, si hay, los muestran. "
    choices = "|".join(f'"{cat_id}"' for cat_id in _valid_cats(cats))
    return PROMPT.format(camera=camera, zone=zone, household=household, choices=choices)


@dataclass(frozen=True)
class VlmResult:
    status: str
    cat: str
    present: bool
    confidence: float
    reason: str
    transition: str = "none"


def _skipped(reason: str) -> VlmResult:
    return VlmResult("skipped", "none", False, 0.0, reason)


def _failed(reason: str) -> VlmResult:
    return VlmResult("error", "none", False, 0.0, reason)


def _data_url(mime: str, data: bytes) -> str:
    return f"data:{mime};base64,{base64.b64encode(data).decode()}"


def _load_references(cats: Cats) -> list[tuple[str, str]]:
    references: list[tuple[str, str]] = []
    for cat in cats.cats:
        if not cat.photo:
            continue
        try:
            with Image.open(Path(cat.photo)) as source:
                image = source.convert("RGB")
            image.thumbnail((REFERENCE_MAX_SIDE, REFERENCE_MAX_SIDE))
            buffer = io.BytesIO()
            image.save(buffer, "PNG")
        except (OSError, ValueError) as err:
            log.warning("referencia de %s no disponible: %s", cat.name, err)
            continue
        references.append((cat.name, _data_url("image/png", buffer.getvalue())))
    return references


def _extract_json(text: str) -> dict:
    candidates = [text.strip()]
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if fenced:
        candidates.append(fenced.group(1).strip())
    start, end = text.find("{"), text.rfind("}")
    if 0 <= start < end:
        candidates.append(text[start : end + 1])
    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except ValueError:
            continue
        if isinstance(parsed, dict):
            return parsed
    raise ValueError("la respuesta no contiene un objeto JSON")


def _as_bool(value) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in ("true", "yes", "si", "sí", "1")
    return bool(value)


def _transition(parsed: dict) -> str:
    raw = str(parsed.get("transition", "")).strip().lower()
    if raw in ("entered", "left", "none"):
        return raw
    return "entered" if _as_bool(parsed.get("present", False)) else "none"


def _normalize(parsed: dict, cats: Cats) -> VlmResult:
    transition = _transition(parsed)
    cat = str(parsed.get("cat", "none")).strip().lower()
    if cat not in _valid_cats(cats):
        cat = GENERIC if transition != "none" else "none"
    if transition == "none":
        cat = "none"
    elif cat == "none" and transition == "left":
        cat = GENERIC
    try:
        confidence = min(1.0, max(0.0, float(parsed.get("confidence", 0.0))))
    except (TypeError, ValueError):
        confidence = 0.0
    return VlmResult(
        "ok", cat, transition == "entered", confidence, str(parsed.get("reason", "")), transition
    )


def _message_text(body: bytes) -> str:
    content = json.loads(body)["choices"][0]["message"]["content"]
    if isinstance(content, list):
        content = "".join(
            part.get("text", "") for part in content if isinstance(part, dict)
        )
    if not isinstance(content, str) or not content.strip():
        raise ValueError("respuesta del modelo vacía")
    return content


class VlmVerifier:
    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str = "",
        timeout: float = 25.0,
        max_tokens: int = 1500,
        daily_limit: int = 80,
        min_interval: float = 30.0,
        cats: Cats = Cats(),
        clock: Callable[[], float] = time.monotonic,
        date_fn: Callable[[], object] | None = None,
        opener=None,
    ) -> None:
        self._url = self._endpoint(base_url)
        self._model = model
        self._api_key = api_key
        self._timeout = timeout
        self._max_tokens = max_tokens
        self._daily_limit = daily_limit
        self._min_interval = min_interval
        self._clock = clock
        self._date_fn = date_fn or datetime.date.today
        self._opener = opener or urllib.request.urlopen
        self._cats = cats
        self._references = _load_references(cats)
        self._lock = threading.Lock()
        self._day: object = None
        self._calls_today = 0
        self._last_call: float | None = None

    @staticmethod
    def _endpoint(base_url: str) -> str:
        url = base_url.rstrip("/")
        if url.endswith("/chat/completions"):
            return url
        if url.endswith("/v1"):
            return f"{url}/chat/completions"
        return f"{url}/v1/chat/completions"

    def verify_zone_change(self, camera_id: str, zone: Zone, compare_image) -> VlmResult:
        try:
            limited = self._reserve_call()
            if limited:
                return _skipped(limited)
            return self._ask(camera_id, zone, compare_image)
        except Exception as err:
            log.warning("verificación VLM fallida: %s: %s", type(err).__name__, err)
            return _failed(f"{type(err).__name__}: {err}")

    def _reserve_call(self) -> str:
        with self._lock:
            today, now = self._date_fn(), self._clock()
            if today != self._day:
                self._day, self._calls_today = today, 0
            if self._calls_today >= self._daily_limit:
                return "límite diario alcanzado"
            if self._last_call is not None and now - self._last_call < self._min_interval:
                return "intervalo mínimo entre llamadas"
            self._calls_today += 1
            self._last_call = now
            return ""

    def _ask(self, camera_id: str, zone: Zone, compare_image) -> VlmResult:
        content: list[dict] = [
            {"type": "text", "text": build_prompt(self._cats, camera_id, zone.name)}
        ]
        for name, url in self._references:
            content.append({"type": "text", "text": f"Referencia de {name}:"})
            content.append({"type": "image_url", "image_url": {"url": url}})
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": _data_url("image/jpeg", encode_jpeg(compare_image))},
            }
        )
        payload = {
            "model": self._model,
            "messages": [{"role": "user", "content": content}],
            "max_tokens": self._max_tokens,
            "temperature": 0.1,
        }
        headers = {"Content-Type": "application/json", "User-Agent": USER_AGENT}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        request = urllib.request.Request(
            self._url, data=json.dumps(payload).encode(), headers=headers, method="POST"
        )
        with self._opener(request, timeout=self._timeout) as response:
            body = response.read()
        return _normalize(_extract_json(_message_text(body)), self._cats)
