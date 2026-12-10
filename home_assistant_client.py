from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from urllib import error, parse, request


class HomeAssistantError(RuntimeError):
    """Помилка взаємодії з Home Assistant."""


@dataclass(frozen=True)
class HomeAssistantSettings:
    url: str
    token: str
    light_entity_id: str
    fan_entity_id: str = ""
    tft_entity_id: str = ""
    tv_entity_id: str = ""

    @classmethod
    def from_env(cls) -> "HomeAssistantSettings":
        return cls(
            url=os.getenv("DOMIVKO_HA_URL", "http://127.0.0.1:8080").rstrip("/"),
            token=os.getenv("DOMIVKO_HA_TOKEN", "").strip(),
            light_entity_id=os.getenv("DOMIVKO_HA_LIGHT_ENTITY_ID", "").strip(),
            fan_entity_id=os.getenv("DOMIVKO_HA_FAN_ENTITY_ID", "").strip(),
            tft_entity_id=os.getenv("DOMIVKO_HA_TFT_ENTITY_ID", "").strip(),
            tv_entity_id=os.getenv("DOMIVKO_HA_TV_ENTITY_ID", "").strip(),
        )

# Визначення фізичних пристроїв експерименту.
def is_physical_device(device_name: str, room_name: str) -> bool:
    return room_name == "Вітальня" and device_name in {"Світло", "Кондиціонер", "Телевізор"}


class HomeAssistantClient:
    def __init__(self, settings: HomeAssistantSettings | None = None, *, timeout: float = 4.0):
        self.settings = settings or HomeAssistantSettings.from_env()
        self.timeout = timeout

    def _request(self, method: str, path: str, data: dict | None = None):
        if not self.settings.token:
            raise HomeAssistantError("DOMIVKO_HA_TOKEN не заданий")
        body = None if data is None else json.dumps(data).encode("utf-8")
        req = request.Request(
            self.settings.url + path,
            data=body,
            method=method,
            headers={
                "Authorization": f"Bearer {self.settings.token}",
                "Content-Type": "application/json",
            },
        )
        try:
            with request.urlopen(req, timeout=self.timeout) as response:
                raw = response.read()
                return json.loads(raw.decode("utf-8")) if raw else None
        except error.HTTPError as exc:
            if exc.code in (401, 403):
                reason = "Неправильний токен або недостатньо прав"
            elif exc.code == 404:
                reason = "Адресу API або entity_id не знайдено"
            else:
                reason = f"HTTP {exc.code}"
            raise HomeAssistantError(reason) from exc
        except (error.URLError, TimeoutError, OSError) as exc:
            raise HomeAssistantError("Home Assistant недоступний за DOMIVKO_HA_URL") from exc
        except (UnicodeError, ValueError) as exc:
            raise HomeAssistantError("Некоректна відповідь Home Assistant") from exc

    def states(self) -> list[dict]:
        return self._request("GET", "/api/states")

    def get_state(self, entity_id: str) -> str:
        if not entity_id or "." not in entity_id:
            raise HomeAssistantError("Потрібен точний entity_id (наприклад, light.example)")
        result = self._request("GET", "/api/states/" + parse.quote(entity_id, safe="."))
        return str(result.get("state", "unknown"))

    def set_light(self, on: bool, *, confirmation_timeout: float = 2.0) -> dict:
        entity_id = self.settings.light_entity_id
        if not entity_id.startswith("light."):
            raise HomeAssistantError("Задай DOMIVKO_HA_LIGHT_ENTITY_ID із доменом light.")

        expected = "on" if on else "off"
        previous = self.get_state(entity_id)
        if previous == expected:
            return {"status": "already_in_state", "state": previous, "entity_id": entity_id}
        if previous in ("unavailable", "unknown"):
            raise HomeAssistantError(f"Пристрій {entity_id} недоступний (state={previous})")

        service = "turn_on" if on else "turn_off"
        self._request("POST", f"/api/services/light/{service}", {"entity_id": entity_id})
        deadline = time.monotonic() + confirmation_timeout
        while True:
            actual = self.get_state(entity_id)
            if actual == expected:
                return {"status": "executed", "state": actual, "entity_id": entity_id}
            if time.monotonic() >= deadline:
                # Команда може виконатися із затримкою, тому повторний запит не надсилається.
                raise HomeAssistantError(
                    f"Команду надіслано, але стан {entity_id} не підтверджено (state={actual})"
                )
            time.sleep(0.2)

    def set_fan(self, on: bool, *, confirmation_timeout: float = 3.0) -> dict:
        entity_id = self.settings.fan_entity_id
        domain = entity_id.split(".", 1)[0]
        if domain not in {"switch", "fan"} or "." not in entity_id:
            raise HomeAssistantError("Задай DOMIVKO_HA_FAN_ENTITY_ID (switch.* або fan.*)")
        expected = "on" if on else "off"
        previous = self.get_state(entity_id)
        if previous == expected:
            return {"status": "already_in_state", "state": expected, "entity_id": entity_id}
        if previous in {"unknown", "unavailable"}:
            raise HomeAssistantError(f"Вентилятор недоступний (state={previous})")
        service = "turn_on" if on else "turn_off"
        self._request("POST", f"/api/services/{domain}/{service}", {"entity_id": entity_id})
        deadline = time.monotonic() + confirmation_timeout
        while True:
            actual = self.get_state(entity_id)
            if actual == expected:
                return {"status": "executed", "state": actual, "entity_id": entity_id}
            if time.monotonic() >= deadline:
                raise HomeAssistantError(f"Команду надіслано, але стан вентилятора не підтверджено: {actual}")
            time.sleep(0.2)

    def set_tv(self, on: bool, *, confirmation_timeout: float = 3.0) -> dict:
        entity_id = self.settings.tv_entity_id
        if not entity_id.startswith("switch."):
            raise HomeAssistantError("Задай DOMIVKO_HA_TV_ENTITY_ID (switch.*)")
        expected = "on" if on else "off"
        previous = self.get_state(entity_id)
        if previous == expected:
            return {"status": "already_in_state", "state": expected, "entity_id": entity_id}
        if previous in {"unknown", "unavailable"}:
            raise HomeAssistantError(f"Телевізор недоступний (state={previous})")
        self._request("POST", f"/api/services/switch/turn_{'on' if on else 'off'}",
                      {"entity_id": entity_id})
        deadline = time.monotonic() + confirmation_timeout
        while True:
            actual = self.get_state(entity_id)
            if actual == expected:
                return {"status": "executed", "state": actual, "entity_id": entity_id}
            if time.monotonic() >= deadline:
                raise HomeAssistantError(f"Команда TV надіслана, але стан не підтверджено: {actual}")
            time.sleep(0.2)

    def set_tft_text(self, text: str, *, confirmation_timeout: float = 3.0) -> dict:
        entity_id = self.settings.tft_entity_id
        if not entity_id.startswith("text."):
            raise HomeAssistantError("Задай DOMIVKO_HA_TFT_ENTITY_ID (text.*)")
        value = text.strip()
        if not value or len(value) > 24 or not value.isprintable():
            raise HomeAssistantError("Текст для TFT має містити 1–24 друковані символи")
        previous = self.get_state(entity_id)
        if previous in {"unknown", "unavailable"}:
            raise HomeAssistantError(f"TFT недоступний (state={previous})")
        if previous == value:
            return {"status": "already_in_state", "state": value, "entity_id": entity_id}
        self._request("POST", "/api/services/text/set_value", {"entity_id": entity_id, "value": value})
        deadline = time.monotonic() + confirmation_timeout
        while True:
            actual = self.get_state(entity_id)
            if actual == value:
                return {"status": "executed", "state": value, "entity_id": entity_id}
            if time.monotonic() >= deadline:
                raise HomeAssistantError(f"Текст надіслано, але стан TFT не підтверджено: {actual!r}")
            time.sleep(0.2)


def execute_light_action(on: bool) -> dict:
    def execute_light_action(on: bool) -> dict:
    """Керування освітленням без підміни помилки програмною симуляцією."""
    client = HomeAssistantClient()
    try:
        result = client.set_light(on)
        return {
            "status": result["status"],
            "device": "Світло",
            "action": "Увімкнення" if on else "Вимкнення",
            "result": f"Home Assistant: {result['entity_id']} = {result['state']}",
            "error": None,
        }
    except HomeAssistantError as exc:
        return {
            "status": "failed", "device": "Світло",
            "action": "Увімкнення" if on else "Вимкнення",
            "result": None, "error": str(exc),
        }


def execute_fan_action(on: bool) -> dict:
    try:
        result = HomeAssistantClient().set_fan(on)
        return {"status": result["status"], "device": "Вентилятор",
                "action": "Увімкнення" if on else "Вимкнення",
                "result": f"Home Assistant: {result['entity_id']} = {result['state']}", "error": None}
    except HomeAssistantError as exc:
        return {"status": "failed", "device": "Вентилятор", "action": "Увімкнення" if on else "Вимкнення",
                "result": None, "error": str(exc)}


def execute_tft_action(value: str) -> dict:
    try:
        result = HomeAssistantClient().set_tft_text(value)
        return {"status": result["status"], "device": "TFT-екран", "action": "Виведення тексту",
                "result": f"Home Assistant: {result['entity_id']} = {result['state']}", "error": None}
    except HomeAssistantError as exc:
        return {"status": "failed", "device": "TFT-екран", "action": "Виведення тексту",
                "result": None, "error": str(exc)}


def execute_tv_action(on: bool) -> dict:
    try:
        result = HomeAssistantClient().set_tv(on)
        return {"status": result["status"], "device": "Телевізор",
                "action": "Увімкнення" if on else "Вимкнення",
                "result": f"Home Assistant: {result['entity_id']} = {result['state']}", "error": None}
    except HomeAssistantError as exc:
        return {"status": "failed", "device": "Телевізор",
                "action": "Увімкнення" if on else "Вимкнення", "result": None, "error": str(exc)}


def execute_ac_action(on: bool) -> dict:
    # Вентилятор використовується як фізичний прототип кондиціонера.
    result = execute_fan_action(on)
    result["device"] = "Кондиціонер"
    return result
