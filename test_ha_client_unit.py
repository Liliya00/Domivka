"""Offline tests: python -m unittest test_ha_client_unit.py"""

import json
import unittest
from unittest.mock import patch
from urllib.error import URLError

from home_assistant_client import (
    HomeAssistantClient, HomeAssistantError, HomeAssistantSettings,
    is_physical_device,
)


class FakeResponse:
    def __init__(self, payload):
        self.data = json.dumps(payload).encode()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self):
        return self.data


class HomeAssistantClientTest(unittest.TestCase):
    def setUp(self):
        self.client = HomeAssistantClient(HomeAssistantSettings(
            "http://127.0.0.1:8080", "test-token", "light.domivko_white_led",
            "switch.domivko_esp32_fan", "text.domivko_esp32_tft"
        ))

    def test_routes_only_living_room_light(self):
        self.assertTrue(is_physical_device("Світло", "Вітальня"))
        self.assertTrue(is_physical_device("Кондиціонер", "Вітальня"))
        self.assertTrue(is_physical_device("Телевізор", "Вітальня"))
        self.assertFalse(is_physical_device("Світло", "Кухня"))
        self.assertFalse(is_physical_device("Телевізор", "Кухня"))

    def test_confirms_service_and_current_state(self):
        calls = []

        def fake_open(req, timeout):
            calls.append((req.get_method(), req.full_url, req.data))
            if req.get_method() == "POST":
                return FakeResponse([])
            state = "off" if len(calls) == 1 else "on"
            return FakeResponse({"state": state})

        with patch("home_assistant_client.request.urlopen", side_effect=fake_open):
            result = self.client.set_light(True)
        self.assertEqual(result["status"], "executed")
        self.assertIn("/api/services/light/turn_on", calls[1][1])
        self.assertEqual(json.loads(calls[1][2]), {"entity_id": "light.domivko_white_led"})

    def test_no_repeated_action_if_already_on(self):
        with patch("home_assistant_client.request.urlopen", return_value=FakeResponse({"state": "on"})) as mocked:
            result = self.client.set_light(True)
        self.assertEqual(result["status"], "already_in_state")
        self.assertEqual(mocked.call_count, 1)

    def test_unavailable_is_not_success(self):
        with patch("home_assistant_client.request.urlopen", return_value=FakeResponse({"state": "unavailable"})):
            with self.assertRaises(HomeAssistantError):
                self.client.set_light(True)

    def test_network_error_is_not_success(self):
        with patch("home_assistant_client.request.urlopen", side_effect=URLError("offline")):
            with self.assertRaises(HomeAssistantError):
                self.client.set_light(True)

    def test_fan_calls_switch_service_and_confirms_state(self):
        requests = []
        def fake_open(req, timeout):
            requests.append(req)
            return FakeResponse([] if req.get_method() == "POST" else
                                {"state": "off" if len(requests) == 1 else "on"})
        with patch("home_assistant_client.request.urlopen", side_effect=fake_open):
            result = self.client.set_fan(True)
        self.assertEqual(result["status"], "executed")
        self.assertIn("/api/services/switch/turn_on", requests[1].full_url)

    def test_tft_calls_text_service(self):
        requests = []
        def fake_open(req, timeout):
            requests.append(req)
            return FakeResponse([] if req.get_method() == "POST" else
                                {"state": "Old" if len(requests) == 1 else "House"})
        with patch("home_assistant_client.request.urlopen", side_effect=fake_open):
            result = self.client.set_tft_text("House")
        self.assertEqual(result["status"], "executed")
        self.assertEqual(json.loads(requests[1].data)["value"], "House")

    def test_tft_rejects_overlong_text(self):
        with self.assertRaises(HomeAssistantError):
            self.client.set_tft_text("x" * 25)

    def test_tv_uses_switch_and_state_confirmation(self):
        self.client.settings = HomeAssistantSettings(
            "http://127.0.0.1:8080", "test-token", "light.domivko_white_led",
            "fan.domivko_esp32_fan", "text.domivko_esp32_tft", "switch.domivko_esp32_tv")
        calls = []
        def fake_open(req, timeout):
            calls.append(req)
            return FakeResponse([] if req.get_method() == "POST" else
                                {"state": "off" if len(calls) == 1 else "on"})
        with patch("home_assistant_client.request.urlopen", side_effect=fake_open):
            result = self.client.set_tv(True)
        self.assertEqual(result["state"], "on")
        self.assertIn("/api/services/switch/turn_on", calls[1].full_url)


if __name__ == "__main__":
    unittest.main()
