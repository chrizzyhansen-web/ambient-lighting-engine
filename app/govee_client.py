"""LAN-only Govee lighting control.

Lighting commands always use local UDP. The Cloud API is queried only once
for read-only segment capability data; it is never used to control the light.
"""
import requests
from govee_lan import GoveeLanController

BASE_URL = "https://openapi.api.govee.com/router/api/v1"
MAX_BRIGHTNESS_PCT = 5


class GoveeClient:
    def __init__(self, api_key: str, device_id: str, sku: str, max_brightness_pct: int = 5):
        self.api_key = api_key
        self.device_id = device_id
        self.sku = sku
        self.max_brightness_pct = max(1, min(100, int(max_brightness_pct)))
        self._headers = {"Govee-API-Key": api_key, "Content-Type": "application/json"}
        try:
            # Interface scans can take a few seconds on Wi-Fi; allow the
            # device to answer before declaring local control unavailable.
            self.lan = GoveeLanController(device_id, discover_timeout=5.0)
        except Exception:
            self.lan = None
        self._active_transport = "LAN" if self.lan_available else "LAN unavailable"
        self._lan_razer_enabled = False
        self.last_lan_error: str | None = None
        self.supports_segments = False
        self.segment_count = 0
        self._refresh_capabilities()
        self._last_brightness_pct: int | None = None
        self._last_rgb: int | None = None
        self._last_segments: dict[int, int] | None = None
        self._last_lan_frame: list[int] | None = None

    @property
    def lan_available(self) -> bool:
        return self.lan is not None and self.lan.available

    @property
    def transport(self) -> str:
        return self._active_transport

    def close(self):
        if self.lan is not None:
            self.lan.close()

    @property
    def supports_independent_control(self) -> bool:
        return self.supports_segments and self.segment_count > 0

    def _use_lan(self, action):
        if not self.lan_available:
            self._active_transport = "LAN unavailable"
            raise RuntimeError("Govee LAN is unavailable; cloud control fallback is disabled")
        try:
            result = action()
            self._active_transport = "LAN"
            self.last_lan_error = None
            return result
        except Exception as exc:
            self.last_lan_error = str(exc)
            self._active_transport = "LAN error"
            self._last_brightness_pct = None
            self._last_rgb = None
            self._last_segments = None
            self._last_lan_frame = None
            # Keep the discovered IP so subsequent frames retry over LAN.
            raise RuntimeError(f"Govee LAN command failed: {exc}") from exc

    def _set_lan_razer_mode(self, enabled: bool):
        if self._lan_razer_enabled != enabled:
            self.lan.set_razer_mode(enabled)
            self._lan_razer_enabled = enabled

    def _refresh_capabilities(self):
        """Read segment count only; this request never controls the light."""
        try:
            resp = requests.get(f"{BASE_URL}/user/devices", headers=self._headers, timeout=10)
            resp.raise_for_status()
            devices = resp.json().get("data", [])
            device = next((d for d in devices if d.get("device") == self.device_id), None)
            if not device:
                return
            for cap in device.get("capabilities", []):
                if cap.get("instance") != "segmentedColorRgb":
                    continue
                for field in cap.get("parameters", {}).get("fields", []):
                    if field.get("fieldName") == "segment":
                        try:
                            self.segment_count = int(field.get("elementRange", {}).get("max", -1)) + 1
                        except (TypeError, ValueError):
                            self.segment_count = 0
                        self.supports_segments = self.segment_count > 0
                        return
        except requests.RequestException:
            self.supports_segments = False

    def set_power(self, on: bool):
        def send():
            self.lan.set_razer_mode(False)
            self._lan_razer_enabled = False
            self._last_lan_frame = None
            self.lan.set_power(on)
        return self._use_lan(send)

    def set_brightness(self, brightness_pct: int):
        brightness_pct = max(0, min(self.max_brightness_pct, int(brightness_pct)))
        if self._last_brightness_pct == brightness_pct:
            return None
        self._use_lan(lambda: self.lan.set_brightness(brightness_pct))
        self._last_brightness_pct = brightness_pct
        return None

    def set_max_brightness_pct(self, brightness_pct: int):
        self.max_brightness_pct = max(1, min(100, int(brightness_pct)))
        was_streaming = self._lan_razer_enabled and self.lan_available
        if was_streaming:
            self._use_lan(lambda: self._set_lan_razer_mode(False))
        self.set_brightness(self.max_brightness_pct)
        if was_streaming:
            self._use_lan(lambda: self._set_lan_razer_mode(True))
            self._last_lan_frame = None

    def set_color(self, rgb_int: int):
        if self._last_rgb == rgb_int:
            return None
        def send():
            self._set_lan_razer_mode(False)
            self._last_lan_frame = None
            self.lan.set_color(rgb_int)
        self._use_lan(send)
        self._last_rgb = rgb_int
        self._last_segments = None
        return None

    def set_segment_colors(self, segments: list[dict]):
        if not segments:
            return None
        if not self.supports_independent_control:
            return self.set_color(segments[0]["rgb"])
        flattened = {}
        for segment in segments:
            for index in segment["index"]:
                flattened[index] = segment["rgb"]
        fill = segments[0]["rgb"]
        frame = [flattened.get(index, fill) for index in range(self.segment_count)]
        if frame == self._last_lan_frame:
            return None
        def send():
            self._set_lan_razer_mode(True)
            self.lan.set_lan_segments(frame)
        self._use_lan(send)
        self._last_lan_frame = frame
        self._last_segments = flattened
        self._last_rgb = None
        return None

    def set_animated_frame(self, zone_colors: list[int], fallback_rgb: int):
        if not self.supports_independent_control:
            return self.set_color(fallback_rgb)
        frame = [int(rgb) & 0xFFFFFF for rgb in zone_colors[:self.segment_count]]
        if len(frame) < self.segment_count:
            frame.extend([fallback_rgb] * (self.segment_count - len(frame)))
        if frame == self._last_lan_frame:
            return None
        def send():
            self._set_lan_razer_mode(True)
            self.lan.set_lan_segments(frame)
        self._use_lan(send)
        self._last_lan_frame = frame
        self._last_segments = {index: rgb for index, rgb in enumerate(frame)}
        self._last_rgb = None
        return None
