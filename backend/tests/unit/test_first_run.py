"""Unit tests for first-run camera source parsing (no database required)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from app.models.camera import Camera
from app.models.country import Country
from app.models.station import MonitoringStation
from app.services import first_run
from app.services.camera.discovery import DiscoveredCamera, DiscoveryResult
from app.services.first_run import _slug, _spec_from_device, parse_camera_source


class _Result:
    def __init__(self, value: object) -> None:
        self._value = value

    def first(self) -> object:
        return self._value


class _FakeSession:
    def __init__(self, existing_camera: Camera | None = None) -> None:
        self.added: list[object] = []
        self.existing_camera = existing_camera
        self._next_id = 1
        self.committed = False
        self.rolled_back = False

    def __enter__(self) -> _FakeSession:
        return self

    def __exit__(self, *args: object) -> bool:
        return False

    def scalars(self, statement: object) -> _Result:
        entity = statement.column_descriptions[0].get("entity")  # type: ignore[attr-defined]
        if entity is Camera:
            return _Result(self.existing_camera)
        if entity is MonitoringStation:
            return _Result(None)
        if entity is Country:
            return _Result(
                Country(
                    id=1,
                    iso_code="PH",
                    name="Philippines",
                    default_timezone="Asia/Manila",
                )
            )
        return _Result(None)

    def scalar(self, statement: object) -> None:
        return None

    def add(self, obj: object) -> None:
        self.added.append(obj)
        if getattr(obj, "id", None) is None:
            obj.id = self._next_id  # type: ignore[attr-defined]
            self._next_id += 1

    def flush(self) -> None:
        return None

    def commit(self) -> None:
        self.committed = True

    def rollback(self) -> None:
        self.rolled_back = True

    def refresh(self, obj: object) -> None:
        return None


def _settings(**overrides: object) -> SimpleNamespace:
    values = {
        "auto_provision_camera": True,
        "auto_provision_camera_source": None,
        "default_station_code": "DEFAULT-STATION",
        "default_station_name": "Default Monitoring Station",
        "default_station_region": "First-run setup",
        "default_station_latitude": 13.7565,
        "default_station_longitude": 121.0583,
        "default_station_timezone": "Asia/Manila",
        "default_camera_name": "Default Camera",
        "data_dir": "data",
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_parse_youtube_source() -> None:
    spec = parse_camera_source("youtube:https://www.youtube.com/watch?v=abc123")
    assert spec == {
        "camera_type": "youtube_live",
        "youtube_url": "https://www.youtube.com/watch?v=abc123",
    }


def test_parse_rtsp_source() -> None:
    spec = parse_camera_source("rtsp:rtsp://camera.local:554/stream")
    assert spec == {
        "camera_type": "rtsp",
        "rtsp_url": "rtsp://camera.local:554/stream",
    }
    assert parse_camera_source("rtsp://camera.local:554/stream")["camera_type"] == "rtsp"


def test_parse_usb_source() -> None:
    assert parse_camera_source("usb:2") == {"camera_type": "usb", "device_index": 2}
    assert parse_camera_source("2") == {"camera_type": "usb", "device_index": 2}


def test_parse_invalid_source() -> None:
    with pytest.raises(ValueError):
        parse_camera_source("not-a-camera")


def test_slug() -> None:
    assert _slug("Lihappe8 Webcam L69SN 1080P") == "LIHAPPE8-WEBCAM-L69SN-1080P"
    assert _slug("  ") == "CAMERA"


def test_spec_from_local_usb_device() -> None:
    device = DiscoveredCamera(
        index=0,
        name="Integrated Camera",
        source="local",
        camera_type="usb",
        backend="v4l2",
        width=1280,
        height=720,
        fps=30.0,
        device_index=0,
    )
    assert _spec_from_device(device) == {
        "camera_type": "usb",
        "device_index": 0,
        "name": "Integrated Camera",
        "resolution_width": 1280,
        "resolution_height": 720,
        "fps": 30.0,
    }


def test_spec_from_host_agent_device() -> None:
    device = DiscoveredCamera(
        index=0,
        name="Webcam",
        source="host_agent",
        camera_type="rtsp",
        backend="dshow->mjpeg",
        stream_url="http://host.docker.internal:8765/stream/0.mjpg",
    )
    assert _spec_from_device(device) == {
        "camera_type": "rtsp",
        "rtsp_url": "http://host.docker.internal:8765/stream/0.mjpg",
        "name": "Webcam",
        "resolution_width": None,
        "resolution_height": None,
        "fps": None,
    }


def test_spec_skips_unavailable_device() -> None:
    device = DiscoveredCamera(
        index=0,
        name="Busy Camera",
        source="local",
        camera_type="usb",
        backend="v4l2",
        available=False,
        device_index=0,
    )
    assert _spec_from_device(device) is None


def test_first_run_creates_station_and_camera(monkeypatch) -> None:
    session = _FakeSession()
    device = DiscoveredCamera(
        index=0,
        name="Integrated Camera",
        source="local",
        camera_type="usb",
        backend="v4l2",
        width=1280,
        height=720,
        fps=30.0,
        device_index=0,
    )

    monkeypatch.setattr(first_run, "get_settings", lambda: _settings())
    monkeypatch.setattr(
        first_run,
        "discover_cameras",
        lambda probe: DiscoveryResult(devices=[device]),
    )
    monkeypatch.setattr(
        first_run,
        "model_status",
        lambda: {"available": True, "config_valid": True},
    )

    result = first_run.ensure_first_run_camera(lambda: session)

    assert result is not None
    assert result.created is True
    assert result.camera_type == "usb"
    assert session.committed is True
    station = next(obj for obj in session.added if isinstance(obj, MonitoringStation))
    camera = next(obj for obj in session.added if isinstance(obj, Camera))
    assert camera.monitoring_station_id == station.id
    assert camera.code == "INTEGRATED-CAMERA"
    assert camera.device_index == 0
    assert camera.resolution_width == 1280


def test_first_run_does_nothing_when_camera_exists(monkeypatch) -> None:
    existing = Camera(
        id=7,
        monitoring_station_id=1,
        code="EXISTING",
        name="Existing",
        camera_type="rtsp",
        rtsp_url="rtsp://example/stream",
        enabled=True,
    )
    session = _FakeSession(existing_camera=existing)
    monkeypatch.setattr(first_run, "get_settings", lambda: _settings())

    result = first_run.ensure_first_run_camera(lambda: session)

    assert result is not None
    assert result.camera_id == 7
    assert result.created is False
    assert session.added == []
