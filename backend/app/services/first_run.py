"""First-run camera provisioning.

A fresh CoastWatch database has countries but no monitoring station or camera.
That is deliberate for production, but it leaves a new Docker install with an
empty dashboard and a manual setup step.

This module implements an optional, idempotent bootstrap:

1. If the database already has any camera, do nothing.
2. Ensure a default monitoring station exists.
3. Register one camera from ``AUTO_PROVISION_CAMERA_SOURCE`` when set, or from
   camera discovery (local USB / host camera agent) otherwise.
4. Return the camera so the lifespan hook can start live capture.

It never fabricates a camera or a model artifact. If no camera source is
available, it leaves the database untouched apart from the default station and
logs a clear warning.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from geoalchemy2.elements import WKTElement
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.logging import get_logger
from app.models.camera import Camera
from app.models.country import Country
from app.models.station import MonitoringStation
from app.services.camera.discovery import DiscoveredCamera, discover_cameras
from app.services.camera.video import resolve_video_path
from app.services.camera.youtube import validate_youtube_url
from app.services.vision.segmentation import model_status

logger = get_logger(__name__)

_CAMERA_CODE_MAX = 64
_SLUG_RE = re.compile(r"[^A-Za-z0-9]+")


@dataclass(slots=True)
class ProvisionedCamera:
    """Result of the first-run bootstrap."""

    camera_id: int
    camera_type: str
    created: bool


def _slug(value: str) -> str:
    slug = _SLUG_RE.sub("-", value.strip().upper()).strip("-")
    return (slug or "CAMERA")[:_CAMERA_CODE_MAX]


def _unique_camera_code(session: Session, base: str) -> str:
    """Return a camera code that is not already used."""
    base = _slug(base)[:_CAMERA_CODE_MAX]
    candidate = base
    suffix = 2
    while session.scalar(select(Camera.id).where(Camera.code == candidate)) is not None:
        tail = f"-{suffix}"
        candidate = base[: _CAMERA_CODE_MAX - len(tail)] + tail
        suffix += 1
    return candidate


def parse_camera_source(raw: str) -> dict[str, Any]:
    """Parse ``AUTO_PROVISION_CAMERA_SOURCE`` into camera fields.

    Accepted forms:
      * ``youtube:https://www.youtube.com/watch?v=...``
      * ``youtube_live:https://youtu.be/...``
      * ``rtsp:rtsp://host:554/stream`` or ``rtsp://host:554/stream``
      * ``usb:0`` or ``0``
      * ``video:sample.mp4``
    """

    value = (raw or "").strip()
    if not value:
        raise ValueError("camera source is blank")

    lowered = value.lower()
    if lowered.startswith("youtube_live:"):
        return {
            "camera_type": "youtube_live",
            "youtube_url": validate_youtube_url(value.split(":", 1)[1].strip()),
        }
    if lowered.startswith("youtube:"):
        return {
            "camera_type": "youtube_live",
            "youtube_url": validate_youtube_url(value.split(":", 1)[1].strip()),
        }
    if lowered.startswith("rtsp://"):
        return {"camera_type": "rtsp", "rtsp_url": value}
    if lowered.startswith("rtsp:"):
        url = value.split(":", 1)[1].strip()
        if not url.lower().startswith("rtsp://"):
            raise ValueError("rtsp sources must start with rtsp://")
        return {"camera_type": "rtsp", "rtsp_url": url}
    if lowered.startswith("usb:"):
        try:
            index = int(value.split(":", 1)[1].strip())
        except ValueError as exc:
            raise ValueError("usb sources must be usb:<index>") from exc
        if index < 0:
            raise ValueError("usb index must be >= 0")
        return {"camera_type": "usb", "device_index": index}
    if lowered.startswith("video:"):
        relative = value.split(":", 1)[1].strip()
        path = resolve_video_path(get_settings().data_dir, relative)
        if not path.is_file():
            raise ValueError(f"video file not found under DATA_DIR/videos: {relative}")
        return {"camera_type": "video", "video_path": relative}

    if lowered.startswith(("https://", "http://")):
        return {
            "camera_type": "youtube_live",
            "youtube_url": validate_youtube_url(value),
        }
    if value.isdigit():
        return {"camera_type": "usb", "device_index": int(value)}

    raise ValueError(
        "unrecognised camera source; use youtube:<url>, rtsp://..., usb:<index>, " "or video:<file>"
    )


def _spec_from_device(device: DiscoveredCamera) -> dict[str, Any] | None:
    """Translate a discovered device into camera fields."""
    if not device.available:
        return None
    if device.camera_type == "usb" and device.device_index is not None:
        return {
            "camera_type": "usb",
            "device_index": device.device_index,
            "name": device.name,
            "resolution_width": device.width,
            "resolution_height": device.height,
            "fps": device.fps,
        }
    if device.camera_type == "rtsp" and device.stream_url:
        return {
            "camera_type": "rtsp",
            "rtsp_url": device.stream_url,
            "name": device.name,
            "resolution_width": device.width,
            "resolution_height": device.height,
            "fps": device.fps,
        }
    return None


def _ensure_station(session: Session) -> MonitoringStation | None:
    """Return the first station, creating a default one when the table is empty."""
    station = session.scalars(select(MonitoringStation).order_by(MonitoringStation.id)).first()
    if station is not None:
        return station

    settings = get_settings()
    country = session.scalars(select(Country).where(Country.iso_code == "PH")).first()
    if country is None:
        country = session.scalars(select(Country).order_by(Country.id)).first()
    if country is None:
        logger.warning(
            "first-run provisioning skipped: no countries are seeded; run Alembic migrations"
        )
        return None

    station = MonitoringStation(
        country_id=country.id,
        code=settings.default_station_code,
        name=settings.default_station_name,
        region=settings.default_station_region,
        description="Auto-provisioned station for first-run camera setup.",
        latitude=settings.default_station_latitude,
        longitude=settings.default_station_longitude,
        location=WKTElement(
            f"POINT({settings.default_station_longitude} {settings.default_station_latitude})",
            srid=4326,
        ),
        timezone=settings.default_station_timezone,
        vertical_datum=None,
    )
    session.add(station)
    session.flush()
    logger.info(
        "first-run provisioning: created default station %s (id=%s)",
        station.code,
        station.id,
    )
    return station


def _build_camera(session: Session, station: MonitoringStation, spec: dict[str, Any]) -> Camera:
    settings = get_settings()
    name = str(spec.get("name") or settings.default_camera_name).strip()
    camera = Camera(
        monitoring_station_id=station.id,
        code=_unique_camera_code(session, name),
        name=name,
        camera_type=str(spec["camera_type"]),
        rtsp_url=spec.get("rtsp_url"),
        device_index=spec.get("device_index"),
        video_path=spec.get("video_path"),
        youtube_url=spec.get("youtube_url"),
        resolution_width=spec.get("resolution_width"),
        resolution_height=spec.get("resolution_height"),
        fps=spec.get("fps"),
        enabled=True,
    )
    session.add(camera)
    session.flush()
    return camera


def ensure_first_run_camera(session_factory: Any | None = None) -> ProvisionedCamera | None:
    """Create the first station/camera when enabled and the database is empty.

    Returns ``None`` when provisioning is disabled, the database already has a
    camera, no usable source is available, or the database is not reachable.
    """
    settings = get_settings()
    if not settings.auto_provision_camera:
        return None

    if session_factory is None:
        from app.database.session import get_session_factory

        session_factory = get_session_factory()

    try:
        with session_factory() as session:
            existing = session.scalars(select(Camera).order_by(Camera.id)).first()
            if existing is not None:
                return ProvisionedCamera(
                    camera_id=existing.id,
                    camera_type=existing.camera_type,
                    created=False,
                )

            station = _ensure_station(session)
            if station is None:
                session.rollback()
                return None

            spec: dict[str, Any] | None = None
            source = (settings.auto_provision_camera_source or "").strip()
            if source:
                try:
                    spec = parse_camera_source(source)
                except Exception as exc:
                    logger.error(
                        "first-run provisioning: AUTO_PROVISION_CAMERA_SOURCE is invalid: %s",
                        exc,
                    )
            else:
                try:
                    result = discover_cameras(probe=True)
                except Exception as exc:  # pragma: no cover - platform dependent
                    logger.warning("first-run provisioning: camera discovery failed: %s", exc)
                    result = None
                if result is not None:
                    usable = [device for device in result.devices if device.available]
                    preferred = [device for device in usable if not device.is_virtual] or usable
                    for device in preferred:
                        spec = _spec_from_device(device)
                        if spec is not None:
                            break
                if spec is None:
                    logger.warning(
                        "first-run provisioning: no usable camera was detected. "
                        "Start the host camera agent (scripts/start-with-cameras.ps1) "
                        "or set AUTO_PROVISION_CAMERA_SOURCE."
                    )

            if spec is None:
                # Keep the station so an operator can register a camera manually.
                session.commit()
                return None

            camera = _build_camera(session, station, spec)
            session.commit()
            session.refresh(camera)

            status = model_status()
            if not (status.get("available") and status.get("config_valid", True)):
                logger.warning(
                    "first-run provisioning: camera %s created, but the segmentation "
                    "model is not available under MODEL_PATH/shoreline-segmentation. "
                    "Live capture will not start until model.onnx and config.json are provisioned.",
                    camera.code,
                )

            logger.info(
                "first-run provisioning: registered camera %s (id=%s, type=%s)",
                camera.code,
                camera.id,
                camera.camera_type,
            )
            return ProvisionedCamera(
                camera_id=camera.id,
                camera_type=camera.camera_type,
                created=True,
            )
    except Exception as exc:  # pragma: no cover - startup DB may be absent
        logger.warning("first-run provisioning skipped: %s", exc)
        return None
