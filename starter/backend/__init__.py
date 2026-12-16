"""Production-style SQLite + HTTP REST reservation backend for Bistro Verbena."""

from __future__ import annotations

from backend.api_server import ReservationAPIServer, create_server
from backend.client_tools import (
    BackendAPIError,
    ReservationAPIClient,
    check_availability,
    create_reservation,
    lookup_reservation,
    modify_reservation,
)
from backend.db import DEFAULT_DEMO_SEED, ReservationDatabase

__all__ = [
    "BackendAPIError",
    "DEFAULT_DEMO_SEED",
    "ReservationAPIClient",
    "ReservationAPIServer",
    "ReservationDatabase",
    "check_availability",
    "create_reservation",
    "create_server",
    "lookup_reservation",
    "modify_reservation",
]
