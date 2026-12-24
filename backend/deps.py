"""FastAPI dependency injection providers."""

from __future__ import annotations

import os
from pathlib import Path
import re
import threading

from fastapi import Request

from backend.manager import MonitoringManager
from phasesight.storage import StorageManager

SYSTEM_OWNER_ID = "__system__"
DEFAULT_OWNER_ID = "default"
_SAFE_CLIENT_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

# Concurrency cap for heavy CPU/RAM CV endpoints so simultaneous judges queue cleanly on 512 MB Render
HEAVY_CV_SEMAPHORE = threading.BoundedSemaphore(
    max(1, int(os.environ.get("PHASESIGHT_MAX_CONCURRENT_CV", "2")))
)

_GLOBAL_STORAGE: StorageManager | None = None
_GLOBAL_MANAGER: MonitoringManager | None = None


def normalize_client_id(raw: str | None) -> str:
    """Validate and normalize an untrusted browser workspace token; defaults cleanly when omitted."""
    cleaned = (raw or "").strip()
    if cleaned and cleaned != SYSTEM_OWNER_ID and _SAFE_CLIENT_ID_RE.match(cleaned):
        return cleaned
    return DEFAULT_OWNER_ID


def get_client_id(request: Request) -> str:
    """Extract per-browser workspace isolation ID from X-PhaseSight-Client header or client_id query param."""
    raw = request.headers.get("x-phasesight-client") or request.query_params.get("client_id")
    return normalize_client_id(raw)


def get_storage() -> StorageManager:
    """Provide singleton StorageManager instance, overridable in tests."""
    global _GLOBAL_STORAGE
    if _GLOBAL_STORAGE is None:
        db_env = os.environ.get("PHASESIGHT_DB_PATH")
        default_root = (
            str(Path(db_env).parent / "phasesight_storage") if db_env else "data/storage"
        )
        root = os.environ.get("PHASESIGHT_STORAGE_ROOT", default_root)
        _GLOBAL_STORAGE = StorageManager(storage_root=root, db_path=db_env)
    return _GLOBAL_STORAGE


def get_manager() -> MonitoringManager:
    """Provide singleton MonitoringManager instance, overridable in tests."""
    global _GLOBAL_MANAGER
    if _GLOBAL_MANAGER is None:
        storage = get_storage()
        uploads = storage.storage_root / "uploads"
        _GLOBAL_MANAGER = MonitoringManager(uploads_dir=uploads)
    return _GLOBAL_MANAGER


def reset_dependencies() -> None:
    """Reset singletons (used primarily during test teardowns)."""
    global _GLOBAL_STORAGE, _GLOBAL_MANAGER
    if _GLOBAL_MANAGER:
        _GLOBAL_MANAGER.shutdown()
        _GLOBAL_MANAGER = None
    if _GLOBAL_STORAGE:
        _GLOBAL_STORAGE.close()
        _GLOBAL_STORAGE = None
