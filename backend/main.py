"""FastAPI application entrypoint for PhaseSight backend."""

from __future__ import annotations

from contextlib import asynccontextmanager
import os
import threading
from typing import AsyncGenerator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.deps import get_manager, get_storage
from backend.seed import (
    seed_default_healthy_baselines,
    seed_system_preset_calibrations,
    should_auto_seed_on_startup,
)
from backend.routes.assets import router as assets_router
from backend.routes.baselines import router as baselines_router
from backend.routes.calibrations import router as calibrations_router
from backend.routes.diagnostics import magnifier_router, router as diagnostics_router
from backend.routes.health import router as health_router
from backend.routes.mesh import router as mesh_router
from backend.routes.runs import router as runs_router
from backend.routes.sessions import router as sessions_router
from backend.routes.v3 import router as v3_router
from backend.routes.videos import router as videos_router
from backend.ws import mesh_ws_router, router as ws_router
from phasesight.ml import load_fault_ranker


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Manage application lifespan resources."""
    # Startup: initialize storage, session manager, and warm local ML artifact cache
    storage = get_storage()
    manager = get_manager()
    seed_system_preset_calibrations(storage)
    load_fault_ranker()
    if should_auto_seed_on_startup():
        # Seed curated healthy reference baseline asynchronously so /api/v1/health responds instantly
        threading.Thread(
            target=seed_default_healthy_baselines,
            args=(storage,),
            name="phasesight-baseline-seed",
            daemon=True,
        ).start()
    yield
    # Shutdown: clean up background threads and database handles
    manager.shutdown()
    storage.close()


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    app = FastAPI(
        title="PhaseSight Vibration Monitoring Engine API",
        version="1.0.0",
        description="REST and WebSocket API for subpixel phase-correlation vibration monitoring.",
        lifespan=lifespan,
    )

    # CORS configuration (supports PHASESIGHT_ALLOWED_ORIGINS=* or comma-separated origins + *.vercel.app)
    default_origin_regex = (
        r"^https?://(localhost|127\.0\.0\.1)(:[0-9]+)?$"
        r"|^https://[a-zA-Z0-9-]+\.vercel\.app$"
    )
    cors_env = os.environ.get("PHASESIGHT_ALLOWED_ORIGINS") or os.environ.get(
        "PHASESIGHT_CORS_ORIGINS"
    )
    allow_credentials = True
    if cors_env and cors_env.strip() == "*":
        origins: list[str] = ["*"]
        origin_regex: str | None = None
        allow_credentials = False
    elif cors_env:
        import re as _re

        origins = []
        regex_parts: list[str] = [default_origin_regex]
        for entry in (o.strip() for o in cors_env.split(",") if o.strip()):
            if "*" in entry:
                escaped = _re.escape(entry).replace(r"\*", r"[^/]+")
                regex_parts.append(f"^{escaped}$")
            else:
                origins.append(entry)
        origin_regex = "|".join(regex_parts)
    else:
        origins = [
            "http://localhost:3000",
            "http://127.0.0.1:3000",
        ]
        origin_regex = default_origin_regex

    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_origin_regex=origin_regex,
        allow_credentials=allow_credentials,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=[
            "Content-Range",
            "Accept-Ranges",
            "Content-Length",
            "Content-Disposition",
        ],
    )

    # REST routers under /api/v1 (V1) and /api (V2)
    app.include_router(health_router, prefix="/api/v1")
    app.include_router(assets_router, prefix="/api/v1")
    app.include_router(videos_router, prefix="/api/v1")
    app.include_router(runs_router, prefix="/api/v1")
    app.include_router(baselines_router, prefix="/api/v1")
    app.include_router(diagnostics_router, prefix="/api/v1")
    app.include_router(magnifier_router, prefix="/api/v1")
    app.include_router(sessions_router, prefix="/api/v1")

    app.include_router(calibrations_router, prefix="/api")
    app.include_router(mesh_router, prefix="/api")
    app.include_router(v3_router, prefix="/api")

    # WebSocket routers
    app.include_router(ws_router)
    app.include_router(mesh_ws_router)

    @app.get("/")
    def root():
        return {
            "name": "PhaseSight API",
            "version": "1.0.0",
            "docs": "/docs",
            "health": "/api/v1/health",
        }

    return app


app = create_app()
