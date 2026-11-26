"""InFORM Explorer API entrypoint."""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .config import get_settings
from .routers import analysis, catalog, embeddings_viz, timeseries

settings = get_settings()

app = FastAPI(
    title="InFORM Explorer API",
    description=(
        "Read-only scientific explorer for the InFORM InSAR pretraining archive: "
        "coverage, catalog metadata, and point-level displacement histories."
    ),
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(catalog.router, prefix="/api")
app.include_router(embeddings_viz.router, prefix="/api")
app.include_router(analysis.router, prefix="/api")
app.include_router(timeseries.router, prefix="/api")


@app.get("/")
def root():
    return {
        "name": "InFORM Explorer API",
        "version": "0.1.0",
        "docs": "/docs",
        "health": "/api/health",
    }
