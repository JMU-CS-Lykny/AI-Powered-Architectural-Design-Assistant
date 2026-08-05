"""API route modules."""

from fastapi import APIRouter

from app.api.routes import analyze, export, generate, health, scene_graph, upload

api_router = APIRouter()
api_router.include_router(health.router, tags=["health"])
api_router.include_router(upload.router, prefix="/upload", tags=["upload"])
api_router.include_router(analyze.router, tags=["analyze"])
api_router.include_router(generate.router, tags=["generate"])
api_router.include_router(export.router, prefix="/export", tags=["export"])
api_router.include_router(scene_graph.router, tags=["scene-graph"])
