"""Generate / optimize layouts via LLM + agents."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from app.api.deps import get_generate_service
from app.schemas.generate import GenerateRequest, GenerateResponse
from app.services.generate_service import GenerateService

router = APIRouter()


@router.post("/generate", response_model=GenerateResponse)
async def generate(
    request: GenerateRequest,
    service: GenerateService = Depends(get_generate_service),
) -> GenerateResponse:
    return await service.generate(request)
