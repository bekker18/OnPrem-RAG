"""HTTP API of the RAG app. For now it only has GET /health."""

import asyncio
import logging
from collections.abc import AsyncIterator
from typing import Annotated, Literal

import httpx
from fastapi import Depends, FastAPI, Response, status
from pydantic import BaseModel

from app.config import Settings, get_settings

logger = logging.getLogger(__name__)

app = FastAPI(title="OnPrem-RAG")


class ServiceStatus(BaseModel):
    ok: bool
    detail: str


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    services: dict[str, ServiceStatus]


async def get_http_client(
    settings: Annotated[Settings, Depends(get_settings)],
) -> AsyncIterator[httpx.AsyncClient]:
    """Give each request its own HTTP client and close it afterwards."""
    async with httpx.AsyncClient(timeout=settings.health_timeout_s) as client:
        yield client


async def check_service(
    client: httpx.AsyncClient, name: str, url: str
) -> ServiceStatus:
    """Get one URL and report whether it answered with a 2xx status."""
    try:
        response = await client.get(url)
        response.raise_for_status()
    except httpx.HTTPError as exc:
        logger.warning("Health check for %s failed (%s): %r", name, url, exc)
        return ServiceStatus(ok=False, detail=type(exc).__name__)
    return ServiceStatus(ok=True, detail=response.text.strip()[:100])


@app.get("/health", responses={503: {"model": HealthResponse}})
async def health(
    response: Response,
    settings: Annotated[Settings, Depends(get_settings)],
    client: Annotated[httpx.AsyncClient, Depends(get_http_client)],
) -> HealthResponse:
    """Report whether Ollama and Qdrant are reachable and ready."""
    ollama, qdrant = await asyncio.gather(
        check_service(client, "ollama", f"{settings.ollama_base_url}/api/version"),
        check_service(client, "qdrant", f"{settings.qdrant_url}/readyz"),
    )

    services = {"ollama": ollama, "qdrant": qdrant}
    all_ok = all(s.ok for s in services.values())
    if not all_ok:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return HealthResponse(status="ok" if all_ok else "degraded", services=services)
