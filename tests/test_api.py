"""Unit tests for GET /health. Ollama and Qdrant are faked: no real service is called."""

from collections.abc import AsyncIterator, Callable

import httpx
import pytest

from app.api import app, get_http_client

pytestmark = pytest.mark.anyio

Handler = Callable[[httpx.Request], httpx.Response]


def fake_services(
    *, qdrant_error: Exception | None = None, ollama_status: int = 200
) -> Handler:
    """Build a fake for both services. Qdrant can fail with an exception;
    Ollama can answer with any status code."""

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "qdrant":
            if qdrant_error is not None:
                raise qdrant_error
            return httpx.Response(200, text="all shards are ready")
        return httpx.Response(ollama_status, json={"version": "test"})

    return handler


async def get_health(handler: Handler) -> httpx.Response:
    """Call GET /health with the fake services plugged in."""

    async def fake_http_client() -> AsyncIterator[httpx.AsyncClient]:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            yield client

    app.dependency_overrides[get_http_client] = fake_http_client
    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://test"
        ) as client:
            return await client.get("/health")
    finally:
        app.dependency_overrides.clear()


async def test_health_ok_when_both_services_answer() -> None:
    response = await get_health(fake_services())

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "services": {
            "ollama": {"ok": True, "detail": '{"version":"test"}'},
            "qdrant": {"ok": True, "detail": "all shards are ready"},
        },
    }


@pytest.mark.parametrize(
    ("handler", "failed", "detail"),
    [
        (
            fake_services(qdrant_error=httpx.ConnectError("refused")),
            "qdrant",
            "ConnectError",
        ),
        (
            fake_services(qdrant_error=httpx.ConnectTimeout("slow")),
            "qdrant",
            "ConnectTimeout",
        ),
        (fake_services(ollama_status=500), "ollama", "HTTPStatusError"),
    ],
    ids=["qdrant-refused", "qdrant-timeout", "ollama-500"],
)
async def test_health_503_when_a_service_fails(
    handler: Handler, failed: str, detail: str
) -> None:
    response = await get_health(handler)
    body = response.json()

    assert response.status_code == 503
    assert body["status"] == "degraded"
    assert body["services"][failed] == {"ok": False, "detail": detail}
    other = "ollama" if failed == "qdrant" else "qdrant"
    assert body["services"][other]["ok"] is True
