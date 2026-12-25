# src/pet_prxy/upstream.py
from collections.abc import AsyncGenerator
from typing import Any

import httpx


class UpstreamClient:
    def __init__(
        self,
        base_url: str,
        api_key: str | None = None,
        timeout: float = 120.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._api_key = api_key
        self.http_client = httpx.AsyncClient(
            base_url=self.base_url,
            timeout=httpx.Timeout(timeout, connect=10.0),
        )

    def _build_headers(self, auth_header: str | None = None) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        elif auth_header:
            headers["Authorization"] = auth_header
        return headers

    async def send_request(
        self,
        payload: dict[str, Any],
        auth_header: str | None = None,
    ) -> dict[str, Any]:
        response = await self.http_client.post(
            "/chat/completions",
            json=payload,
            headers=self._build_headers(auth_header),
        )
        response.raise_for_status()
        return response.json()

    async def stream_request(
        self,
        payload: dict[str, Any],
        auth_header: str | None = None,
    ) -> AsyncGenerator[str, None]:
        async with self.http_client.stream(
            "POST",
            "/chat/completions",
            json=payload,
            headers=self._build_headers(auth_header),
        ) as response:
            if response.is_error:
                await response.aread()
                response.raise_for_status()

            async for line in response.aiter_lines():
                if line:
                    yield line

    async def close(self) -> None:
        await self.http_client.aclose()