from typing import Any

import httpx
from httpx import Response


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
    ) -> Response:
        response = await self.http_client.post(
            "/chat/completions",
            json=payload,
            headers=self._build_headers(auth_header),
        )
        return response

    async def close(self) -> None:
        await self.http_client.aclose()

    async def open_stream(self, payload: dict, auth_header: str | None) -> httpx.Response:
        req = self.http_client.build_request(
            "POST",
            f"{self.base_url}/chat/completions",
            json=payload,
            headers=self._build_headers(auth_header),
        )
        return await self.http_client.send(req, stream=True)

    async def list_models(self, auth_header: str | None) -> httpx.Response:
        return await self.http_client.get(
            f"{self.base_url}/models",
            headers=self._build_headers(auth_header),
        )