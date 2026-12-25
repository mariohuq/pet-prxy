from __future__ import annotations

import os
from dataclasses import dataclass

_VALID_LOG_LEVELS = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}


def _parse_bool(value: str | None, default: bool) -> bool:
    if value is None:
        return default
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"Invalid boolean value: {value!r}")


def _parse_int(value: str | None, default: int, name: str) -> int:
    if value is None:
        return default
    try:
        return int(value.strip())
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be an integer, got {value!r}") from exc


@dataclass(frozen=True)
class Config:
    upstream_base_url: str
    model_path: str
    upstream_api_key: str | None = None
    sqlite_db_path: str = "/app/data/proxy.db"
    session_header: str = "X-Session-Id"
    enable_audit_log: bool = True
    host: str = "127.0.0.1"
    port: int = 8000
    log_level: str = "INFO"

    def __post_init__(self):
        if not self.upstream_base_url:
            raise ValueError("UPSTREAM_BASE_URL must not be empty")
        if not self.model_path:
            raise ValueError("MODEL_PATH must not be empty")
        if not (1 <= self.port <= 65535):
            raise ValueError(f"PORT must be between 1 and 65535, got {self.port}")
        if self.log_level not in _VALID_LOG_LEVELS:
            raise ValueError(
                f"LOG_LEVEL must be one of {sorted(_VALID_LOG_LEVELS)}, got {self.log_level!r}"
            )

    @classmethod
    def from_env(cls) -> Config:
        raw_api_key = os.getenv("UPSTREAM_API_KEY")
        api_key = raw_api_key.strip() if raw_api_key and raw_api_key.strip() else None

        return cls(
            upstream_base_url=os.environ["UPSTREAM_BASE_URL"].strip().rstrip("/"),
            upstream_api_key=api_key,
            model_path=os.environ["MODEL_PATH"].strip(),
            sqlite_db_path=os.getenv("SQLITE_DB_PATH", cls.sqlite_db_path).strip(),
            session_header=os.getenv("SESSION_HEADER", cls.session_header).strip(),
            enable_audit_log=_parse_bool(
                os.getenv("ENABLE_AUDIT_LOG"), default=cls.enable_audit_log
            ),
            host=os.getenv("HOST", cls.host).strip(),
            port=_parse_int(os.getenv("PORT"), default=cls.port, name="PORT"),
            log_level=os.getenv("LOG_LEVEL", cls.log_level).strip().upper(),
        )
