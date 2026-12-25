import asyncio
import sqlite3
import threading
from pathlib import Path

import aiosqlite


class SQLiteRepository:
    def __init__(self, db_path: str) -> None:
        """
        :param db_path: Путь к файлу БД. Поддерживается `:memory:` и `file:...`
        :type db_path: str
        """
        self.db_path = db_path
        self._lock = asyncio.Lock()
        self._conn: aiosqlite.Connection | None = None

    def _require_conn(self) -> aiosqlite.Connection:
        if self._conn is None:
            raise RuntimeError("Database is not initialized. Call await init_db() first.")
        return self._conn

    async def init_db(self) -> None:
        async with self._lock:
            if self._conn is not None:
                raise RuntimeError("Database is already initialized.")

            if self.db_path != ":memory:" and not self.db_path.startswith("file:"):
                Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)

            self._conn = await aiosqlite.connect(
                self.db_path,
                uri=self.db_path.startswith("file:"),
            )
            self._conn.row_factory = aiosqlite.Row

            if self.db_path != ":memory:":
                await self._conn.execute("PRAGMA journal_mode=WAL;")

            await self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS entity_mappings (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    entity_type TEXT NOT NULL,
                    placeholder TEXT NOT NULL,
                    original_value TEXT NOT NULL,
                    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE (session_id, original_value)
                );
                """
            )
            await self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_entity_mappings_session
                ON entity_mappings (session_id);
                """
            )

            await self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS audit_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    model TEXT NOT NULL,
                    raw_request TEXT NOT NULL,
                    masked_request TEXT NOT NULL,
                    masked_response TEXT NOT NULL,
                    unmasked_response TEXT NOT NULL,
                    is_stream BOOLEAN NOT NULL DEFAULT 0,
                    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
                );
                """
            )
            await self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_audit_logs_session
                ON audit_logs (session_id);
                """
            )
            await self._conn.commit()

    async def get_or_create_placeholder(
        self,
        session_id: str,
        entity_type: str,
        original_value: str,
    ) -> str:
        conn = self._require_conn()
        async with self._lock:
            async with conn.execute(
                """
                SELECT placeholder
                FROM entity_mappings
                WHERE session_id = ? AND original_value = ?
                """,
                (session_id, original_value),
            ) as cursor:
                row = await cursor.fetchone()

            if row is not None:
                return str(row["placeholder"])

            async with conn.execute(
                """
                SELECT COUNT(*) AS cnt
                FROM entity_mappings
                WHERE session_id = ? AND entity_type = ?
                """,
                (session_id, entity_type),
            ) as cursor:
                count_row = await cursor.fetchone()

            next_index = int(count_row["cnt"]) + 1
            placeholder = f"[{entity_type.upper()}_{next_index}]"

            await conn.execute(
                """
                INSERT INTO entity_mappings (
                    session_id, entity_type, placeholder, original_value
                )
                VALUES (?, ?, ?, ?)
                """,
                (session_id, entity_type, placeholder, original_value),
            )
            await conn.commit()
            return placeholder

    async def get_session_mappings(self, session_id: str) -> dict[str, str]:
        """Возвращает словарь {placeholder: original_value} для размаскирования."""
        conn = self._require_conn()
        async with self._lock:
            async with conn.execute(
                """
                SELECT placeholder, original_value
                FROM entity_mappings
                WHERE session_id = ?
                """,
                (session_id,),
            ) as cursor:
                rows = await cursor.fetchall()

        return {str(row["placeholder"]): str(row["original_value"]) for row in rows}

    async def save_audit_log(
        self,
        session_id: str,
        model: str,
        raw_req: str,
        masked_req: str,
        masked_res: str,
        unmasked_res: str,
        is_stream: bool,
    ) -> None:
        conn = self._require_conn()
        async with self._lock:
            await conn.execute(
                """
                INSERT INTO audit_logs (
                    session_id,
                    model,
                    raw_request,
                    masked_request,
                    masked_response,
                    unmasked_response,
                    is_stream
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    model,
                    raw_req,
                    masked_req,
                    masked_res,
                    unmasked_res,
                    int(is_stream),
                ),
            )
            await conn.commit()

    async def close(self) -> None:
        async with self._lock:
            if self._conn is not None:
                await self._conn.close()
                self._conn = None

class SQLiteRepositorySyncronous:
    def __init__(self, db_path: str) -> None:
        """
        :param db_path: Путь к файлу БД. Поддерживается `:memory:` и `file:...`
        :type db_path: str
        """
        self.db_path = db_path
        self._lock = threading.Lock()

        if db_path != ":memory:" and not db_path.startswith("file:"):
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)

        self._conn = sqlite3.connect(
            db_path,
            check_same_thread=False,
            uri=db_path.startswith("file:"),
        )
        self._conn.row_factory = sqlite3.Row

    def init_db(self) -> None:
        with self._lock, self._conn:
            if self.db_path != ":memory:":
                self._conn.execute("PRAGMA journal_mode=WAL;")

            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS entity_mappings (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    entity_type TEXT NOT NULL,
                    placeholder TEXT NOT NULL,
                    original_value TEXT NOT NULL,
                    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE (session_id, original_value)
                );
                """
            )
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_entity_mappings_session
                ON entity_mappings (session_id);
                """
            )

            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS audit_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    model TEXT NOT NULL,
                    raw_request TEXT NOT NULL,
                    masked_request TEXT NOT NULL,
                    masked_response TEXT NOT NULL,
                    unmasked_response TEXT NOT NULL,
                    is_stream BOOLEAN NOT NULL DEFAULT 0,
                    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
                );
                """
            )
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_audit_logs_session
                ON audit_logs (session_id);
                """
            )

    def get_or_create_placeholder(
        self,
        session_id: str,
        entity_type: str,
        original_value: str,
    ) -> str:
        with self._lock, self._conn:
            row = self._conn.execute(
                """
                SELECT placeholder
                FROM entity_mappings
                WHERE session_id = ? AND original_value = ?
                """,
                (session_id, original_value),
            ).fetchone()

            if row is not None:
                return str(row["placeholder"])

            count_row = self._conn.execute(
                """
                SELECT COUNT(*) AS cnt
                FROM entity_mappings
                WHERE session_id = ? AND entity_type = ?
                """,
                (session_id, entity_type),
            ).fetchone()

            next_index = int(count_row["cnt"]) + 1
            placeholder = f"[{entity_type.upper()}_{next_index}]"

            self._conn.execute(
                """
                INSERT INTO entity_mappings (
                    session_id, entity_type, placeholder, original_value
                )
                VALUES (?, ?, ?, ?)
                """,
                (session_id, entity_type, placeholder, original_value),
            )
            return placeholder

    def get_session_mappings(self, session_id: str) -> dict[str, str]:
        """Возвращает словарь {placeholder: original_value} для размаскирования."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT placeholder, original_value
                FROM entity_mappings
                WHERE session_id = ?
                """,
                (session_id,),
            ).fetchall()

        return {str(row["placeholder"]): str(row["original_value"]) for row in rows}

    def save_audit_log(
        self,
        session_id: str,
        model: str,
        raw_req: str,
        masked_req: str,
        masked_res: str,
        unmasked_res: str,
        is_stream: bool,
    ) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO audit_logs (
                    session_id,
                    model,
                    raw_request,
                    masked_request,
                    masked_response,
                    unmasked_response,
                    is_stream
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    model,
                    raw_req,
                    masked_req,
                    masked_res,
                    unmasked_res,
                    int(is_stream),
                ),
            )

    def close(self) -> None:
        with self._lock:
            self._conn.close()