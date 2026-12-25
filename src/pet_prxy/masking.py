# src/pet_prxy/masking/masker.py
import copy
import json
import re
from collections.abc import AsyncGenerator, AsyncIterator
from typing import Any

from pet_prxy.ner import NERPipeline
from pet_prxy.storage import SQLiteRepository


class Masker:
    def __init__(self, ner: NERPipeline, repo: SQLiteRepository) -> None:
        self.ner = ner
        self.repo = repo

    async def mask_messages(
        self,
        session_id: str,
        messages: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], dict[str, str]]:
        """Маскирует текстовый content в списке OpenAI-сообщений.

        Возвращает кортеж:
        - копию списка messages с замаскированным content;
        - словарь {placeholder: original_value} для сущностей, найденных в этом запросе.
        """
        masked_messages: list[dict[str, Any]] = []
        applied_mappings: dict[str, str] = {}

        for message in messages:
            msg_copy = dict(message)
            content = msg_copy.get("content")

            # Прокси работает только со строковым content (tool calls / None пропускаем)
            if isinstance(content, str) and content:
                msg_copy["content"] = await self._mask_text(
                    session_id=session_id,
                    text=content,
                    applied_mappings=applied_mappings,
                )

            masked_messages.append(msg_copy)

        return masked_messages, applied_mappings

    async def _mask_text(
        self,
        session_id: str,
        text: str,
        applied_mappings: dict[str, str] | None = None,
    ) -> str:
        spans = self.ner.extract_entities(text)
        if not spans:
            return text

        # Сортируем по началу спана, чтобы собирать итоговую строку за один проход без смещения индексов
        spans = sorted(spans, key=lambda s: s.start)

        parts: list[str] = []
        last_end = 0

        for span in spans:
            # Защита на случай, если пайплайн вернул пересекающийся спан
            if span.start < last_end:
                continue

            parts.append(text[last_end : span.start])

            placeholder = await self.repo.get_or_create_placeholder(
                session_id=session_id,
                entity_type=span.entity_type,
                original_value=span.text,
            )
            parts.append(placeholder)

            if applied_mappings is not None:
                applied_mappings[placeholder] = span.text

            last_end = span.end

        parts.append(text[last_end:])
        return "".join(parts)


class Unmasker:
    def __init__(self, repo: SQLiteRepository) -> None:
        self.repo = repo

    @staticmethod
    def _replace_placeholders(text: str, mapping: dict[str, str]) -> str:
        if not text or not mapping:
            return text

        # Один проход по тексту: исключает повторную замену, если оригинальное
        # значение само похоже на плейсхолдер
        pattern = re.compile(
            "|".join(re.escape(k) for k in sorted(mapping, key=len, reverse=True))
        )
        return pattern.sub(lambda m: mapping[m.group(0)], text)

    async def unmask_text(self, session_id: str, text: str) -> str:
        if not text:
            return text

        mapping = await self.repo.get_session_mappings(session_id)
        return self._replace_placeholders(text, mapping)

    async def unmask_response(
        self, session_id: str, payload: dict[str, Any]
    ) -> dict[str, Any]:
        mapping = await self.repo.get_session_mappings(session_id)
        result = copy.deepcopy(payload)
        if not mapping:
            return result

        for choice in result.get("choices", []):
            message = choice.get("message")
            if isinstance(message, dict) and isinstance(message.get("content"), str):
                message["content"] = self._replace_placeholders(
                    message["content"], mapping
                )

        return result

    async def unmask_stream(
        self, session_id: str, chunks: AsyncIterator[str]
    ) -> AsyncGenerator[str, None]:
        mapping = await self.repo.get_session_mappings(session_id)
        if not mapping:
            async for chunk in chunks:
                yield chunk
            return

        buffer = SSEStreamBuffer(mapping)

        async for chunk in chunks:
            stripped = chunk.strip()
            if not stripped.startswith("data:"):
                yield chunk
                continue

            data_str = stripped.removeprefix("data:").strip()
            if data_str == "[DONE]":
                if remaining := buffer.flush():
                    yield self._make_sse_chunk(remaining)
                yield chunk
                continue

            try:
                data = json.loads(data_str)
            except json.JSONDecodeError:
                yield chunk
                continue

            choices = data.get("choices")
            if not choices:
                yield chunk
                continue

            choice = choices[0]
            delta = choice.get("delta") or {}
            content = delta.get("content")
            finish_reason = choice.get("finish_reason")

            out_text = ""
            if isinstance(content, str):
                out_text += buffer.feed(content)

            if finish_reason is not None:
                out_text += buffer.flush()

            if isinstance(content, str) or out_text:
                if out_text:
                    delta["content"] = out_text
                    choice["delta"] = delta
                    yield f"data: {json.dumps(data, ensure_ascii=False)}\n\n"
                elif finish_reason is not None or delta.get("role"):
                    # Буфер удерживает потенциальный плейсхолдер, но в чанке есть
                    # служебные поля (role / finish_reason) — отдаём без content
                    delta.pop("content", None)
                    choice["delta"] = delta
                    yield f"data: {json.dumps(data, ensure_ascii=False)}\n\n"
            else:
                yield chunk

        # Страховка, если поток завершился без [DONE] и finish_reason
        if remaining := buffer.flush():
            yield self._make_sse_chunk(remaining)

    @staticmethod
    def _make_sse_chunk(text: str) -> str:
        payload = {"choices": [{"index": 0, "delta": {"content": text}}]}
        return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


class SSEStreamBuffer:
    """Буфер для потокового размаскирования плейсхолдеров в SSE-чанках."""

    def __init__(self, mapping: dict[str, str]) -> None:
        self.mapping: dict[str, str] = mapping
        self.buffer: str = ""

    def feed(self, chunk: str) -> str:
        """Принимает очередной текстовый чанк и возвращает готовую к отправке часть."""
        if not chunk:
            return ""

        if not self.mapping:
            return chunk

        self.buffer += chunk
        output: list[str] = []

        while self.buffer:
            bracket_idx = self.buffer.find("[")

            # Нет открывающей скобки — весь буфер безопасен для отправки
            if bracket_idx == -1:
                output.append(self.buffer)
                self.buffer = ""
                break

            # Отдаём текст до первой '['
            if bracket_idx > 0:
                output.append(self.buffer[:bracket_idx])
                self.buffer = self.buffer[bracket_idx:]

            # Теперь self.buffer гарантированно начинается с '['
            close_idx = self.buffer.find("]")
            if close_idx != -1:
                candidate = self.buffer[: close_idx + 1]
                if candidate in self.mapping:
                    output.append(self.mapping[candidate])
                    self.buffer = self.buffer[close_idx + 1 :]
                    continue

                # Это не наш плейсхолдер (например, "[0]" или "[текст [PRIVATE_...]") —
                # отдаём только первую '[' и продолжаем сканировать остаток
                output.append(self.buffer[0])
                self.buffer = self.buffer[1:]
                continue

            # Закрывающей ']' ещё нет — проверяем, может ли буфер быть началом плейсхолдера
            if self._is_potential_placeholder(self.buffer):
                break

            # Буфер точно не является началом ни одного плейсхолдера из mapping
            output.append(self.buffer[0])
            self.buffer = self.buffer[1:]

        return "".join(output)

    def flush(self) -> str:
        """Сбрасывает остаток буфера в конце стрима (если плейсхолдер так и не закрылся)."""
        remaining = self.buffer
        self.buffer = ""
        return remaining

    def _is_potential_placeholder(self, text: str) -> bool:
        """Проверяет, является ли text префиксом хотя бы одного плейсхолдера из mapping."""
        return any(placeholder.startswith(text) for placeholder in self.mapping)