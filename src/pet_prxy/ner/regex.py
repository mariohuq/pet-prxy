import re

from pet_prxy.ner.types import EntitySpan

DEFAULT_PATTERNS: dict[str, re.Pattern[str]] = {
    "secret": re.compile(
        r"\b(?:sk-[A-Za-z0-9_-]{20,}|ghp_[A-Za-z0-9]{36}|eyJ[A-Za-z0-9_-]+\.eyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+)\b"
    ),
    "private_email": re.compile(
        r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
    ),
    "private_phone": re.compile(
        r"(?<!\w)(?:\+7|8)[\s\-]?\(?\d{3}\)?[\s\-]?\d{3}[\s\-]?\d{2}[\s\-]?\d{2}(?!\w)"
    ),
    "account_number": re.compile(
        r"(?:"
        r"\b\d{3}-\d{3}-\d{3}[\s-]\d{2}\b"  # СНИЛС
        r"|\b(?:\d{4}[\s-]?){3}\d{4}\b"    # Номер банковской карты (16 цифр)
        r"|\bИНН[\s:№]*\d{10}(?:\d{2})?\b" # ИНН (10 или 12 цифр с префиксом)
        r")",
        re.IGNORECASE,
    ),
}


class RegexDetector:
    def __init__(self, patterns: dict[str, re.Pattern[str]] | None = None) -> None:
        self.patterns: dict[str, re.Pattern[str]] = patterns or DEFAULT_PATTERNS

    def detect(self, text: str) -> list[EntitySpan]:
        if not text:
            return []

        spans: list[EntitySpan] = []
        for entity_type, pattern in self.patterns.items():
            for match in pattern.finditer(text):
                spans.append(
                    EntitySpan(
                        start=match.start(),
                        end=match.end(),
                        entity_type=entity_type,
                        text=match.group(0),
                        source="regex",
                    )
                )

        return sorted(spans, key=lambda s: (s.start, -(s.end - s.start)))