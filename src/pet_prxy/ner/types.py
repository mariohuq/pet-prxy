from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class EntitySpan:
    start: int
    end: int
    entity_type: str
    text: str
    source: Literal["regex", "ml"]