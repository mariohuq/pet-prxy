from pet_prxy.ner.privacy_filter import PrivacyFilterModel
from pet_prxy.ner.regex import RegexDetector
from pet_prxy.ner.types import EntitySpan


class NERPipeline:
    def __init__(
        self,
        regex_detector: RegexDetector,
        ml_model: PrivacyFilterModel,
    ) -> None:
        self.regex_detector = regex_detector
        self.ml_model = ml_model

    def extract_entities(self, text: str) -> list[EntitySpan]:
        if not text:
            return []

        regex_spans = self.regex_detector.detect(text)
        ml_spans = self.ml_model.predict(text)
        return _merge_overlapping_spans(regex_spans, ml_spans)

    
def _merge_overlapping_spans(
    regex_spans: list[EntitySpan],
    ml_spans: list[EntitySpan],
) -> list[EntitySpan]:
    """
    Объединяет спаны из Regex и ML.
    При пересечении приоритет:
    1. Regex (детерминированные формальные идентификаторы)
    2. Более длинный спан
    3. Более раннее начало в тексте
    """
    candidates = sorted(
        [*regex_spans, *ml_spans],
        key=lambda s: (s.source != "regex", -(s.end - s.start), s.start),
    )

    selected: list[EntitySpan] = []
    for candidate in candidates:
        if any(
            candidate.start < existing.end and candidate.end > existing.start
            for existing in selected
        ):
            continue
        selected.append(candidate)

    return sorted(selected, key=lambda s: s.start)