import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

from pet_prxy.ner.types import EntitySpan


class PrivacyFilterModel:
    def __init__(self, model_path: str, device: str | None = None) -> None:
        self.model_path = model_path
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._tokenizer = None
        self._model = None
        self._id2label: dict[int, str] = {}

    def load_model(self) -> None:
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_path, use_fast=True)
        self._model = AutoModelForTokenClassification.from_pretrained(self.model_path)
        self._model.to(self.device)
        self._model.eval()
        self._id2label = {int(k): v for k, v in self._model.config.id2label.items()}

    def predict(self, text: str) -> list[EntitySpan]:
        if not text:
            return []
        if self._model is None or self._tokenizer is None:
            raise RuntimeError("Model is not loaded. Call load_model() first.")

        encoding = self._tokenizer(
            text,
            return_tensors="pt",
            return_offsets_mapping=True,
            truncation=True,
        )
        offset_mapping: list[tuple[int, int]] = encoding.pop("offset_mapping")[0].tolist()
        inputs = {k: v.to(self.device) for k, v in encoding.items()}

        with torch.no_grad():
            logits = self._model(**inputs).logits[0].cpu()

        return self._decode_bioes(text, offset_mapping, logits)

    def _decode_bioes(
        self,
        text: str,
        offset_mapping: list[tuple[int, int]],
        logits: torch.Tensor,
    ) -> list[EntitySpan]:
        """Constrained BIOES-декодирование: I-/E-теги допускаются только после B-/I- того же типа."""
        spans: list[EntitySpan] = []
        current_type: str | None = None
        current_start: int | None = None
        current_end: int | None = None

        for (start, end), token_logits in zip(offset_mapping, logits):
            # Пропускаем спецтокены ([CLS], [SEP] и т.д.)
            if start == end:
                continue

            # Сортируем индексы меток по убыванию вероятности
            sorted_ids = torch.argsort(token_logits, descending=True).tolist()
            chosen_label = "O"

            for label_id in sorted_ids:
                label = self._id2label.get(label_id, "O")
                if _is_valid_transition(current_type, label):
                    chosen_label = label
                    break

            if chosen_label == "O":
                if current_type is not None and current_start is not None and current_end is not None:
                    spans.append(_make_span(text, current_start, current_end, current_type))
                current_type = current_start = current_end = None
                continue

            prefix, _, entity_type = chosen_label.partition("-")

            if prefix == "S":
                if current_type is not None and current_start is not None and current_end is not None:
                    spans.append(_make_span(text, current_start, current_end, current_type))
                spans.append(_make_span(text, start, end, entity_type))
                current_type = current_start = current_end = None
            elif prefix == "B":
                if current_type is not None and current_start is not None and current_end is not None:
                    spans.append(_make_span(text, current_start, current_end, current_type))
                current_type = entity_type
                current_start = start
                current_end = end
            elif prefix == "I":
                current_end = end
            elif prefix == "E":
                if current_start is not None:
                    spans.append(_make_span(text, current_start, end, entity_type))
                current_type = current_start = current_end = None

        # Закрываем незавершённый спан в конце текста
        if current_type is not None and current_start is not None and current_end is not None:
            spans.append(_make_span(text, current_start, current_end, current_type))

        return spans


def _is_valid_transition(current_type: str | None, next_label: str) -> bool:
    if next_label == "O":
        return True
    prefix, _, entity_type = next_label.partition("-")
    if prefix in ("B", "S"):
        return True
    if prefix in ("I", "E"):
        return current_type == entity_type
    return False


def _make_span(text: str, start: int, end: int, entity_type: str) -> EntitySpan:
    return EntitySpan(
        start=start,
        end=end,
        entity_type=entity_type,
        text=text[start:end],
        source="ml",
    )