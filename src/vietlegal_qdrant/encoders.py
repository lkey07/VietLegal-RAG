"""The embedding model and the cross-encoder reranker, pinned to exact revisions."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import torch
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

from vietlegal_qdrant.store import Hit

EMBEDDING = ("AITeamVN/Vietnamese_Embedding", "dea33aa1ab339f38d66ae0a40e6c40e0a9249568")
RERANKER = ("AITeamVN/Vietnamese_Reranker", "f536976248403314225d7fdfdbc87f0e9516a54e")
MAX_TOKENS = 1024


class _Encoder:
    """Runs a model over texts of similar length, in batches bounded by their tokens."""

    def __init__(self, model_class: type, source: tuple[str, str], *, batch_tokens: int) -> None:
        name, revision = source
        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if self._device == "cuda" else torch.float32
        self._tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
        self._model = model_class.from_pretrained(name, revision=revision, dtype=dtype).to(self._device).eval()
        self._batch_tokens = batch_tokens

    @torch.inference_mode()
    def _run(self, *texts: Sequence[str]) -> torch.Tensor:
        ids = self._tokenizer(*map(list, texts), truncation="longest_first", max_length=MAX_TOKENS)["input_ids"]
        order = sorted(range(len(ids)), key=lambda i: -len(ids[i]))
        results: list[torch.Tensor | None] = [None] * len(ids)
        start = 0
        while start < len(order):
            size = max(1, self._batch_tokens // len(ids[order[start]]))
            batch = order[start : start + size]
            inputs = self._tokenizer.pad({"input_ids": [ids[i] for i in batch]}, return_tensors="pt")
            for index, row in zip(batch, self._output(inputs.to(self._device)).float().cpu(), strict=True):
                results[index] = row
            start += size
        return torch.stack(results)

    def _output(self, inputs) -> torch.Tensor:
        raise NotImplementedError


class Embedder(_Encoder):
    def __init__(self, *, batch_tokens: int = 8192) -> None:
        super().__init__(AutoModel, EMBEDDING, batch_tokens=batch_tokens)

    def _output(self, inputs) -> torch.Tensor:
        return torch.nn.functional.normalize(self._model(**inputs).last_hidden_state[:, 0].float(), dim=-1)

    def encode(self, texts: Sequence[str]) -> torch.Tensor:
        return self._run(texts)


class Reranker(_Encoder):
    def __init__(self, *, batch_tokens: int = 8192) -> None:
        super().__init__(AutoModelForSequenceClassification, RERANKER, batch_tokens=batch_tokens)

    def _output(self, inputs) -> torch.Tensor:
        return self._model(**inputs).logits.view(-1)

    def rerank(self, question: str, hits: Sequence[Hit]) -> list[Hit]:
        """Order the hits by how well each passage answers the question."""

        if not hits:
            return []
        scores = self._run([question] * len(hits), [hit.text for hit in hits]).tolist()
        return sorted((replace(h, score=s) for h, s in zip(hits, scores, strict=True)), key=lambda h: -h.score)
