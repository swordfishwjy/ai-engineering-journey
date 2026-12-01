"""Cross-encoder reranking: reads (question, chunk) *together*, so it can tell
"Starlette's TestClient source" from "FastAPI's testing tutorial" where two separate embeddings can't.

Sync and CPU-bound, like embed.py: from async code (Ex4), call it via `asyncio.to_thread`.
"""

from collections.abc import Iterable
from typing import Protocol

import truststore

truststore.inject_into_ssl()  # corporate TLS proxy, as in embed.py

from fastembed.rerank.cross_encoder import TextCrossEncoder  # noqa: E402

from .models import Chunk  # noqa: E402

DEFAULT_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"  # 80MB; won the Ex3 bake-off (see the guide)


class CrossEncoder(Protocol):
    def rerank(self, query: str, documents: Iterable[str], batch_size: int = ...) -> Iterable[float]: ...


def load(model: str = DEFAULT_MODEL) -> TextCrossEncoder:
    return TextCrossEncoder(model_name=model)


def rerank(
    encoder: CrossEncoder, q: str, chunks: list[Chunk], top: int = 5, header: bool = True
) -> list[tuple[Chunk, float]]:
    """Score every candidate against the question, best first. Scores are raw logits:
    comparable within one model, not probabilities (Ex5 calibrates a threshold on them).

    header=True scores `path > heading` + text: the path is how the model tells FastAPI from Starlette."""
    texts = [c.embed_text() if header else c.text for c in chunks]
    # Length-sorted small batches: each batch pads to its longest pair (measured: 770 -> 530 ms for 30).
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    scores = [0.0] * len(texts)
    for i, s in zip(order, encoder.rerank(q, [texts[i] for i in order], batch_size=8), strict=True):
        scores[i] = float(s)
    return sorted(zip(chunks, scores, strict=True), key=lambda cs: cs[1], reverse=True)[:top]
