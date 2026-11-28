"""Local embeddings with fastembed (ONNX, CPU, no torch).

Sync and CPU-bound: from async code (Ex4's endpoint) call it via `asyncio.to_thread`.
"""

import hashlib
from collections.abc import Callable
from pathlib import Path

import numpy as np
import truststore

truststore.inject_into_ssl()  # corporate TLS proxy: trust the macOS keychain for the model download

from fastembed import TextEmbedding  # noqa: E402  (after the SSL patch)
from huggingface_hub import hf_hub_download  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

MAX_MODEL_TOKENS = 512  # bge-small-en-v1.5: anything longer is silently truncated


class Embedder:
    def __init__(self, model: str, query_prefix: str) -> None:
        self.model_name = model
        self.query_prefix = query_prefix
        self._model = TextEmbedding(model)  # ~65MB download on first use, cached after

    def passages(self, texts: list[str], batch_size: int = 16) -> np.ndarray:
        # Sort by length so each batch pads to a similar size: ~1.6x faster than input order here.
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        vecs = np.stack(list(self._model.embed([texts[i] for i in order], batch_size=batch_size)))
        out = np.empty_like(vecs)
        out[order] = vecs
        return out  # unit-length float32 rows: cosine distance == 1 - dot product

    def query(self, q: str, prefix: bool = True) -> np.ndarray:
        return next(iter(self._model.embed([(self.query_prefix if prefix else "") + q])))


def embed_cached(
    embedder: Embedder, texts: list[str], cache: Path, log: Callable[[str], None] = print, step: int = 512
) -> np.ndarray:
    """Embeddings are the slow, expensive artifact: key them by content hash so re-indexing
    (new HNSW params, schema change) only embeds chunks whose text actually changed."""
    keys = [hashlib.sha1(f"{embedder.model_name}\n{t}".encode()).hexdigest() for t in texts]
    known: dict[str, np.ndarray] = {}
    if cache.exists():
        with np.load(cache) as d:
            known = dict(zip(d["keys"].tolist(), d["vectors"]))
    todo = [i for i, k in enumerate(keys) if k not in known]
    log(f"embeddings: {len(texts) - len(todo)} cached, {len(todo)} to embed")
    for start in range(0, len(todo), step):
        batch = todo[start : start + step]
        for i, v in zip(batch, embedder.passages([texts[i] for i in batch])):
            known[keys[i]] = v
        log(f"  {min(start + step, len(todo))}/{len(todo)}")
    out = np.stack([known[k] for k in keys])
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, keys=np.array(keys), vectors=out)
    return out


def model_tokenizer(model: str) -> Tokenizer:
    """The embedder's real tokenizer (Ex1 sized chunks with a chars/3.5 estimate: verify it)."""
    return Tokenizer.from_file(hf_hub_download(model, "tokenizer.json"))
