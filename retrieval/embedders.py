"""Embedding backends behind one interface. Vectors are L2-normalised float32."""
from __future__ import annotations

import os
from abc import ABC, abstractmethod

import numpy as np

BGE_M3_REPO = "BAAI/bge-m3"
# files needed for the sentence-transformers dense model (skips onnx/, imgs/, colbert, sparse)
BGE_M3_PATTERNS = [
    "config.json", "config_sentence_transformers.json", "modules.json",
    "sentence_bert_config.json", "1_Pooling/config.json", "pytorch_model.bin",
    "sentencepiece.bpe.model", "special_tokens_map.json", "tokenizer.json",
    "tokenizer_config.json",
]


class Embedder(ABC):
    slug: str
    model_id: str
    dim: int

    @abstractmethod
    def encode(self, texts: list[str], *, is_query: bool = False) -> np.ndarray: ...

    @abstractmethod
    def token_lengths(self, texts: list[str]) -> list[int]: ...

    @abstractmethod
    def describe(self) -> dict: ...


class BGEM3Embedder(Embedder):
    slug = "bge-m3"
    model_id = BGE_M3_REPO
    dim = 1024

    def __init__(self, device: str = "cpu", revision: str | None = None,
                 max_length: int = 8192, batch_size: int = 8):
        import torch
        from huggingface_hub import HfApi, snapshot_download
        from sentence_transformers import SentenceTransformer

        self.device = device
        self.max_length = max_length
        self.batch_size = batch_size
        self.revision = revision or HfApi().model_info(BGE_M3_REPO).sha
        path = snapshot_download(BGE_M3_REPO, revision=self.revision,
                                 allow_patterns=BGE_M3_PATTERNS)
        self.model = SentenceTransformer(path, device=device)
        self.model.max_seq_length = max_length
        self.tokenizer = self.model.tokenizer
        self.torch_version = torch.__version__

    def encode(self, texts, *, is_query=False):
        # BGE-M3 needs no query instruction prefix.
        v = self.model.encode(texts, batch_size=self.batch_size, normalize_embeddings=True,
                              convert_to_numpy=True, show_progress_bar=False)
        return np.ascontiguousarray(v, dtype=np.float32)

    def token_lengths(self, texts):
        enc = self.tokenizer(texts, add_special_tokens=True, truncation=False)
        return [len(x) for x in enc["input_ids"]]

    def describe(self):
        return {"backend": self.slug, "model": self.model_id, "revision": self.revision,
                "device": self.device, "max_length": self.max_length, "dim": self.dim,
                "torch": self.torch_version}


class OpenAIEmbedder(Embedder):
    """text-embedding-3-large. Key read ONLY from env var OPENAI_API_KEY. Not exercised yet."""
    slug = "openai-te3-large"
    model_id = "text-embedding-3-large"
    dim = 3072

    def __init__(self, batch_size: int = 64):
        from openai import OpenAI
        if not os.environ.get("OPENAI_API_KEY"):
            raise RuntimeError("OPENAI_API_KEY environment variable is not set")
        self.client = OpenAI()  # picks up OPENAI_API_KEY itself
        self.batch_size = batch_size

    def encode(self, texts, *, is_query=False):
        out = []
        for i in range(0, len(texts), self.batch_size):
            r = self.client.embeddings.create(model=self.model_id,
                                              input=texts[i:i + self.batch_size])
            out.extend(d.embedding for d in sorted(r.data, key=lambda d: d.index))
        v = np.asarray(out, dtype=np.float32)
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        return v

    def token_lengths(self, texts):
        import tiktoken  # optional; only for reporting
        enc = tiktoken.get_encoding("cl100k_base")
        return [len(enc.encode(t)) for t in texts]

    def describe(self):
        return {"backend": self.slug, "model": self.model_id, "dim": self.dim}


def get_embedder(name: str, **kw) -> Embedder:
    if name == "bge-m3":
        return BGEM3Embedder(**kw)
    if name == "openai-te3-large":
        return OpenAIEmbedder(**kw)
    raise ValueError(f"unknown backend {name!r}")
