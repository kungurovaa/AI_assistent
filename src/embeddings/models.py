from __future__ import annotations
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize


class TfidfEmbedding:
    """Local sparse lexical vectors (not neural semantic embeddings)."""
    def __init__(self, mode: str):
        if mode not in {"word", "char", "hybrid"}:
            raise ValueError(mode)
        self.mode = mode
        self.word = TfidfVectorizer(ngram_range=(1, 2), token_pattern=r"(?u)\b\w+\b", preprocessor=clean, sublinear_tf=True)
        self.char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), preprocessor=clean, sublinear_tf=True)

    def fit(self, texts):
        if self.mode in {"word", "hybrid"}:
            self.word.fit(texts)
        if self.mode in {"char", "hybrid"}:
            self.char.fit(texts)
        return self

    def encode(self, texts, query=False):
        parts = []
        if self.mode in {"word", "hybrid"}:
            parts.append(self.word.transform(texts).toarray())
        if self.mode in {"char", "hybrid"}:
            parts.append(self.char.transform(texts).toarray())
        return normalize(np.concatenate(parts, axis=1)).astype(np.float32)


def clean(text):
    return text.lower().replace("ё", "е")


class E5Embedding:
    name = "intfloat/multilingual-e5-small"

    def __init__(self, model_path=None):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_path or self.name, device="cpu", local_files_only=True)

    def fit(self, texts):
        return self

    def encode(self, texts, query=False):
        prefix = "query: " if query else "passage: "
        return self.model.encode([prefix + t for t in texts], normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False).astype(np.float32)


def make_embedding(name, model_path=None):
    return E5Embedding(model_path) if name == "e5" else TfidfEmbedding(name)
