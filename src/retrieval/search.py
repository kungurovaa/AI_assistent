from __future__ import annotations
import math
import re
import uuid
from collections import Counter
from dataclasses import dataclass
import numpy as np
from src.embeddings.models import make_embedding, clean
from src.rag.corpus import Chunk


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float


class VectorSearch:
    def __init__(self, chunks, embedding="word", backend="numpy", model_path=None):
        if not chunks:
            raise ValueError("No indexable chunks")
        self.chunks = list(chunks)
        self.backend = backend
        self.embedding = make_embedding(embedding, model_path).fit([c.text for c in chunks])
        self.matrix = self.embedding.encode([c.text for c in chunks])
        self.client = None
        if backend == "qdrant":
            from qdrant_client import QdrantClient, models
            self.client = QdrantClient(":memory:")
            self.client.create_collection("knowledge", vectors_config=models.VectorParams(size=self.matrix.shape[1], distance=models.Distance.COSINE))
            self.by_id = {str(uuid.uuid5(uuid.NAMESPACE_URL, c.id)): c for c in chunks}
            points = [models.PointStruct(id=str(uuid.uuid5(uuid.NAMESPACE_URL, c.id)), vector=v.tolist(), payload={"chunk_id": c.id, "parent_id": c.parent_id, "text": c.text, "document_id": c.document_id, "source_title": c.source_title, "source_url": c.source_url, "status": c.status, "verified_at": c.verified_at, "review_due": c.review_due, "audience": c.audience}) for c, v in zip(chunks, self.matrix)]
            self.client.upsert("knowledge", points=points, wait=True)
        elif backend != "numpy":
            raise ValueError(backend)

    def search(self, question, k, min_score=0.0):
        if k < 1 or not 0 <= min_score <= 1:
            raise ValueError("k > 0 and 0 <= min_score <= 1 required")
        q = self.embedding.encode([question], query=True)[0]
        if not np.any(q):
            return []
        if self.client is not None:
            # Exhaustive query on this tiny corpus ensures stable tie-breaking across backends.
            out = self.client.query_points("knowledge", query=q.tolist(), limit=len(self.chunks), with_payload=False).points
            hits = [Hit(self.by_id[str(p.id)], float(p.score)) for p in out]
        else:
            hits = [Hit(c, float(s)) for c, s in zip(self.chunks, self.matrix @ q)]
        return sorted((h for h in hits if h.score > min_score), key=lambda h: (-h.score, h.chunk.id))[:k]

    def close(self):
        if self.client is not None:
            self.client.close()


class BM25Search:
    """Lexical control; same chunks, same k, positive scores only."""
    def __init__(self, chunks):
        self.chunks = chunks
        self.freqs = [Counter(self.tokens(c.text)) for c in chunks]
        self.lengths = [sum(x.values()) for x in self.freqs]
        self.avg = sum(self.lengths) / len(chunks)
        self.df = Counter(t for f in self.freqs for t in f)

    @staticmethod
    def tokens(text):
        return re.findall(r"[^\W_]+", text.casefold().replace("ё", "е"), re.UNICODE)

    def search(self, question, k, min_score=0.0):
        terms = sorted(set(self.tokens(question)))
        hits = []
        for c, f, length in zip(self.chunks, self.freqs, self.lengths):
            score = 0.0
            for t in terms:
                tf = f[t]
                if tf:
                    df = self.df[t]
                    idf = math.log1p((len(self.chunks) - df + 0.5) / (df + 0.5))
                    score += idf * tf * 2.5 / (tf + 1.5 * (0.25 + 0.75 * length / self.avg))
            if score > min_score:
                hits.append(Hit(c, score))
        return sorted(hits, key=lambda h: (-h.score, h.chunk.id))[:k]

    def close(self):
        pass
