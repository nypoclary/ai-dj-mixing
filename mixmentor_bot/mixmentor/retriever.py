"""BM25 retriever over the prebuilt index."""
import json, os
from .text import terms
from .ingest import INDEX

K1, B = 1.5, 0.75

class Retriever:
    def __init__(self, path=INDEX):
        data = json.load(open(path, encoding="utf-8"))
        self.chunks, self.idf, self.avg = data["chunks"], data["idf"], data["avglen"]
        self.docs = data["docs"]
        self.vocab = set(self.idf)

    def score(self, q_terms, c):
        s = 0.0
        for t in set(q_terms):
            f = c["tf"].get(t, 0)
            if f:
                s += self.idf[t] * f * (K1 + 1) / (f + K1 * (1 - B + B * c["len"] / self.avg))
        return s

    def search(self, query, k=3):
        q = terms(query)
        scored = [(self.score(q, c), c) for c in self.chunks]
        scored = [x for x in scored if x[0] > 0]
        scored.sort(key=lambda x: -x[0])
        return q, scored[:k]

    def coverage(self, q_terms, hits):
        """Share of query terms that appear in the retrieved chunks."""
        q = set(q_terms)
        if not q:
            return 0.0
        seen = set()
        for _, c in hits:
            seen |= q & set(c["tf"])
        return len(seen) / len(q)
