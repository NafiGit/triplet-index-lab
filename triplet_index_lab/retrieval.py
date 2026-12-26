"""The three indexing modes and reciprocal rank fusion."""

import math
from dataclasses import dataclass

from .bm25 import BM25, tokenize

MODES = ("text", "inline", "dual")
TRIPLET_UNITS = ("triplet", "doc")


@dataclass(frozen=True)
class Config:
    triplet_weight: float = 1.0
    rrf_k: float = 60.0
    triplet_unit: str = "triplet"
    k1: float = 1.5
    b: float = 0.75

    def __post_init__(self):
        if not (math.isfinite(self.triplet_weight) and self.triplet_weight >= 0):
            raise ValueError("triplet weight must be a finite number >= 0")
        if not (math.isfinite(self.rrf_k) and self.rrf_k >= 0):
            raise ValueError("rrf k must be a finite number >= 0")
        if self.triplet_unit not in TRIPLET_UNITS:
            raise ValueError(f"triplet unit must be one of {TRIPLET_UNITS}")


@dataclass(frozen=True)
class Hit:
    doc_id: str
    score: float
    text_rank: int = None
    triplet_rank: int = None
    triplet: tuple = None  # best-matching triplet (dual mode, per-triplet unit)


def _ranked(scores):
    """[(doc id, score)] best first; equal scores are ordered by document id."""
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


def rrf(text_ids, triplet_ids, weight, k):
    """Weighted reciprocal rank fusion. Returns [(id, score, text_rank, triplet_rank)].

    score = 1/(k + text_rank) + weight/(k + triplet_rank); a list that lacks the
    document adds nothing. Ties prefer the better text rank, then the id.
    """
    text = {d: r for r, d in enumerate(text_ids, 1)}
    triplet = {d: r for r, d in enumerate(triplet_ids, 1)} if weight > 0 else {}
    fused = []
    for d in set(text) | set(triplet):
        score = 0.0
        if d in text:
            score += 1 / (k + text[d])
        if d in triplet:
            score += weight / (k + triplet[d])
        fused.append((d, score, text.get(d), triplet.get(d)))
    fused.sort(key=lambda f: (-f[1], f[2] or math.inf, f[0]))
    return fused


class Retriever:
    def __init__(self, docs, mode, config=Config()):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        self.mode, self.config = mode, config
        self.ids = [d.id for d in docs]
        units = [tokenize(d.text) for d in docs]
        if mode == "inline":
            units = [u + tokenize(" ".join(" ".join(t) for t in d.triplets))
                     for u, d in zip(units, docs)]
        self.main = BM25(units, config.k1, config.b)
        if mode == "dual":
            self.owners, self.triplets, triplet_units = [], [], []
            for d in docs:
                if not d.triplets:
                    continue
                if config.triplet_unit == "triplet":
                    groups = [(t, " ".join(t)) for t in d.triplets]
                else:
                    groups = [(None, " ".join(" ".join(t) for t in d.triplets))]
                for triplet, text in groups:
                    self.owners.append(d.id)
                    self.triplets.append(triplet)
                    triplet_units.append(tokenize(text))
            self.side = BM25(triplet_units, config.k1, config.b)

    def search(self, query):
        """All matching documents, best first."""
        tokens = tokenize(query)
        ranked = _ranked({self.ids[i]: s for i, s in self.main.scores(tokens).items()})
        if self.mode != "dual":
            return [Hit(d, s, text_rank=r if self.mode == "text" else None)
                    for r, (d, s) in enumerate(ranked, 1)]
        best = {}  # doc id -> (score, triplet); a document scores as its best unit
        for i, score in sorted(self.side.scores(tokens).items()):
            owner = self.owners[i]
            if owner not in best or score > best[owner][0]:
                best[owner] = (score, self.triplets[i])
        side = _ranked({d: s for d, (s, _) in best.items()})
        fused = rrf([d for d, _ in ranked], [d for d, _ in side],
                    self.config.triplet_weight, self.config.rrf_k)
        return [Hit(d, s, tr, pr, best[d][1] if pr else None) for d, s, tr, pr in fused]
