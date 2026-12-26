"""Okapi BM25 over pre-tokenised units, using an inverted index."""

import math
import re
from collections import Counter

_TOKEN = re.compile(r"[^\W_]+")


def tokenize(text):
    """Case-folded runs of letters and digits. Underscores split (founded_by -> founded, by)."""
    return _TOKEN.findall(text.casefold())


class BM25:
    def __init__(self, units, k1=1.5, b=0.75):
        if not (math.isfinite(k1) and k1 >= 0):
            raise ValueError("k1 must be a finite number >= 0")
        if not 0 <= b <= 1:
            raise ValueError("b must be between 0 and 1")
        self.k1, self.b = k1, b
        self.lengths = [len(u) for u in units]
        self.avgdl = sum(self.lengths) / len(units) if units else 0.0
        self.postings = {}
        for i, unit in enumerate(units):
            for term, tf in Counter(unit).items():
                self.postings.setdefault(term, []).append((i, tf))

    def idf(self, term):
        """Non-negative IDF variant: ln(1 + (N - df + 0.5) / (df + 0.5))."""
        df = len(self.postings.get(term, ()))
        return math.log(1 + (len(self.lengths) - df + 0.5) / (df + 0.5))

    def scores(self, query_tokens):
        """{unit index: score} for units sharing at least one term with the query.

        Each distinct query term counts once.
        """
        out = {}
        for term in sorted(set(query_tokens)):
            idf = self.idf(term)
            for i, tf in self.postings.get(term, ()):
                norm = 1 - self.b + self.b * self.lengths[i] / self.avgdl
                gain = idf * tf * (self.k1 + 1) / (tf + self.k1 * norm)
                out[i] = out.get(i, 0.0) + gain
        return out
