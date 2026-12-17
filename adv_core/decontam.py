"""Decontamination: keep evaluation problems out of falsification-10k.

A candidate training task is dropped when its problem text or its reference
solution overlaps an evaluation item, by exact match after normalisation or by
word n-gram overlap coefficient at or above a threshold.
"""

import re
from collections import Counter
from typing import Dict, Iterable, List, Optional, Set, Tuple

_WS = re.compile(r"\s+")
_TOKEN = re.compile(r"[a-z0-9_]+")


def normalize(text: str) -> str:
    """Lowercase and collapse whitespace."""
    return _WS.sub(" ", (text or "").lower()).strip()


def _shingles(text: str, n: int) -> Set[Tuple[str, ...]]:
    toks = _TOKEN.findall(normalize(text))
    if len(toks) < n:
        return {tuple(toks)} if toks else set()
    return {tuple(toks[i:i + n]) for i in range(len(toks) - n + 1)}


def _overlap(a: Set, b: Set) -> float:
    if not a or not b:
        return 0.0
    # Overlap coefficient: also catches an eval item embedded in a longer text.
    return len(a & b) / min(len(a), len(b))


class DecontaminationIndex:
    """Index of evaluation items; query with is_contaminated(problem, code)."""

    def __init__(self, n: int = 3, threshold: float = 0.6) -> None:
        self.n = n
        self.threshold = threshold
        self._exact: Dict[str, str] = {}
        self._items: List[Tuple[str, Set[Tuple[str, ...]]]] = []
        self._inverted: Dict[Tuple[str, ...], List[int]] = {}
        self.stats: Counter = Counter()

    def add(self, source: str, *texts: str) -> None:
        """Register one evaluation item (prompt, solution, ...) under a source label."""
        for text in texts:
            if not text or not text.strip():
                continue
            self._exact[normalize(text)] = source
            sh = _shingles(text, self.n)
            idx = len(self._items)
            self._items.append((source, sh))
            for s in sh:
                self._inverted.setdefault(s, []).append(idx)

    def __len__(self) -> int:
        return len(self._items)

    def match(self, text: str) -> Optional[str]:
        """Return the source label of the first overlapping eval item, else None."""
        if not text or not text.strip():
            return None
        exact = self._exact.get(normalize(text))
        if exact:
            return exact
        sh = _shingles(text, self.n)
        hits: Counter = Counter()
        for s in sh:
            for i in self._inverted.get(s, ()):
                hits[i] += 1
        for i, _ in hits.most_common(20):
            src, ish = self._items[i]
            if _overlap(sh, ish) >= self.threshold:
                return src
        return None

    def is_contaminated(self, problem: str, code: str = "") -> bool:
        """True if the problem text or solution overlaps any indexed eval item."""
        hit = self.match(problem) or self.match(code)
        self.stats["checked"] += 1
        if hit:
            self.stats["dropped"] += 1
            self.stats[f"dropped_by_{hit}"] += 1
            return True
        return False

    def report(self) -> Dict[str, int]:
        return dict(self.stats)


def build_index(
    humaneval_rows: Iterable[dict] = (),
    mbpp_test_rows: Iterable[dict] = (),
    math500_rows: Iterable[dict] = (),
    n: int = 3,
    threshold: float = 0.6,
) -> DecontaminationIndex:
    """Build an index from the raw benchmark rows used for evaluation."""
    idx = DecontaminationIndex(n=n, threshold=threshold)
    for r in humaneval_rows:
        idx.add("humaneval", r.get("prompt", ""), (r.get("prompt", "") + r.get("canonical_solution", "")))
    for r in mbpp_test_rows:
        idx.add("mbpp_test", r.get("text", ""), r.get("code", ""))
    for r in math500_rows:
        idx.add("math500", r.get("problem", ""))
    return idx
