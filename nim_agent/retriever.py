"""TF-IDF retriever over the local ``docs/`` corpus (stdlib only).

No embeddings, no vector store, no network: each document is split into
passages, each passage is a bag of words, and a query is scored by
TF-IDF cosine similarity. Scores are comparable within one corpus only.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path

_TOKEN_RE = re.compile(r"[a-z0-9]+")

# Small stopword list: keeps the idf mass on content words.
STOPWORDS = frozenset(
    "a an the is are was were be been being of to in on for and or with by "
    "as at from this that it its into over under not no do does did can could "
    "will would should may might you your we our they their he she his her "
    "i me my what which who whom when where why how".split()
)


@dataclass
class Passage:
    doc_id: str
    text: str
    score: float = 0.0


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


def split_passages(text: str) -> list[str]:
    """Split a markdown doc into passages at headings: one passage per
    ``#`` section, heading included. With a corpus this small (one
    section per doc) that keeps each document's facts together, so a
    query about the NIM endpoint lands on the passage that actually
    contains the URL instead of on a stray paragraph."""
    sections: list[str] = []
    current: list[str] = []
    for line in text.splitlines():
        if line.startswith("# ") and current:
            sections.append("\n".join(current).strip())
            current = [line]
        else:
            current.append(line)
    if current:
        sections.append("\n".join(current).strip())
    return [s for s in sections if s]


class Retriever:
    """In-memory TF-IDF retriever built from a directory of .md files."""

    def __init__(self, docs_dir: str | Path):
        self.docs_dir = Path(docs_dir)
        self.passages: list[Passage] = []
        self._idf: dict[str, float] = {}
        self._vectors: list[dict[str, float]] = []
        self._build()

    def _build(self) -> None:
        docs = sorted(self.docs_dir.glob("*.md"))
        raw: list[tuple[str, str]] = []
        for path in docs:
            text = path.read_text(encoding="utf-8")
            for block in split_passages(text):
                raw.append((path.name, block))
        n = len(raw)
        df: dict[str, int] = {}
        tokenized = [tokenize(text) for _, text in raw]
        for tokens in tokenized:
            for tok in set(tokens):
                df[tok] = df.get(tok, 0) + 1
        self._idf = {t: math.log((n + 1) / (c + 1)) + 1.0 for t, c in df.items()}
        for (doc_id, text), tokens in zip(raw, tokenized):
            vec: dict[str, float] = {}
            for tok in tokens:
                vec[tok] = vec.get(tok, 0.0) + 1.0
            norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
            vec = {t: (c / norm) * self._idf.get(t, 1.0) for t, c in vec.items()}
            self.passages.append(Passage(doc_id=doc_id, text=text))
            self._vectors.append(vec)

    def search(self, query: str, k: int = 3) -> list[Passage]:
        """Return up to k passages ranked by TF-IDF cosine similarity."""
        qtokens = tokenize(query)
        if not qtokens:
            return []
        qvec: dict[str, float] = {}
        for tok in qtokens:
            qvec[tok] = qvec.get(tok, 0.0) + 1.0
        qnorm = math.sqrt(sum(v * v for v in qvec.values())) or 1.0
        qvec = {t: (c / qnorm) * self._idf.get(t, 1.0) for t, c in qvec.items()}
        scored: list[tuple[float, int]] = []
        for i, vec in enumerate(self._vectors):
            score = sum(qvec.get(t, 0.0) * w for t, w in vec.items())
            if score > 0:
                scored.append((score, i))
        scored.sort(reverse=True)
        out = []
        for score, i in scored[:k]:
            p = self.passages[i]
            out.append(Passage(doc_id=p.doc_id, text=p.text, score=round(score, 4)))
        return out
