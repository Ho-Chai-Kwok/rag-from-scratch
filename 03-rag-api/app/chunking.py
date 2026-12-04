"""Document loading and three chunking strategies."""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

DATA = Path(os.getenv("DATA_DIR", Path(__file__).resolve().parents[2] / "data"))

# an RST heading is a line of text followed by a line of =, -, ~ or ^ characters
HEADING = re.compile(r"^(?P<title>[^\n]+)\n(?P<rule>[=\-~^]{3,})\s*$", re.MULTILINE)


@dataclass
class Chunk:
    id: str
    doc: str
    text: str
    heading: str = ""

    def for_embedding(self, with_header: bool) -> str:
        if not with_header:
            return self.text
        # contextual header: tell the embedder which document and section this came from
        return f"{self.doc} | {self.heading}\n{self.text}"


def load_docs(folder: Path = DATA) -> dict[str, str]:
    return {p.stem: p.read_text(encoding="utf-8") for p in sorted(folder.glob("pep-*.rst"))}


def doc_title(text: str) -> str:
    m = re.search(r"^Title:\s*(.+)$", text, re.MULTILINE)
    return m.group(1).strip() if m else ""


def fixed_chunks(doc: str, text: str, size: int = 800, overlap: int = 150) -> list[Chunk]:
    """Split every `size` characters, with overlap, nudged to the nearest whitespace."""
    chunks, start, i = [], 0, 0
    title = doc_title(text)
    while start < len(text):
        end = min(len(text), start + size)
        if end < len(text):
            space = text.rfind(" ", start + size - 100, end)
            end = space if space > start else end
        chunks.append(Chunk(f"{doc}#f{i}", doc, text[start:end].strip(), title))
        if end == len(text):
            break
        start, i = end - overlap, i + 1
    return [c for c in chunks if c.text]


def section_chunks(doc: str, text: str, max_size: int = 1500) -> list[Chunk]:
    """Split on headings so each chunk is one section. Long sections are split further."""
    title = doc_title(text)
    marks = [(m.start(), m.group("title").strip()) for m in HEADING.finditer(text)]
    bounds = [(0, "Header")] + marks + [(len(text), "")]
    chunks = []
    for (start, heading), (end, _) in zip(bounds, bounds[1:]):
        body = text[start:end].strip()
        if not body:
            continue
        label = f"{title} > {heading}" if title else heading
        if len(body) <= max_size:
            chunks.append(Chunk(f"{doc}#s{len(chunks)}", doc, body, label))
        else:
            for piece in fixed_chunks(doc, body, size=max_size, overlap=200):
                chunks.append(Chunk(f"{doc}#s{len(chunks)}", doc, piece.text, label))
    return chunks


STRATEGIES = {
    "fixed_400": lambda d, t: fixed_chunks(d, t, size=400, overlap=80),
    "fixed_800": lambda d, t: fixed_chunks(d, t, size=800, overlap=150),
    "section": section_chunks,
}


def build_chunks(strategy: str, docs: dict[str, str] | None = None) -> list[Chunk]:
    docs = docs or load_docs()
    return [c for name, text in docs.items() for c in STRATEGIES[strategy](name, text)]
