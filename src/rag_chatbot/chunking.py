"""Splitting documents into passages ("chunks") for retrieval.

Each chunk is a few paragraphs about one thing: small enough that its embedding is specific and the prompt holds
several of them, and well under the embedding model's 512-token input limit. Chunks are cut at the largest boundary
that fits (paragraph, then line, then sentence, then word), carry the section heading they fall under (so
"2019 – 2022, Acme" still says it is Experience), and overlap a little, so a fact split across a boundary is whole
in at least one chunk.
"""

import re
from dataclasses import dataclass

# Bump when chunk_text cuts documents differently: the index is rebuilt with the new chunks.
CHUNKER_VERSION = 2


@dataclass(frozen=True)
class Chunk:
    heading: str
    text: str


def normalize_text(raw: str) -> str:
    """Collapses the mess PDF text extraction leaves (odd spaces, hyphenated line breaks, runs of blank lines)."""
    text = raw.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[  -​  　]", " ", text)
    text = re.sub(r"[•●▪◦]\s*", "• ", text)  # bullet glyphs from PDFs
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)  # words hyphenated across lines
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


_MD_HEADING = re.compile(r"^#{1,6}\s+(.+?)\s*#*$")
_CAPS_HEADING = re.compile(r"^[A-Z][A-Z0-9 &/,'()+-]*:?$")


def heading_of(line: str) -> str | None:
    """A line that starts a section: a Markdown heading, or (as resumes do) a short line in capitals such as
    "EXPERIENCE" or "TECHNICAL SKILLS". Returns the heading's text, or None."""
    if m := _MD_HEADING.match(line):
        return m.group(1)
    t = line.strip()
    if 3 <= len(t) <= 40 and _CAPS_HEADING.match(t) and re.search(r"[A-Z]{3}", t):
        return t.removesuffix(":")
    return None


_MONTH = r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec|Spring|Summer|Fall|Autumn|Winter)[a-z]*\.?"
_DATE = rf"(?:{_MONTH}\s+)?(?:19|20)\d{{2}}"
_DATE_AT_END = re.compile(rf"{_DATE}(?:\s*(?:-|–|—|to)\s*(?:{_DATE}|Present|Current|Now))?\s*$", re.IGNORECASE)
_BULLET = re.compile(r"^\s*(?:[•●▪◦*-]|\d+[.)])\s")


def entry_header(line: str) -> bool:
    """A line that starts one entry of a resume section: a role, degree or project line ending in its dates, such
    as "Software Engineering Intern, Enterprise Engage Summer 2022" or "Software Engineer Nov 2020 - May 2021".
    Not a bullet, not a sentence (no closing period)."""
    t = line.strip()
    return 0 < len(t) <= 120 and not _BULLET.match(t) and not t.endswith(".") and bool(_DATE_AT_END.search(t))


def _organisation(line: str) -> bool:
    """The short line just above an entry header that names the company or school ("Indeed.com", "VMware"), as
    opposed to the wrapped end of the previous bullet ("service reliability.")."""
    t = line.strip()
    return (
        0 < len(t) <= 40
        and t[0].isupper()
        and not t.endswith((".", ",", ";", ":"))
        and not _BULLET.match(t)
        and not entry_header(t)
    )


def _sections(text: str) -> list[tuple[str, list[str]]]:
    """(heading, paragraphs) pairs; text before the first heading gets the heading "".

    Within a section, each resume entry (a dated role, degree or project) becomes its own sub-section headed
    "SECTION › Organisation › Role, dates", so its bullets are never mixed with another entry's and always say whose
    they are. The organisation carries over to the entries below it until another one is named (several roles at
    one company are often listed under one company line)."""
    out: list[tuple[str, list[str]]] = [("", [])]
    section, organisation = "", ""
    for para in re.split(r"\n\s*\n", text):
        body: list[str] = []
        for line in [*para.split("\n"), None]:  # None: end of paragraph
            heading = heading_of(line) if line is not None else None
            entry = line is not None and heading is None and entry_header(line)
            if entry and body and _organisation(body[-1]):
                organisation = body.pop().strip()
            if (line is None or heading is not None or entry) and body:
                out[-1][1].append("\n".join(body))
                body = []
            if heading is not None:
                section, organisation = heading, ""
                out.append((heading, []))
            elif entry:
                out.append((" › ".join(x for x in (section, organisation, line.strip()) if x), []))
            elif line and line.strip():
                body.append(line)
    # An entry with nothing under it (a role without bullets) still says what it was.
    return [(h, ps or [h.rsplit(" › ", 1)[-1]]) for h, ps in out if ps or " › " in h]


def _pack(parts: list[str], max_chars: int, joiner: str) -> list[str]:
    """Greedily joins consecutive parts into groups no longer than max_chars."""
    out: list[str] = []
    current = ""
    for p in parts:
        if current and len(current) + len(joiner) + len(p) > max_chars:
            out.append(current)
            current = p
        else:
            current = current + joiner + p if current else p
    if current:
        out.append(current)
    return out


_SPLITTERS = [(re.compile(r"\n"), "\n"), (re.compile(r"(?<=[.!?])\s+"), " "), (re.compile(r"\s+"), " ")]


def _pieces(text: str, max_chars: int) -> list[str]:
    """Pieces of text no longer than max_chars, cut at the largest boundary that works."""
    if len(text) <= max_chars:
        return [text]
    for pattern, joiner in _SPLITTERS:
        parts = [p for p in pattern.split(text) if p]
        if len(parts) > 1:
            return _pack([q for p in parts for q in _pieces(p, max_chars)], max_chars, joiner)
    return [text[i : i + max_chars] for i in range(0, len(text), max_chars)]  # one enormous "word"


def _tail(text: str, chars: int) -> str:
    """The end of text, about `chars` long, starting at a sentence or word boundary."""
    if chars <= 0:
        return ""
    if len(text) <= chars:
        return text
    cut = text[-chars:]
    if m := re.search(r"(?<=[.!?\n])\s+\S", cut):
        return cut[m.start() :].strip()
    word = cut.find(" ")
    return cut[word + 1 :] if word >= 0 else cut


def chunk_text(raw: str, max_chars: int = 1200, overlap_chars: int = 180) -> list[Chunk]:
    chunks: list[Chunk] = []
    # Pieces leave room for the overlap carried in from the previous chunk.
    piece_max = max(100, max_chars - overlap_chars - 2)
    for heading, paragraphs in _sections(normalize_text(raw)):
        units = [u for p in paragraphs for u in _pieces(p, piece_max)]
        body = ""
        for unit in units:
            if body and len(body) + 2 + len(unit) > max_chars:
                chunks.append(Chunk(heading, body))
                carried = _tail(body, overlap_chars)
                body = f"{carried}\n\n{unit}" if carried and len(carried) + 2 + len(unit) <= max_chars else unit
            else:
                body = f"{body}\n\n{unit}" if body else unit
        if body:
            chunks.append(Chunk(heading, body))
    return chunks


def passage_text(heading: str, text: str) -> str:
    """The text that is embedded and shown to the LLM for a chunk: its heading, then its body."""
    return f"{heading}\n{text}" if heading else text
