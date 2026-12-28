"""Make a job description readable again.

The source postings lost their line breaks when cleaned, so list items run together
("data preparation.Utilize NLP..."). This restores headings and bullet points with
simple, conservative rules, and falls back to short paragraphs.
"""
import re

# "preparation.Utilize" / "equivalent).Must" / "later.Availability": a list item boundary
_JAMMED = re.compile(r"(?<=[a-z0-9\)%])\.(?=[A-Z])")
_BULLET_CHARS = re.compile(r"\s*[•●▪◦·]\s*")
# A short phrase ending in a colon at the start of a line or after a sentence:
# "How you will make an impact:", "What you'll need (Required):", "Responsibilities:"
_HEADING = re.compile(r"(?:^|(?<=[.!?]\s)|(?<=\n))([A-Z][^.:\n]{2,60}?):\s+")
_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")
_MD_SPECIAL = re.compile(r"([\\`*_{}\[\]#<>|])")


def _md(text: str) -> str:
    return _MD_SPECIAL.sub(r"\\\1", text.strip())


def _paragraphs(text: str, per: int = 3) -> list[str]:
    sentences = [s.strip() for s in _SENTENCE.split(text) if s.strip()]
    return [" ".join(sentences[i:i + per]) for i in range(0, len(sentences), per)]


def format_description(text: str, limit: int = 4000) -> str:
    """Return Markdown: bold headings, bullet points under them, short paragraphs elsewhere."""
    text = (text or "").strip()[:limit]
    if not text:
        return ""
    text = _BULLET_CHARS.sub("\n", text)
    text = _JAMMED.sub(".\n", text)

    raw = _HEADING.split(text)  # [intro, heading1, body1, heading2, body2, ...]
    parts = [raw[0]]
    for i in range(1, len(raw) - 1, 2):  # keep only heading-like phrases; merge the rest back
        h, body = raw[i], raw[i + 1]
        if len(h.split()) <= 7 and h.count("(") == h.count(")"):
            parts += [h, body]
        else:
            parts[-1] = f"{parts[-1]} {h}: {body}"
    out: list[str] = []
    intro = parts[0].strip()
    if intro:
        lines = [ln.strip() for ln in intro.split("\n") if ln.strip()]
        if len(lines) > 2:
            while lines and len(lines[0]) > 160:  # a long opening is prose, not a list item
                out += [_md(p) + "\n" for p in _paragraphs(lines.pop(0))]
            out += [f"- {_md(ln)}" for ln in lines]
        else:
            out += [_md(p) + "\n" for p in _paragraphs(" ".join(lines))]
    for i in range(1, len(parts) - 1, 2):
        heading, body = parts[i].strip(), parts[i + 1].strip()
        out.append(f"\n**{_md(heading)}**\n")
        items = [ln.strip() for ln in body.split("\n") if ln.strip()]
        if len(items) == 1 and len(_SENTENCE.split(items[0])) > 2:
            items = [s.strip() for s in _SENTENCE.split(items[0]) if s.strip()]
        out += [f"- {_md(it)}" for it in items]
    return "\n".join(out).strip()
