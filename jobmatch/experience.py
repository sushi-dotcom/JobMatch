"""Find the minimum years of experience a job posting asks for.

Handles "3-5 years of experience", "2+ years experience in", "minimum 3 years of", "0-1 yrs exp".
Only counts numbers next to the word "experience" (or "exp"), so "founded 10 years ago" is ignored.
"""
import re

_YEARS = re.compile(r"(\d{1,2})\s*(?:\+|plus)?\s*(?:(?:-|–|—|to)\s*\d{1,2}\s*\+?\s*)?(?:years?|yrs?)\b",
                    re.I)
_CONTEXT = re.compile(r"\bexperience\b|\bexp\b", re.I)


def min_years(text: str | None) -> int | None:
    """Smallest stated years-of-experience requirement, or None if the posting states none."""
    found = []
    for m in _YEARS.finditer(text or ""):
        n = int(m.group(1))
        if n > 15:
            continue
        around = text[m.end():m.end() + 60] + " " + text[max(0, m.start() - 40):m.start()]
        if _CONTEXT.search(around):
            found.append(n)
    return min(found) if found else None
