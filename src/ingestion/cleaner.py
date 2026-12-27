"""Conservative text cleaning, currency symbol normalization, and anomaly detection.

Safety guarantees:
- Never modifies digits, percentages, durations, or policy wording.
- Converts `■` -> `₹` ONLY when `■` immediately precedes a numeric currency amount
  (and is separated from prior letters/digits, e.g. start-of-string, space, `(`, `-`, `<`, `>`).
- Flags malformed Indian comma formats such as `₹1,00,0` or `₹5,00,0` WITHOUT guessing
  the intended value.
- Flags any leftover unnormalized `■` glyphs for audit inspection.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from src.schemas import AnomalyFlag

GLYPH_SQUARE = "\u25a0"  # ■

# Matches ■ directly before a numeric currency token (optionally with decimal and L/K/M suffix)
# Only matches when ■ is NOT glued inside an alphanumeric identifier.
_RUPEE_SQUARE_RE = re.compile(
    r"(?<![A-Za-z0-9])\u25a0(?=\d[\d,]*(?:\.\d+)?(?:[LkKmM]\b|\b|\s|[\),.\-+;:/]|$))"
)

# Malformed Indian-style comma currency like ₹1,00,0 or ₹5,00,0 (1-2 digits, comma, 2 digits, comma, 1 digit)
_MALFORMED_INR_RE = re.compile(r"(?:₹|\u25a0)\d{1,2},\d{2},\d(?!\d)")

# Embedded Markdown artifacts verified in the supplied PDFs
_MD_TOC_LINK_RE = re.compile(r"\[([^\]]+)\]\(#[^)]+\)")
_MD_BOLD_RE = re.compile(r"\*\*([^*]+)\*\*")
_MD_BACKTICK_RE = re.compile(r"`([^`]+)`")

# Currency context hints used if someone calls normalize_currency_symbols on raw text
_CURRENCY_CONTEXT_RE = re.compile(
    r"(?:rs\.?|inr|deposit|amount|fee|charge|limit|balance|income|salary|"
    r"spend|min|max|minimum|maximum|penalty|compensat(?:e|es|ed|ing|ion)|refund|above|below|"
    r"upto|up to|exceeds?|starts? at|from|cost|worth|cap|threshold|value|loan|"
    r"credit|debit|emi|gst|tds|cashback|withdrawal|stamp duty|bounce|mad|"
    r"sip|gold|prepay|foreclos|liability|free|waiv|payable|\||-|–|<|>|<=|>=|\()",
    re.IGNORECASE,
)


@dataclass
class CleanResult:
    """Cleaned text plus exact audit counts and anomaly flags."""

    text: str
    normalized_rupee_count: int = 0
    remaining_square_count: int = 0
    markdown_artifacts_removed: int = 0
    anomalies: list[AnomalyFlag] = field(default_factory=list)


def normalize_currency_symbols(text: str) -> tuple[str, int]:
    """Replace `■` with `₹` strictly when immediately before a numeric amount in currency context."""
    count = 0

    def _replace(match: re.Match[str]) -> str:
        nonlocal count
        start = match.start()
        window_before = text[max(0, start - 60) : start]
        window_after = text[match.end() : min(len(text), match.end() + 25)]
        # Accept if immediate currency-shaped number (comma, L/K/M suffix, or supported context word)
        has_currency_shape = bool(
            re.match(r"^\d{1,3}(?:,\d{2,3})+|^\d+(?:\.\d+)?[LkKmM]\b", window_after)
        )
        has_context = bool(
            _CURRENCY_CONTEXT_RE.search(window_before)
            or _CURRENCY_CONTEXT_RE.search(window_after)
        )
        if has_currency_shape or has_context or start == 0 or text[start - 1] in (" ", "\n", "|", "("):
            # Guard against standalone non-currency symbols like "Item ■1" when no currency cue exists
            if not has_currency_shape and not has_context:
                return match.group(0)
            count += 1
            return "₹"
        return match.group(0)

    normalized = _RUPEE_SQUARE_RE.sub(_replace, text)
    return normalized, count


def strip_markdown_artifacts(text: str) -> tuple[str, int]:
    """Remove leaked Markdown links, bold markers, and backticks without altering underlying values."""
    removed = 0

    def _count_and_unwrap(pattern: re.Pattern[str], s: str) -> str:
        nonlocal removed
        s, n = pattern.subn(r"\1", s)
        removed += n
        return s

    out = _count_and_unwrap(_MD_TOC_LINK_RE, text)
    out = _count_and_unwrap(_MD_BOLD_RE, out)
    out = _count_and_unwrap(_MD_BACKTICK_RE, out)
    return out, removed


def detect_anomalies(text: str, source: str, page: int) -> list[AnomalyFlag]:
    """Detect malformed currency strings and leftover unnormalized glyphs without altering them."""
    flags: list[AnomalyFlag] = []
    seen: set[tuple[str, str]] = set()

    for m in _MALFORMED_INR_RE.finditer(text):
        val = m.group(0)
        key = ("malformed_currency_format", val)
        if key not in seen:
            seen.add(key)
            flags.append(
                AnomalyFlag(
                    code="malformed_currency_format",
                    source=source,
                    page=page,
                    value=val,
                    description=(
                        f"Malformed Indian comma formatting '{val}' preserved verbatim; "
                        "do not guess intended amount."
                    ),
                )
            )

    for m in re.finditer(r".{0,6}\u25a0.{0,12}", text):
        snippet = m.group(0).replace("\n", " ").strip()
        key = ("unnormalized_glyph", snippet)
        if key not in seen:
            seen.add(key)
            flags.append(
                AnomalyFlag(
                    code="unnormalized_glyph",
                    source=source,
                    page=page,
                    value=snippet,
                    description="Residual '■' glyph could not be confidently normalized as ₹.",
                )
            )

    return flags


def clean_text(text: str, source: str = "", page: int = 0) -> CleanResult:
    """Clean extracted text conservatively while preserving all numeric/policy facts."""
    # Normalize CRLF/CR and stray spaces per line, preserve table pipes and paragraph breaks
    working = text.replace("\r\n", "\n").replace("\r", "\n")
    working, md_removed = strip_markdown_artifacts(working)
    working, rupee_count = normalize_currency_symbols(working)

    # Collapse excessive blank lines (3+ -> 2) and trailing spaces
    lines = [re.sub(r"[ \t]+$", "", ln) for ln in working.splitlines()]
    working = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()

    anomalies = detect_anomalies(working, source=source, page=page)
    remaining_sq = working.count(GLYPH_SQUARE)

    return CleanResult(
        text=working,
        normalized_rupee_count=rupee_count,
        remaining_square_count=remaining_sq,
        markdown_artifacts_removed=md_removed,
        anomalies=anomalies,
    )
