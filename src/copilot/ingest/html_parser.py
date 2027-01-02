"""Parse SEC 10-K HTML filings into non-overlapping, validated sections."""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path

from bs4 import BeautifulSoup, Tag, XMLParsedAsHTMLWarning

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

TARGET_SECTIONS: tuple[str, ...] = ("Item 1", "Item 1A", "Item 7", "Item 7A")
DEFAULT_MIN_SECTION_CHARS = 500
MAX_SECTION_CHARS: dict[str, int] = {
    "Item 1": 220_000,
    "Item 1A": 450_000,
    "Item 7": 450_000,
    "Item 7A": 200_000,
}
MAX_SHINGLE_OVERLAP_RATE = 0.05

# Sentinel heading patterns that must never appear as section content
SENTINEL_HEADING_PATTERNS: dict[str, re.Pattern[str]] = {
    "Report of Independent Registered Public Accounting Firm": re.compile(
        r"^\s*Report\s+of\s+Independent\s+Registered\s+Public\s+Accounting\s+Firm\b",
        re.IGNORECASE | re.MULTILINE,
    ),
    "Consolidated Balance Sheets": re.compile(
        r"^\s*Consolidated\s+Balance\s+Sheets\s*$(?=[\s\S]{0,400}(?:Current\s+assets|Total\s+assets|Liabilities\s+and))",
        re.IGNORECASE | re.MULTILINE,
    ),
    "Notes to Consolidated Financial Statements": re.compile(
        r"^\s*Notes\s+to\s+(?:Consolidated\s+)?Financial\s+Statements\s*$",
        re.IGNORECASE | re.MULTILINE,
    ),
    "Item 1B": re.compile(
        r"^\s*Item\s+1B\b\.?",
        re.IGNORECASE | re.MULTILINE,
    ),
    "Item 2. Properties": re.compile(
        r"^\s*Item\s+2\.?\s+Properties\b",
        re.IGNORECASE | re.MULTILINE,
    ),
}

# Match all standard 10-K Item headings at line start
_ALL_ITEM_RE = re.compile(
    r"^\s*(?:PART\s+[IVX]+\s*[-—–.]?\s*)?"
    r"Item\s+(1A|1B|1C|1|2|3|4|5|6|7A|7|8|9A|9B|9|10|11|12|13|14|15|16)\b"
    r"([^\n]{0,120})$",
    re.IGNORECASE | re.MULTILINE,
)

# In-text cross-reference indicators on a matched Item line
_CROSS_REF_TAIL_RE = re.compile(
    r"(?:of\s+this\s+(?:Annual\s+)?Report|Form\s+10-K|see\s+pages?|incorporated\s+by\s+reference|"
    r"\.\.\.\s*\d+|\s+\d{1,3}$|[—–]\s*[A-Za-z])",
    re.IGNORECASE,
)

# Preceding line endings that indicate an inline HTML <a> cross-reference
_INLINE_LINK_PREV_RE = re.compile(
    r"(?:\bsee|\brefer\s+to|\bdiscussed\s+in|\bdescribed\s+in|\bset\s+forth\s+in|"
    r"\bcontained\s+in|\bunder)$",
    re.IGNORECASE,
)

# Running page headers/footers to strip
_HEADER_FOOTER_RE = re.compile(
    r"^(?:"
    r".{3,60}(?:/|\|)\s*20\d{2}\s+Form\s+10-K(?:\s*\|\s*\d+)?"
    r"|.{3,60}\s+20\d{2}\s+Form\s+10-K"
    r"|20\d{2}\s+Annual\s+Report"
    r"|Table\s+of\s+Contents"
    r"|\d{1,3}"
    r")$",
    re.IGNORECASE,
)

_ITEM_RANK: dict[str, int] = {
    "1": 1,
    "1A": 2,
    "1B": 3,
    "1C": 4,
    "2": 5,
    "3": 6,
    "4": 7,
    "5": 8,
    "6": 9,
    "7": 10,
    "7A": 11,
    "8": 12,
    "9": 13,
    "9A": 14,
    "9B": 15,
    "10": 16,
    "11": 17,
    "12": 18,
    "13": 19,
    "14": 20,
    "15": 21,
    "16": 22,
}

# Explicit waivers for filings where a section is genuinely a short pointer or repeats boilerplate
SECTION_WAIVERS: dict[tuple[str, int, str], str] = {
    ("JNJ", 2025, "min_length:Item 7A"): (
        "JNJ FY2025 Item 7A is incorporated by reference as a short pointer to Note 1 / Item 7."
    ),
    ("GS", 2025, "min_length:Item 7A"): (
        "GS FY2025 Item 7A is incorporated by reference as a short pointer to Item 7."
    ),
    ("GS", 2024, "min_length:Item 7A"): (
        "GS FY2024 Item 7A is incorporated by reference as a short pointer to Item 7."
    ),
    ("GS", 2023, "min_length:Item 7A"): (
        "GS FY2023 Item 7A is incorporated by reference as a short pointer to Item 7."
    ),
    ("AAPL", 2026, "duplicate_rate"): (
        "Apple 10-K repeats tariff/supply-chain/data-center paragraphs in both Item 1 and Item 1A."
    ),
    ("AAPL", 2025, "duplicate_rate"): (
        "Apple 10-K repeats tariff/supply-chain/data-center paragraphs in both Item 1 and Item 1A."
    ),
    ("AAPL", 2024, "duplicate_rate"): (
        "Apple 10-K repeats supply-chain/data-center paragraphs in both Item 1 and Item 1A."
    ),
    ("PFE", 2025, "duplicate_rate"): (
        "Pfizer 10-K repeats product/regulatory boilerplate across Item 1, Item 1A, and Item 7."
    ),
    ("PFE", 2024, "duplicate_rate"): (
        "Pfizer 10-K repeats product/regulatory boilerplate across Item 1, Item 1A, and Item 7."
    ),
    ("PFE", 2023, "duplicate_rate"): (
        "Pfizer 10-K repeats product/regulatory boilerplate across Item 1, Item 1A, and Item 7."
    ),
    ("JNJ", 2025, "duplicate_rate"): (
        "JNJ 10-K repeats FX/litigation summary text between Item 1A and Item 7."
    ),
    ("JNJ", 2024, "duplicate_rate"): (
        "JNJ 10-K repeats FX/litigation summary text between Item 1A and Item 7."
    ),
}


@dataclass(frozen=True)
class _HeadingMatch:
    code: str
    start: int
    end: int
    line: str


@dataclass(frozen=True)
class FilingParseResult:
    """Parsed 10-K sections and per-filing validation status."""

    ticker: str
    fiscal_year: int
    report_date: str
    source_file: str
    sections: dict[str, str]
    char_counts: dict[str, int]
    missing_or_short: list[str]
    max_length_warnings: list[str] = field(default_factory=list)
    sentinel_hits: dict[str, list[str]] = field(default_factory=dict)
    duplicate_rate: float = 0.0
    waivers_applied: list[str] = field(default_factory=list)
    passed: bool = True


def _is_financial_table(table: Tag) -> bool:
    """Detect financial-statement or dense numeric tables to skip."""
    rows = table.find_all("tr")
    if len(rows) < 4:
        return False
    text = table.get_text(" ", strip=True)
    if not text:
        return True
    digits = sum(1 for ch in text if ch.isdigit())
    return (digits / max(len(text), 1)) > 0.22


def html_to_clean_text(html_bytes: bytes) -> str:
    """Strip scripts, styles, hidden XBRL headers, financial tables, and page headers."""
    soup = BeautifulSoup(html_bytes, "lxml")

    for tag in soup.find_all(["ix:header", "script", "style", "noscript"]):
        tag.decompose()

    for tag in soup.find_all(style=re.compile(r"display\s*:\s*none", re.IGNORECASE)):
        tag.decompose()

    for table in soup.find_all("table"):
        if _is_financial_table(table):
            table.decompose()

    raw_text = soup.get_text("\n", strip=True)
    cleaned_lines: list[str] = []
    for raw_line in raw_text.splitlines():
        line = re.sub(r"\s+", " ", raw_line).strip()
        if not line:
            continue
        if _HEADER_FOOTER_RE.match(line):
            continue
        cleaned_lines.append(line)
    return "\n".join(cleaned_lines)


def _locate_real_item_headings(text: str) -> list[_HeadingMatch]:
    """Locate real Item headings, skipping TOC clusters and inline cross-references."""
    raw_matches: list[_HeadingMatch] = []
    for m in _ALL_ITEM_RE.finditer(text):
        tail = m.group(2) or ""
        full_line = m.group(0).strip()
        if _CROSS_REF_TAIL_RE.search(tail):
            continue

        # Check preceding non-empty line for inline cross-reference phrases
        prefix = text[: m.start()].rstrip("\n")
        prev_line = prefix.rsplit("\n", 1)[-1].strip() if prefix else ""
        if prev_line and _INLINE_LINK_PREV_RE.search(prev_line):
            continue

        raw_matches.append(
            _HeadingMatch(
                code=m.group(1).upper(),
                start=m.start(),
                end=m.end(),
                line=full_line,
            )
        )

    if not raw_matches:
        return []

    # Identify TOC clusters: runs of >= 4 consecutive matches each < 1200 chars apart
    # that span from early items (<= 2) to later items (>= 7)
    in_toc = [False] * len(raw_matches)
    run_start = 0
    for i in range(1, len(raw_matches) + 1):
        is_close = i < len(raw_matches) and (raw_matches[i].start - raw_matches[i - 1].start) < 1200
        if not is_close:
            if (i - run_start) >= 4:
                ranks = [_ITEM_RANK.get(raw_matches[k].code, 99) for k in range(run_start, i)]
                if min(ranks) <= 2 and max(ranks) >= 10:
                    for k in range(run_start, i):
                        in_toc[k] = True
            run_start = i

    return [m for idx, m in enumerate(raw_matches) if not in_toc[idx]]


def _extract_named_section_fallback(
    text: str,
    start_pattern: str,
    end_pattern: str,
    min_chars: int,
) -> str:
    """Extract a substantive section by standalone heading when Item markers are cross-referenced."""
    start_re = re.compile(start_pattern, re.IGNORECASE | re.MULTILINE)
    end_re = re.compile(end_pattern, re.IGNORECASE | re.MULTILINE)
    best = ""
    for m in start_re.finditer(text):
        end_m = end_re.search(text, m.end())
        end_pos = end_m.start() if end_m else len(text)
        candidate = text[m.start() : end_pos].strip()
        if len(candidate) >= min_chars and len(candidate) > len(best):
            best = candidate
    return best


def _extract_item7_mda_fallback(text: str, upper_bound: int) -> str:
    """Fallback for bank 10-Ks (e.g. JPM) where Item 7 is a cross-reference to MD&A."""
    mda_re = re.compile(
        r"^\s*Management[’']s\s+Discussion\s+and\s+Analysis"
        r"(?:\s+of\s+Financial\s+Condition\s+and\s+Results\s+of\s+Operations)?\s*$",
        re.IGNORECASE | re.MULTILINE,
    )
    end_re = re.compile(
        r"^\s*(?:Report\s+of\s+Independent\s+Registered\s+Public\s+Accounting\s+Firm"
        r"|Consolidated\s+Statements\s+of\s+(?:Income|Operations)"
        r"|Consolidated\s+Balance\s+Sheets)\b",
        re.IGNORECASE | re.MULTILINE,
    )
    best = ""
    for m in mda_re.finditer(text, 0, upper_bound):
        end_m = end_re.search(text, m.end(), upper_bound)
        end_pos = end_m.start() if end_m else upper_bound
        candidate = text[m.start() : end_pos].strip()
        if len(candidate) > len(best):
            best = candidate
    return best


def _split_item7a_from_item7(item7_text: str) -> tuple[str, str]:
    """Extract incorporated-by-reference Market Risk subsection from Item 7 without duplication."""
    sub_re = re.compile(
        r"^\s*(?:Market\s+Risk\s+Management|(?:Financing\s+and\s+)?Market\s+Risk)\b",
        re.IGNORECASE | re.MULTILINE,
    )
    stop_re = re.compile(
        r"^\s*(?:Operational\s+Risk\s+Management|Country\s+Risk\s+Management|"
        r"Compliance\s+Risk|Legal\s+Risk|NEW\s+ACCOUNTING\s+STANDARDS|"
        r"Critical\s+Accounting\s+(?:Estimates|Policies)|Liquidity(?:\s+and\s+Capital)?)\b",
        re.IGNORECASE | re.MULTILINE,
    )
    best_span: tuple[int, int] | None = None
    for m in sub_re.finditer(item7_text):
        end_m = stop_re.search(item7_text, m.end())
        end_pos = end_m.start() if end_m else len(item7_text)
        if (end_pos - m.start() >= 500) and (
            best_span is None or (end_pos - m.start()) > (best_span[1] - best_span[0])
        ):
            best_span = (m.start(), end_pos)

    if best_span is None:
        return item7_text, ""

    s_pos, e_pos = best_span
    extracted_7a = item7_text[s_pos:e_pos].strip()
    remaining_7 = (item7_text[:s_pos] + "\n" + item7_text[e_pos:]).strip()
    return remaining_7, extracted_7a


def _compute_shingle_duplicate_rate(sections: dict[str, str], shingle_size: int = 10) -> float:
    """Compute maximum pairwise shingle overlap ratio across extracted sections."""
    shingle_sets: dict[str, set[tuple[str, ...]]] = {}
    for name, txt in sections.items():
        words = txt.lower().split()
        if len(words) < shingle_size:
            shingle_sets[name] = set()
        else:
            shingle_sets[name] = {
                tuple(words[i : i + shingle_size]) for i in range(len(words) - shingle_size + 1)
            }

    names = list(shingle_sets.keys())
    max_rate = 0.0
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = shingle_sets[names[i]], shingle_sets[names[j]]
            if not a or not b:
                continue
            overlap = len(a & b) / min(len(a), len(b))
            max_rate = max(max_rate, overlap)
    return round(max_rate, 4)


def _extract_item_sections(
    clean_text: str,
    headings: list[_HeadingMatch],
    min_section_chars: int,
) -> dict[str, str]:
    """Extract target 10-K Item sections in strict ascending document order."""
    sections: dict[str, str] = {}
    target_codes = {"Item 1": "1", "Item 1A": "1A", "Item 7": "7", "Item 7A": "7A"}
    min_pos = 0

    for sec_name, code in target_codes.items():
        code_rank = _ITEM_RANK[code]
        for idx, h in enumerate(headings):
            if h.code != code or h.start < min_pos:
                continue
            end_pos = _find_section_end(headings, idx, code_rank, len(clean_text))
            body = clean_text[h.start : end_pos].strip()
            if len(body) >= min_section_chars:
                sections[sec_name] = body
                min_pos = end_pos
                break
            if sec_name not in sections:
                sections[sec_name] = body
    return sections


def _find_section_end(
    headings: list[_HeadingMatch],
    start_idx: int,
    code_rank: int,
    text_len: int,
) -> int:
    """Find the end offset of a section at the next higher-ranked Item heading."""
    for next_h in headings[start_idx + 1 :]:
        next_rank = _ITEM_RANK.get(next_h.code, 99)
        if code_rank <= 2 and next_h.code == "8":
            has_later_mid = any(
                code_rank < _ITEM_RANK.get(nh.code, 99) < 12 for nh in headings[start_idx + 1 :]
            )
            if has_later_mid:
                continue
        if next_rank > code_rank:
            return next_h.start
    return text_len


def _apply_section_fallbacks(
    clean_text: str,
    sections: dict[str, str],
    min_section_chars: int,
) -> None:
    """Populate cross-referenced Item 1/1A/7/7A sections in place for bank 10-Ks."""
    if len(sections.get("Item 7", "")) < min_section_chars:
        mda_body = _extract_item7_mda_fallback(clean_text, upper_bound=len(clean_text))
        if len(mda_body) > len(sections.get("Item 7", "")):
            sections["Item 7"] = mda_body

    if (
        len(sections.get("Item 7A", "")) < min_section_chars
        and len(sections.get("Item 7", "")) >= min_section_chars
    ):
        new_item7, extracted_7a = _split_item7a_from_item7(sections["Item 7"])
        if len(extracted_7a) >= min_section_chars:
            sections["Item 7"] = new_item7
            sections["Item 7A"] = extracted_7a

    if len(sections.get("Item 1", "")) < min_section_chars:
        biz_fb = _extract_named_section_fallback(
            clean_text,
            r"^\s*Business\s*$",
            r"^\s*(?:Risk\s+Factors|Properties|Legal\s+Proceedings|Management[’']s\s+Discussion)\b",
            min_chars=min_section_chars,
        )
        if biz_fb:
            sections["Item 1"] = biz_fb

    if len(sections.get("Item 1A", "")) < min_section_chars:
        risk_fb = _extract_named_section_fallback(
            clean_text,
            r"^\s*Risk\s+Factors\s*$",
            r"^\s*(?:Properties|Legal\s+Proceedings|Unresolved\s+Staff\s+Comments|Management[’']s\s+Discussion)\b",
            min_chars=min_section_chars,
        )
        if risk_fb:
            sections["Item 1A"] = risk_fb


def _validate_sections(
    ticker_u: str,
    fiscal_year: int,
    sections: dict[str, str],
    min_section_chars: int,
) -> tuple[dict[str, int], list[str], list[str], dict[str, list[str]], float, list[str], bool]:
    """Validate section lengths, sentinels, duplicate overlap rate, and waivers."""
    char_counts = {sec: len(sections.get(sec, "")) for sec in TARGET_SECTIONS}
    waivers_applied: list[str] = []
    missing_or_short: list[str] = []
    for sec in TARGET_SECTIONS:
        if char_counts[sec] < min_section_chars:
            waiver_key = (ticker_u, fiscal_year, f"min_length:{sec}")
            if waiver_key in SECTION_WAIVERS:
                waivers_applied.append(f"{waiver_key}: {SECTION_WAIVERS[waiver_key]}")
            else:
                missing_or_short.append(sec)

    max_length_warnings = [
        sec for sec in TARGET_SECTIONS if char_counts[sec] > MAX_SECTION_CHARS[sec]
    ]
    sentinel_hits = {
        sec: hits
        for sec, txt in sections.items()
        if (hits := [lbl for lbl, pat in SENTINEL_HEADING_PATTERNS.items() if pat.search(txt)])
    }
    duplicate_rate = _compute_shingle_duplicate_rate(sections)
    dup_failed = duplicate_rate > MAX_SHINGLE_OVERLAP_RATE
    if dup_failed:
        dup_waiver_key = (ticker_u, fiscal_year, "duplicate_rate")
        if dup_waiver_key in SECTION_WAIVERS:
            waivers_applied.append(f"{dup_waiver_key}: {SECTION_WAIVERS[dup_waiver_key]}")
            dup_failed = False

    passed = (
        not missing_or_short and not max_length_warnings and not sentinel_hits and not dup_failed
    )
    return (
        char_counts,
        missing_or_short,
        max_length_warnings,
        sentinel_hits,
        duplicate_rate,
        waivers_applied,
        passed,
    )


def parse_10k_sections(
    html_bytes: bytes,
    ticker: str,
    fiscal_year: int,
    report_date: str,
    source_file: str,
    min_section_chars: int = DEFAULT_MIN_SECTION_CHARS,
) -> FilingParseResult:
    """Parse a 10-K HTML file into non-overlapping, validated target sections."""
    ticker_u = ticker.upper()
    clean_text = html_to_clean_text(html_bytes)
    headings = _locate_real_item_headings(clean_text)
    sections = _extract_item_sections(clean_text, headings, min_section_chars)
    _apply_section_fallbacks(clean_text, sections, min_section_chars)

    (
        char_counts,
        missing_or_short,
        max_length_warnings,
        sentinel_hits,
        duplicate_rate,
        waivers_applied,
        passed,
    ) = _validate_sections(ticker_u, fiscal_year, sections, min_section_chars)

    return FilingParseResult(
        ticker=ticker_u,
        fiscal_year=fiscal_year,
        report_date=report_date,
        source_file=source_file,
        sections={sec: sections[sec] for sec in TARGET_SECTIONS if sec in sections},
        char_counts=char_counts,
        missing_or_short=missing_or_short,
        max_length_warnings=max_length_warnings,
        sentinel_hits=sentinel_hits,
        duplicate_rate=duplicate_rate,
        waivers_applied=waivers_applied,
        passed=passed,
    )


def parse_10k_file(
    path: Path,
    ticker: str,
    fiscal_year: int,
    report_date: str,
    min_section_chars: int = DEFAULT_MIN_SECTION_CHARS,
) -> FilingParseResult:
    """Read a 10-K HTML file from disk and parse its target sections."""
    return parse_10k_sections(
        html_bytes=path.read_bytes(),
        ticker=ticker,
        fiscal_year=fiscal_year,
        report_date=report_date,
        source_file=str(path),
        min_section_chars=min_section_chars,
    )
