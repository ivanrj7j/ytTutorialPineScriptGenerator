"""Portable PDF export utilities supporting English and Malayalam via bundled Noto fonts."""

from __future__ import annotations

import re
from pathlib import Path

from fpdf import FPDF

FONTS_DIR = Path(__file__).resolve().parent.parent / "static" / "fonts"
NOTO_REGULAR = FONTS_DIR / "NotoSans-Regular.ttf"
NOTO_BOLD = FONTS_DIR / "NotoSans-Bold.ttf"
NOTO_ML_REGULAR = FONTS_DIR / "NotoSansMalayalam-Regular.ttf"
NOTO_ML_BOLD = FONTS_DIR / "NotoSansMalayalam-Bold.ttf"

_ASCII_REPLACEMENTS = {
    "—": "--",
    "–": "-",
    "→": "->",
    "←": "<-",
    "↔": "<->",
    "•": "-",
    "“": '"',
    "”": '"',
    "‘": "'",
    "’": "'",
    "…": "...",
    "\u00a0": " ",
}

_HEADING_RE = re.compile(r"^(#{1,4})\s+(.*)$")
_UL_RE = re.compile(r"^[-*+]\s+(.*)$")
_OL_RE = re.compile(r"^(\d+[.)])\s+(.*)$")
_QUOTE_RE = re.compile(r"^>\s?(.*)$")


def _safe_latin1(text: str) -> str:
    """Normalize punctuation and clamp to Latin-1 when bundled TTF fonts are unavailable."""
    out = text
    for src, dst in _ASCII_REPLACEMENTS.items():
        out = out.replace(src, dst)
    return out.encode("latin-1", errors="replace").decode("latin-1")


def _prepare_inline(text: str, unicode_ready: bool) -> str:
    """Strip inline backticks cleanly and normalize text if using built-in PDF fonts."""
    cleaned = text.replace("`", "")
    return cleaned if unicode_ready else _safe_latin1(cleaned)


def _write_markdown_cell(pdf: FPDF, width: float, height: float, text: str) -> None:
    """Write a multi_cell with bold markdown support, falling back safely on unclosed tags."""
    try:
        pdf.multi_cell(width, height, text, markdown=True)
    except Exception:
        pdf.multi_cell(width, height, text.replace("**", ""), markdown=False)


def _configure_fonts(pdf: FPDF) -> tuple[str, bool]:
    """Register bundled portable Noto fonts when available; return ``(body_font, unicode_ready)``."""
    if NOTO_REGULAR.exists() and NOTO_BOLD.exists():
        pdf.add_font("NotoSans", "", str(NOTO_REGULAR))
        pdf.add_font("NotoSans", "B", str(NOTO_BOLD))
        if NOTO_ML_REGULAR.exists() and NOTO_ML_BOLD.exists():
            pdf.add_font("NotoMalayalam", "", str(NOTO_ML_REGULAR))
            pdf.add_font("NotoMalayalam", "B", str(NOTO_ML_BOLD))
            pdf.set_text_shaping(use_shaping_engine=True)
            pdf.set_fallback_fonts(["NotoMalayalam"])
        return "NotoSans", True
    return "Helvetica", False


def markdown_to_pdf_bytes(
    markdown_text: str,
    title: str = "Pine Script User Guide",
    subtitle: str = "",
) -> bytes:
    """Render a Markdown user guide (English, Malayalam, or mixed) into PDF bytes."""
    content = (markdown_text or "").strip()
    if not content:
        raise ValueError("User guide content is empty.")

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    body_font, unicode_ready = _configure_fonts(pdf)
    pdf.add_page()
    usable_width = pdf.w - pdf.l_margin - pdf.r_margin

    # Header
    pdf.set_font(body_font, "B", 18)
    pdf.set_text_color(20, 30, 50)
    pdf.multi_cell(usable_width, 9, title if unicode_ready else _safe_latin1(title))
    if subtitle:
        pdf.set_font(body_font, "", 10)
        pdf.set_text_color(95, 105, 120)
        pdf.multi_cell(usable_width, 5.5, subtitle if unicode_ready else _safe_latin1(subtitle))
    pdf.ln(2)
    pdf.set_draw_color(200, 210, 225)
    pdf.line(pdf.l_margin, pdf.get_y(), pdf.w - pdf.r_margin, pdf.get_y())
    pdf.ln(5)

    in_code_block = False
    code_lines: list[str] = []

    for raw_line in content.splitlines():
        stripped = raw_line.strip()

        if stripped.startswith("```"):
            if not in_code_block:
                in_code_block = True
                code_lines = []
            else:
                in_code_block = False
                if code_lines:
                    code_text = "\n".join(code_lines)
                    pdf.set_fill_color(242, 245, 250)
                    pdf.set_text_color(30, 35, 45)
                    is_ascii = code_text.isascii()
                    pdf.set_font("Courier" if is_ascii else body_font, "", 9)
                    pdf.multi_cell(
                        usable_width,
                        5,
                        code_text if (unicode_ready or is_ascii) else _safe_latin1(code_text),
                        fill=True,
                    )
                    pdf.ln(3)
                code_lines = []
            continue

        if in_code_block:
            code_lines.append(raw_line)
            continue

        if not stripped:
            pdf.ln(2.5)
            continue

        heading_match = _HEADING_RE.match(stripped)
        if heading_match:
            level = len(heading_match.group(1))
            raw_heading = heading_match.group(2).replace("**", "").replace("`", "")
            heading_text = raw_heading if unicode_ready else _safe_latin1(raw_heading)
            sizes = {1: 15, 2: 13, 3: 11.5, 4: 10.5}
            pdf.ln(2)
            pdf.set_font(body_font, "B", sizes.get(level, 11))
            pdf.set_text_color(25, 65, 145)
            pdf.multi_cell(usable_width, 7, heading_text)
            pdf.ln(1)
            continue

        ul_match = _UL_RE.match(stripped)
        if ul_match:
            pdf.set_font(body_font, "", 10.5)
            pdf.set_text_color(30, 35, 42)
            pdf.set_x(pdf.l_margin + 4)
            _write_markdown_cell(
                pdf,
                usable_width - 4,
                6,
                f"- {_prepare_inline(ul_match.group(1), unicode_ready)}",
            )
            continue

        ol_match = _OL_RE.match(stripped)
        if ol_match:
            pdf.set_font(body_font, "", 10.5)
            pdf.set_text_color(30, 35, 42)
            pdf.set_x(pdf.l_margin + 4)
            _write_markdown_cell(
                pdf,
                usable_width - 4,
                6,
                f"{ol_match.group(1)} {_prepare_inline(ol_match.group(2), unicode_ready)}",
            )
            continue

        quote_match = _QUOTE_RE.match(stripped)
        if quote_match:
            pdf.set_font(body_font, "", 10.5)
            pdf.set_text_color(80, 90, 105)
            pdf.set_x(pdf.l_margin + 5)
            _write_markdown_cell(
                pdf,
                usable_width - 5,
                6,
                _prepare_inline(quote_match.group(1), unicode_ready),
            )
            continue

        pdf.set_font(body_font, "", 10.5)
        pdf.set_text_color(30, 35, 42)
        _write_markdown_cell(pdf, usable_width, 6, _prepare_inline(stripped, unicode_ready))

    return bytes(pdf.output())
