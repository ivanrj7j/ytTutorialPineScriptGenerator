"""Input, relevance, prompt-isolation, and Pine Script output guardrails."""

from __future__ import annotations

import os
import re

ALLOWED_SCRIPT_TYPES = {"auto", "indicator", "strategy"}
SUPPORTED_GUIDE_LANGUAGES: dict[str, str] = {
    "english": "English",
    "malayalam": "Malayalam",
}
MIN_TRANSCRIPT_CHARS = 25
MIN_TRANSCRIPT_WORDS = 5
DEFAULT_MAX_TRANSCRIPT_CHARS = 300_000

_TRADING_TERM_RE = re.compile(
    r"\b("
    r"trading|trade|trader|tradingview|pine\s*script|pinescript|backtest|backtesting|"
    r"indicator|strategy|oscillator|overlay|chart|charts|candle|candlestick|candlesticks|"
    r"timeframe|timeframes|price\s+action|support|resistance|trendline|trend|breakout|"
    r"pullback|retracement|reversal|crossover|crossunder|divergence|momentum|volatility|"
    r"volume|liquidity|order\s*block|fair\s*value\s*gap|fvg|bos|choch|pivot|pivots|"
    r"moving\s+average|ema|sma|wma|hma|vwap|rsi|macd|bollinger|atr|adx|stochastic|"
    r"ichimoku|supertrend|parabolic\s+sar|fibonacci|fib|donchian|keltner|cci|obv|"
    r"buy|sell|long|short|entry|exit|stop\s*loss|take\s*profit|trailing\s+stop|"
    r"risk\s*reward|drawdown|win\s*rate|profit\s*factor|scalp|scalping|swing\s+trading|"
    r"forex|crypto|bitcoin|btc|eth|stock|stocks|futures|options|nasdaq|s&p|spy|qqq|"
    r"pip|pips|tick|ticks|lot\s+size|position\s+size|alert|alerts|signal|signals|"
    r"bullish|bearish|overbought|oversold|squeeze|consolidation"
    r")\b",
    re.IGNORECASE,
)

_PINE_DECL_RE = re.compile(r"\b(?:indicator|strategy|library)\s*\(")
_SECRET_LEAK_RE = re.compile(
    r"(?:AIza[0-9A-Za-z_-]{20,}|sk-[A-Za-z0-9_-]{16,}|sk-ant-[A-Za-z0-9_-]{16,})"
)
_NON_PINE_HTML_OR_PY_RE = re.compile(
    r"(?:<html|<script\b|<!DOCTYPE\s+html|\bimport\s+(?:numpy|pandas|os|sys)\b|\bdef\s+main\s*\()",
    re.IGNORECASE,
)
_IRRELEVANT_OUTPUT_RE = re.compile(
    r"^(?:none|no\s+(?:relevant\s+)?trading\s+(?:logic|rules|details|content)\s+(?:found|extracted)\.?)$",
    re.IGNORECASE,
)


class GuardrailError(ValueError):
    """Base error raised when a pipeline guardrail rejects input or output."""


class IrrelevantVideoError(GuardrailError):
    """Raised when a YouTube video is not a trading or Pine Script tutorial."""


class TranscriptGuardrailError(GuardrailError):
    """Raised when a transcript fails size or quality checks."""


class PineScriptValidationError(GuardrailError):
    """Raised when generated Pine Script fails structural or safety checks."""


def validate_request_options(
    provider: str,
    script_type: str,
    supported_providers: set[str] | tuple[str, ...] | dict[str, object],
    guide_language: str = "english",
) -> None:
    """Validate provider, script_type, and guide_language before network or LLM work."""
    if provider not in supported_providers:
        supported = ", ".join(sorted(supported_providers))
        raise GuardrailError(f"Unsupported LLM provider {provider!r}. Choose from: {supported}.")
    if script_type not in ALLOWED_SCRIPT_TYPES:
        allowed = ", ".join(sorted(ALLOWED_SCRIPT_TYPES))
        raise GuardrailError(f"Unsupported script_type {script_type!r}. Choose from: {allowed}.")
    if guide_language not in SUPPORTED_GUIDE_LANGUAGES:
        allowed_langs = ", ".join(sorted(SUPPORTED_GUIDE_LANGUAGES))
        raise GuardrailError(
            f"Unsupported guide_language {guide_language!r}. Choose from: {allowed_langs}."
        )


def validate_transcript(raw_transcript: str) -> None:
    """Ensure the downloaded transcript is sized safely and trading-related."""
    text = (raw_transcript or "").strip()
    words = text.split()
    if len(text) < MIN_TRANSCRIPT_CHARS or len(words) < MIN_TRANSCRIPT_WORDS:
        raise TranscriptGuardrailError(
            "Transcript is too short or empty to extract a trading strategy or indicator."
        )

    max_chars = int(os.getenv("MAX_TRANSCRIPT_CHARS", DEFAULT_MAX_TRANSCRIPT_CHARS))
    if len(text) > max_chars:
        raise TranscriptGuardrailError(
            f"Transcript is too large ({len(text):,} chars; max allowed is {max_chars:,} chars). "
            "Please try a shorter tutorial video."
        )

    if not _TRADING_TERM_RE.search(text):
        raise IrrelevantVideoError(
            "This video does not appear to be relevant to trading, charting, or Pine Script "
            "(no trading indicators, chart setups, or strategy terminology were detected)."
        )


def wrap_untrusted_transcript(chunk: str) -> str:
    """Isolate untrusted YouTube caption text inside explicit XML data delimiters."""
    sanitized = (
        chunk.replace("<untrusted_transcript>", "[untrusted_transcript]")
        .replace("</untrusted_transcript>", "[/untrusted_transcript]")
    )
    return f"<untrusted_transcript>\n{sanitized}\n</untrusted_transcript>"


def validate_cleaned_transcript(cleaned_parts: list[str]) -> str:
    """Ensure Node 1 extracted actionable trading content; otherwise reject as irrelevant."""
    meaningful = [
        part.strip()
        for part in cleaned_parts
        if part and part.strip() and not _IRRELEVANT_OUTPUT_RE.match(part.strip())
    ]
    combined = "\n\n".join(meaningful).strip()
    if not combined or len(combined) < 20:
        raise IrrelevantVideoError(
            "This video is not relevant for Pine Script generation: no actionable trading "
            "indicators, rules, or charting logic were found in the transcript."
        )
    return combined


def _has_balanced_parens(code: str) -> bool:
    """Check whether parentheses are balanced outside Pine Script comments and strings."""
    depth = 0
    in_single = False
    in_double = False
    escaped = False
    in_comment = False

    for idx, ch in enumerate(code):
        if ch == "\n":
            in_comment = False
            escaped = False
            continue
        if in_comment:
            continue
        if escaped:
            escaped = False
            continue
        if ch == "\\" and (in_single or in_double):
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
            continue
        if ch == '"' and not in_single:
            in_double = not in_double
            continue
        if not in_single and not in_double:
            if ch == "/" and idx + 1 < len(code) and code[idx + 1] == "/":
                in_comment = True
                continue
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth < 0:
                    return False

    return depth == 0


def validate_pine_script(code: str) -> str:
    """Validate that generated Pine Script is non-empty, safe, and structurally valid."""
    cleaned = (code or "").strip()
    if not cleaned:
        raise PineScriptValidationError("Generated Pine Script output was empty.")

    if _SECRET_LEAK_RE.search(cleaned):
        raise PineScriptValidationError(
            "Generated output was blocked because it appeared to contain a sensitive API key."
        )

    if _NON_PINE_HTML_OR_PY_RE.search(cleaned):
        raise PineScriptValidationError(
            "Generated output does not look like valid Pine Script (unexpected HTML or Python code)."
        )

    if not _PINE_DECL_RE.search(cleaned):
        raise PineScriptValidationError(
            "Generated code is missing a valid Pine Script `indicator(...)`, `strategy(...)`, "
            "or `library(...)` declaration."
        )

    if not _has_balanced_parens(cleaned):
        raise PineScriptValidationError(
            "Generated Pine Script appears incomplete or malformed (unbalanced parentheses)."
        )

    return cleaned
