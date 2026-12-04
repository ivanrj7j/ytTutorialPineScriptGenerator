"""LangGraph 3-node pipeline for converting YouTube trading tutorials into Pine Script."""

from __future__ import annotations

import math
import os
import queue
import re
import threading
import time
from collections.abc import Callable, Iterator
from typing import Any, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph

from src.llm_factory import (
    get_clean_llm,
    get_ingestion_profile,
    get_llm,
    resolve_clean_target,
)
from src.transcript import fetch_transcript

_CODE_FENCE_RE = re.compile(r"^```(?:pinescript|pine|text)?\s*\n?(.*?)\n?```$", re.DOTALL)

NODE_ORDER: tuple[str, ...] = ("clean_transcript", "plan_steps", "generate_pinescript")
NODE_META: dict[str, dict[str, Any]] = {
    "clean_transcript": {
        "index": 1,
        "label": "Node 1/3: Clean Transcript",
        "description": "Filtering out filler & jargon and extracting trading logic",
        "start_pct": 20,
        "done_pct": 45,
    },
    "plan_steps": {
        "index": 2,
        "label": "Node 2/3: Plan Steps",
        "description": "Designing step-by-step Pine Script implementation blueprint",
        "start_pct": 50,
        "done_pct": 75,
    },
    "generate_pinescript": {
        "index": 3,
        "label": "Node 3/3: Generate Pine Script",
        "description": "Generating Pine Script v5 from the step-by-step plan",
        "start_pct": 78,
        "done_pct": 98,
    },
}


class PineScriptState(TypedDict):
    """Shared state passed through the 3-node LangGraph workflow."""

    video_url: str
    video_id: str
    provider: str
    model: str | None
    thinking_level: str | None
    plan_model: str | None
    plan_thinking_level: str | None
    code_model: str | None
    code_thinking_level: str | None
    script_type: str
    raw_transcript: str
    cleaned_transcript: str
    implementation_steps: str
    pine_script: str


def _resolve_chunk_config(
    provider: str | None = None,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> tuple[int, int, str, dict[str, int]]:
    """Determine split size and overlap from the cleaning model's static ingestion profile."""
    _, clean_model = resolve_clean_target(provider)
    profile = get_ingestion_profile(clean_model)

    env_size = os.getenv("TRANSCRIPT_CHUNK_SIZE")
    env_overlap = os.getenv("TRANSCRIPT_CHUNK_OVERLAP")

    size = (
        chunk_size
        if chunk_size is not None
        else (int(env_size) if env_size else profile["ideal_chunk_chars"])
    )
    overlap = (
        chunk_overlap
        if chunk_overlap is not None
        else (int(env_overlap) if env_overlap else profile["overlap_chars"])
    )
    if size <= 0:
        raise ValueError("chunk_size must be positive.")
    if overlap <= 0 or overlap >= size:
        raise ValueError("chunk_overlap must be > 0 and smaller than chunk_size to preserve context.")
    return size, overlap, clean_model, profile


def chunk_text(
    text: str,
    max_chars: int = 16000,
    overlap: int = 1600,
) -> list[str]:
    """Split large text into bounded overlapping chunks on word boundaries."""
    if max_chars <= 0:
        raise ValueError("max_chars must be positive.")
    if overlap <= 0 or overlap >= max_chars:
        raise ValueError("overlap must be > 0 and smaller than max_chars.")

    normalized = " ".join((text or "").split())
    if not normalized:
        return []
    if len(normalized) <= max_chars:
        return [normalized]

    chunks: list[str] = []
    start = 0
    total_len = len(normalized)

    while start < total_len:
        end = min(total_len, start + max_chars)
        if end < total_len:
            split_at = normalized.rfind(" ", start + max_chars // 2, end)
            if split_at > start:
                end = split_at

        piece = normalized[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= total_len:
            break
        start = max(start + 1, end - overlap)

    return chunks


def estimate_node_durations(
    transcript_chars: int,
    chunk_size: int = 16000,
) -> dict[str, float]:
    """Estimate per-node runtime in seconds based on transcript length and chunk count."""
    num_chunks = max(1, math.ceil(transcript_chars / max(1, chunk_size)))
    return {
        "clean_transcript": round(num_chunks * 3.0, 1),
        "plan_steps": round(5.0 + min(6.0, num_chunks * 0.8), 1),
        "generate_pinescript": 6.5,
    }


def estimate_remaining_seconds(
    node_estimates: dict[str, float],
    from_node_index: int,
    speed_factor: float = 1.0,
) -> int:
    """Estimate remaining seconds from a 1-based node index onward, adjusted by speed."""
    remaining = sum(
        node_estimates[name]
        for idx, name in enumerate(NODE_ORDER, start=1)
        if idx >= from_node_index
    )
    return max(1, round(remaining * speed_factor))


def _extract_text(response: Any) -> str:
    """Normalize a LangChain chat model response into a plain string."""
    content = getattr(response, "content", response)
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and "text" in block:
                parts.append(str(block["text"]))
        return "\n".join(parts).strip()
    return str(content).strip()


def _strip_code_fences(code: str) -> str:
    """Remove outer Markdown code fences if present."""
    match = _CODE_FENCE_RE.match(code.strip())
    return match.group(1).strip() if match else code.strip()


def _append_comment_section(
    comment_lines: list[str],
    title: str,
    body_text: str,
) -> None:
    """Append a titled ``//`` comment section to ``comment_lines``."""
    comment_lines.extend(
        [
            "// ============================================================================",
            f"// {title}",
            "// ============================================================================",
        ]
    )
    for line in body_text.splitlines():
        stripped = line.rstrip()
        comment_lines.append(f"// {stripped}" if stripped else "//")


def prepend_plan_comment(
    pine_script: str,
    plan: str,
    *,
    video_url: str = "",
    video_id: str = "",
    cleaned_transcript: str = "",
) -> str:
    """Programmatically prepend credit, cleaned transcript, and step plan as Pine Script comments."""
    clean_code = (pine_script or "").strip()
    clean_plan = (plan or "").strip()
    clean_notes = (cleaned_transcript or "").strip()
    clean_vid = (video_id or "").strip()
    clean_url = (video_url or "").strip()

    if not clean_plan and not clean_notes and not clean_vid and not clean_url:
        return clean_code

    lines = clean_code.splitlines()
    version_line = "//@version=5"
    body_lines = lines
    for idx, line in enumerate(lines):
        if line.strip().startswith("//@version="):
            version_line = line.strip()
            body_lines = lines[:idx] + lines[idx + 1 :]
            break

    while body_lines and not body_lines[0].strip():
        body_lines.pop(0)

    comment_lines = [version_line]

    if clean_vid or clean_url:
        credit_url = (
            clean_url
            if clean_url.startswith(("http://", "https://"))
            else f"https://www.youtube.com/watch?v={clean_vid or clean_url}"
        )
        credit_lines = [f"YouTube Video: {credit_url}"]
        if clean_vid:
            credit_lines.append(f"Video ID: {clean_vid}")
        _append_comment_section(comment_lines, "Source / Credit", "\n".join(credit_lines))

    if clean_notes:
        _append_comment_section(comment_lines, "Cleaned Transcript", clean_notes)

    if clean_plan:
        _append_comment_section(comment_lines, "Step-by-Step Implementation Plan", clean_plan)

    comment_lines.append(
        "// ============================================================================"
    )

    body = "\n".join(body_lines).strip()
    return "\n".join(comment_lines) + (f"\n\n{body}" if body else "")


def _log_progress(message: str) -> None:
    """Print immediate pipeline progress to the terminal."""
    print(f"[Pipeline] {message}", flush=True)


def build_graph(
    llm: Any | None = None,
    clean_llm: Any | None = None,
    plan_llm: Any | None = None,
    code_llm: Any | None = None,
    on_node_start: Callable[[str], None] | None = None,
    on_node_progress: Callable[[str, int, int, str], None] | None = None,
    on_node_complete: Callable[[str], None] | None = None,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
    provider: str | None = None,
):
    """Build and compile the 3-node LangGraph pipeline with model-aware overlapping chunks."""
    resolved_chunk_size, resolved_overlap, _, _ = _resolve_chunk_config(
        provider=provider,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    def _resolve_clean_llm(state: PineScriptState):
        if clean_llm is not None:
            return clean_llm
        if llm is not None:
            return llm
        return get_clean_llm(provider=state.get("provider"))

    def _resolve_plan_llm(state: PineScriptState):
        if plan_llm is not None:
            return plan_llm
        if llm is not None:
            return llm
        return get_llm(
            provider=state.get("provider"),
            model=state.get("plan_model") or state.get("model"),
            thinking_level=(
                state.get("plan_thinking_level")
                if state.get("plan_thinking_level") is not None
                else state.get("thinking_level")
            ),
        )

    def _resolve_code_llm(state: PineScriptState):
        if code_llm is not None:
            return code_llm
        if llm is not None:
            return llm
        return get_llm(
            provider=state.get("provider"),
            model=state.get("code_model") or state.get("model"),
            thinking_level=(
                state.get("code_thinking_level")
                if state.get("code_thinking_level") is not None
                else state.get("thinking_level")
            ),
        )

    def clean_transcript(state: PineScriptState) -> dict[str, str]:
        """Node 1: Clean the raw transcript in overlapping chunks using the lowest-tier model."""
        if on_node_start:
            on_node_start("clean_transcript")

        model = _resolve_clean_llm(state)
        chunks = chunk_text(
            state["raw_transcript"],
            max_chars=resolved_chunk_size,
            overlap=resolved_overlap,
        )
        total_chunks = max(1, len(chunks))
        cleaned_parts: list[str] = []

        system_msg = SystemMessage(
            content=(
                "You are an expert quantitative trading analyst. "
                "Your job is to clean one overlapping chunk of a YouTube trading tutorial transcript. "
                "Remove intros, outros, subscribe reminders, sponsor reads, jokes, "
                "and repetitive filler. Preserve ALL technical trading details: "
                "indicators, exact parameter values, timeframes, entry/exit rules, "
                "stop-loss/take-profit rules, filters, and visual plotting cues. "
                "Return concise, structured bullet points of the relevant trading content, "
                "or respond with `NONE` if this chunk has no relevant trading details."
            )
        )

        for idx, chunk in enumerate(chunks, start=1):
            if on_node_progress:
                on_node_progress(
                    "clean_transcript",
                    idx,
                    total_chunks,
                    f"Cleaning transcript chunk {idx}/{total_chunks}...",
                )
            messages = [
                system_msg,
                HumanMessage(
                    content=(
                        f"Chunk {idx} of {total_chunks} from the raw YouTube transcript:\n\n"
                        f"{chunk}"
                    )
                ),
            ]
            part = _extract_text(model.invoke(messages))
            if part and part.strip().upper() != "NONE":
                prefix = f"[Part {idx}/{total_chunks}]\n" if total_chunks > 1 else ""
                cleaned_parts.append(f"{prefix}{part}")

        cleaned = "\n\n".join(cleaned_parts).strip() or "No trading logic extracted."
        if on_node_complete:
            on_node_complete("clean_transcript")
        return {"cleaned_transcript": cleaned}

    def plan_steps(state: PineScriptState) -> dict[str, str]:
        """Node 2: Design a complete step-by-step Pine Script blueprint from cleaned notes."""
        if on_node_start:
            on_node_start("plan_steps")
        model = _resolve_plan_llm(state)
        script_type = state.get("script_type", "auto")
        cleaned_input = state["cleaned_transcript"]

        # If cleaned notes exceed the planning model's ideal chunk size, condense with lowest-tier model first
        plan_profile = get_ingestion_profile(state.get("plan_model") or state.get("model"))
        if len(cleaned_input) > plan_profile["ideal_chunk_chars"]:
            helper_model = _resolve_clean_llm(state)
            condense_chunks = chunk_text(
                cleaned_input,
                max_chars=resolved_chunk_size,
                overlap=resolved_overlap,
            )
            condensed_parts: list[str] = []
            for idx, chunk in enumerate(condense_chunks, start=1):
                if on_node_progress:
                    on_node_progress(
                        "plan_steps",
                        idx,
                        len(condense_chunks),
                        f"Condensing cleaned notes chunk {idx}/{len(condense_chunks)}...",
                    )
                condensed_parts.append(
                    _extract_text(
                        helper_model.invoke(
                            [
                                SystemMessage(
                                    content=(
                                        "Merge and deduplicate overlapping trading rules while "
                                        "preserving every indicator name, numeric parameter, "
                                        "timeframe, and entry/exit condition."
                                    )
                                ),
                                HumanMessage(content=chunk),
                            ]
                        )
                    )
                )
            cleaned_input = "\n\n".join(condensed_parts)

        messages = [
            SystemMessage(
                content=(
                    "You are a senior TradingView Pine Script v5 architect. "
                    "Given a cleaned trading tutorial transcript, produce a comprehensive, "
                    "numbered step-by-step blueprint for implementing it in Pine Script v5. "
                    "Preserve ALL exact numeric parameters, indicator settings, timeframes, "
                    "and conditions because the code generator relies strictly on this plan. "
                    "Include:\n"
                    "1. Script type (indicator vs strategy) and overlay setting\n"
                    "2. User inputs (`input.int`, `input.float`, `input.source`, etc.) with exact defaults\n"
                    "3. Indicator calculations using `ta.*` functions\n"
                    "4. Entry, exit, and filter conditions\n"
                    "5. Risk management (stop loss / take profit) if mentioned\n"
                    "6. Plots, shapes, background colors, and alert conditions."
                )
            ),
            HumanMessage(
                content=(
                    f"Requested script type: {script_type}\n\n"
                    "Cleaned trading tutorial transcript:\n"
                    f"{cleaned_input}"
                )
            ),
        ]
        steps = _extract_text(model.invoke(messages))
        if on_node_complete:
            on_node_complete("plan_steps")
        return {"implementation_steps": steps}

    def generate_pinescript(state: PineScriptState) -> dict[str, str]:
        """Node 3: Generate Pine Script v5 directly from the step-by-step plan."""
        if on_node_start:
            on_node_start("generate_pinescript")
        model = _resolve_code_llm(state)
        script_type = state.get("script_type", "auto")

        messages = [
            SystemMessage(
                content=(
                    "You are an expert TradingView Pine Script v5 developer. "
                    "Generate complete, valid, ready-to-paste Pine Script v5 code "
                    "starting with `//@version=5`. "
                    "Follow the step-by-step implementation plan accurately. "
                    "Do NOT include or repeat the step-by-step plan as a header comment "
                    "(the application prepends the plan comment block programmatically). "
                    "Output ONLY valid Pine Script code with concise inline comments, "
                    "without surrounding prose or markdown fences."
                )
            ),
            HumanMessage(
                content=(
                    f"Requested script type: {script_type}\n\n"
                    "### Step-by-Step Implementation Plan\n"
                    f"{state['implementation_steps']}"
                )
            ),
        ]
        raw_code = _strip_code_fences(_extract_text(model.invoke(messages)))
        code = prepend_plan_comment(
            raw_code,
            state.get("implementation_steps", ""),
            video_url=state.get("video_url", ""),
            video_id=state.get("video_id", ""),
            cleaned_transcript=state.get("cleaned_transcript", ""),
        )
        if on_node_complete:
            on_node_complete("generate_pinescript")
        return {"pine_script": code}

    graph = StateGraph(PineScriptState)
    graph.add_node("clean_transcript", clean_transcript)
    graph.add_node("plan_steps", plan_steps)
    graph.add_node("generate_pinescript", generate_pinescript)

    graph.add_edge(START, "clean_transcript")
    graph.add_edge("clean_transcript", "plan_steps")
    graph.add_edge("plan_steps", "generate_pinescript")
    graph.add_edge("generate_pinescript", END)

    return graph.compile()


def iter_pipeline(
    video_url: str,
    provider: str = "gemini",
    script_type: str = "auto",
    model: str | None = None,
    thinking_level: str | None = None,
    plan_model: str | None = None,
    plan_thinking_level: str | None = None,
    code_model: str | None = None,
    code_thinking_level: str | None = None,
    llm: Any | None = None,
    clean_llm: Any | None = None,
    plan_llm: Any | None = None,
    code_llm: Any | None = None,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> Iterator[dict[str, Any]]:
    """Stream progress events and terminal logs while running the LangGraph pipeline."""
    pipeline_start = time.monotonic()
    resolved_chunk_size, resolved_overlap, clean_model_name, ingestion_profile = _resolve_chunk_config(
        provider=provider,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    _log_progress(f"(5%) Downloading transcript for {video_url}...")
    yield {
        "type": "progress",
        "stage": "downloading_transcript",
        "node": None,
        "node_index": 0,
        "total_nodes": len(NODE_ORDER),
        "progress_pct": 5,
        "message": "Downloading YouTube transcript...",
        "transcript_chars": None,
        "transcript_words": None,
        "eta_seconds": None,
    }

    video_id, raw_transcript = fetch_transcript(video_url)
    transcript_chars = len(raw_transcript)
    transcript_words = len(raw_transcript.split())
    total_chunks = len(
        chunk_text(raw_transcript, max_chars=resolved_chunk_size, overlap=resolved_overlap)
    )
    node_estimates = estimate_node_durations(transcript_chars, chunk_size=resolved_chunk_size)
    initial_eta = estimate_remaining_seconds(node_estimates, from_node_index=1)

    _log_progress(
        f"(15%) Transcript downloaded for {video_id}: "
        f"{transcript_words} words ({transcript_chars} chars, {total_chunks} chunk(s) @ "
        f"{resolved_chunk_size} chars / {resolved_overlap} overlap for {clean_model_name}) | "
        f"Estimated remaining: ~{initial_eta}s"
    )
    yield {
        "type": "progress",
        "stage": "transcript_downloaded",
        "node": None,
        "node_index": 0,
        "total_nodes": len(NODE_ORDER),
        "progress_pct": 15,
        "message": (
            f"Transcript downloaded ({transcript_words:,} words / {transcript_chars:,} chars, "
            f"{total_chunks} chunk{'s' if total_chunks != 1 else ''})"
        ),
        "video_id": video_id,
        "raw_transcript": raw_transcript,
        "transcript_chars": transcript_chars,
        "transcript_words": transcript_words,
        "total_chunks": total_chunks,
        "chunk_size": resolved_chunk_size,
        "chunk_overlap": resolved_overlap,
        "clean_model": clean_model_name,
        "ideal_chunk_tokens": ingestion_profile["ideal_chunk_tokens"],
        "eta_seconds": initial_eta,
        "node_estimates": node_estimates,
    }

    events: queue.Queue[dict[str, Any] | None] = queue.Queue()
    node_started_at: dict[str, float] = {}
    completed_actual = 0.0
    completed_estimated = 0.0
    speed_factor = 1.0

    def handle_node_start(node_name: str) -> None:
        meta = NODE_META[node_name]
        node_started_at[node_name] = time.monotonic()
        eta = estimate_remaining_seconds(
            node_estimates,
            from_node_index=meta["index"],
            speed_factor=speed_factor,
        )
        msg = f"Running {meta['label']}: {meta['description']}..."
        _log_progress(f"({meta['start_pct']}%) {msg} | Estimated remaining: ~{eta}s")
        events.put(
            {
                "type": "progress",
                "stage": node_name,
                "node": node_name,
                "node_index": meta["index"],
                "total_nodes": len(NODE_ORDER),
                "progress_pct": meta["start_pct"],
                "message": msg,
                "video_id": video_id,
                "transcript_chars": transcript_chars,
                "transcript_words": transcript_words,
                "eta_seconds": eta,
            }
        )

    def handle_node_progress(
        node_name: str,
        chunk_index: int,
        chunk_total: int,
        detail: str,
    ) -> None:
        meta = NODE_META[node_name]
        span = meta["done_pct"] - meta["start_pct"]
        pct = meta["start_pct"] + round(span * ((chunk_index - 1) / max(1, chunk_total)))
        elapsed_in_node = time.monotonic() - node_started_at.get(node_name, time.monotonic())
        remaining_this_node = max(
            1.0,
            node_estimates[node_name] * speed_factor * ((chunk_total - chunk_index + 1) / max(1, chunk_total))
            - elapsed_in_node * 0.1,
        )
        later_nodes = sum(
            node_estimates[name] * speed_factor
            for idx, name in enumerate(NODE_ORDER, start=1)
            if idx > meta["index"]
        )
        eta = max(1, round(remaining_this_node + later_nodes))
        msg = f"Running {meta['label']}: {detail}"
        _log_progress(f"({pct}%) {msg} | Estimated remaining: ~{eta}s")
        events.put(
            {
                "type": "progress",
                "stage": node_name,
                "node": node_name,
                "node_index": meta["index"],
                "total_nodes": len(NODE_ORDER),
                "chunk_index": chunk_index,
                "total_chunks": chunk_total,
                "progress_pct": pct,
                "message": msg,
                "video_id": video_id,
                "transcript_chars": transcript_chars,
                "transcript_words": transcript_words,
                "eta_seconds": eta,
            }
        )

    def handle_node_complete(node_name: str) -> None:
        nonlocal completed_actual, completed_estimated, speed_factor
        meta = NODE_META[node_name]
        elapsed = time.monotonic() - node_started_at.get(node_name, time.monotonic())
        completed_actual += elapsed
        completed_estimated += node_estimates[node_name]
        if completed_estimated > 0:
            speed_factor = min(2.0, max(0.5, completed_actual / completed_estimated))

        next_index = meta["index"] + 1
        eta = (
            estimate_remaining_seconds(
                node_estimates,
                from_node_index=next_index,
                speed_factor=speed_factor,
            )
            if next_index <= len(NODE_ORDER)
            else 0
        )
        msg = f"Completed {meta['label']} in {elapsed:.1f}s"
        _log_progress(f"({meta['done_pct']}%) {msg} | Estimated remaining: ~{eta}s")
        events.put(
            {
                "type": "progress",
                "stage": f"{node_name}_done",
                "node": node_name,
                "node_index": meta["index"],
                "total_nodes": len(NODE_ORDER),
                "progress_pct": meta["done_pct"],
                "message": msg,
                "video_id": video_id,
                "transcript_chars": transcript_chars,
                "transcript_words": transcript_words,
                "eta_seconds": eta,
            }
        )

    compiled = build_graph(
        llm=llm,
        clean_llm=clean_llm,
        plan_llm=plan_llm,
        code_llm=code_llm,
        on_node_start=handle_node_start,
        on_node_progress=handle_node_progress,
        on_node_complete=handle_node_complete,
        chunk_size=resolved_chunk_size,
        chunk_overlap=resolved_overlap,
        provider=provider,
    )
    initial_state: PineScriptState = {
        "video_url": video_url,
        "video_id": video_id,
        "provider": provider,
        "model": model,
        "thinking_level": thinking_level,
        "plan_model": plan_model,
        "plan_thinking_level": plan_thinking_level,
        "code_model": code_model,
        "code_thinking_level": code_thinking_level,
        "script_type": script_type,
        "raw_transcript": raw_transcript,
        "cleaned_transcript": "",
        "implementation_steps": "",
        "pine_script": "",
    }

    result_holder: dict[str, Any] = {}
    error_holder: list[BaseException] = []

    def _worker() -> None:
        try:
            result_holder["state"] = compiled.invoke(initial_state)
        except BaseException as exc:  # pragma: no cover - surfaced to caller
            error_holder.append(exc)
        finally:
            events.put(None)

    thread = threading.Thread(target=_worker, daemon=True)
    thread.start()

    while True:
        item = events.get()
        if item is None:
            break
        yield item

    thread.join()
    if error_holder:
        raise error_holder[0]

    total_elapsed = round(time.monotonic() - pipeline_start, 2)
    _log_progress(f"(100%) Finished generating Pine Script for {video_id} in {total_elapsed:.1f}s.")
    yield {
        "type": "complete",
        "stage": "complete",
        "node": None,
        "node_index": len(NODE_ORDER),
        "total_nodes": len(NODE_ORDER),
        "progress_pct": 100,
        "message": f"Pine Script generated in {total_elapsed:.1f}s",
        "video_id": video_id,
        "transcript_chars": transcript_chars,
        "transcript_words": transcript_words,
        "duration_seconds": total_elapsed,
        "eta_seconds": 0,
        "result": result_holder["state"],
    }


def run_pipeline(
    video_url: str,
    provider: str = "gemini",
    script_type: str = "auto",
    model: str | None = None,
    thinking_level: str | None = None,
    plan_model: str | None = None,
    plan_thinking_level: str | None = None,
    code_model: str | None = None,
    code_thinking_level: str | None = None,
    llm: Any | None = None,
    clean_llm: Any | None = None,
    plan_llm: Any | None = None,
    code_llm: Any | None = None,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> PineScriptState:
    """Fetch a YouTube transcript and run the 3-node LangGraph Pine Script pipeline."""
    final_state: PineScriptState | None = None
    for event in iter_pipeline(
        video_url=video_url,
        provider=provider,
        script_type=script_type,
        model=model,
        thinking_level=thinking_level,
        plan_model=plan_model,
        plan_thinking_level=plan_thinking_level,
        code_model=code_model,
        code_thinking_level=code_thinking_level,
        llm=llm,
        clean_llm=clean_llm,
        plan_llm=plan_llm,
        code_llm=code_llm,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    ):
        if event["type"] == "complete":
            final_state = event["result"]

    if final_state is None:  # pragma: no cover - defensive guard
        raise RuntimeError("Pipeline finished without producing a final state.")
    return final_state
