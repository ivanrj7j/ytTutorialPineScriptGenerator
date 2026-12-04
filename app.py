"""Flask web UI for the YouTube-to-Pine-Script LangGraph pipeline."""

from __future__ import annotations

import json
import os
import re
import traceback
from pathlib import Path

from dotenv import load_dotenv
from flask import Flask, Response, jsonify, render_template, request, stream_with_context

from src.db import (
    delete_generation,
    get_generation,
    init_db,
    list_generations,
    rename_generation,
    save_generation,
)
from src.graph import iter_pipeline, run_pipeline
from src.guardrails import SUPPORTED_GUIDE_LANGUAGES
from src.llm_factory import DEFAULT_GEMINI_CLEAN_MODEL, get_available_providers
from src.pdf_export import markdown_to_pdf_bytes

load_dotenv(Path(__file__).resolve().parent / ".env")

app = Flask(__name__)
init_db()


def _serialize_result(state: dict, history_id: int | None = None) -> dict:
    """Extract the API response payload from a completed PineScriptState."""
    payload = {
        "video_id": state["video_id"],
        "provider": state["provider"],
        "cleaned_transcript": state["cleaned_transcript"],
        "implementation_steps": state["implementation_steps"],
        "pine_script": state["pine_script"],
        "user_guide": state.get("user_guide", ""),
        "guide_language": state.get("guide_language", "english"),
        "translated_guide": state.get("translated_guide", ""),
        "raw_transcript": state["raw_transcript"],
    }
    if history_id is not None:
        payload["history_id"] = history_id
    return payload


def _parse_generate_payload(payload: dict) -> dict[str, str | None]:
    """Extract normalized request options for generation endpoints."""
    fallback_model = (payload.get("model") or "").strip() or None
    fallback_thinking = (payload.get("thinking_level") or "").strip().upper() or None
    return {
        "video_url": (payload.get("video_url") or "").strip(),
        "provider": (payload.get("provider") or os.getenv("DEFAULT_LLM_PROVIDER") or "gemini").strip().lower(),
        "script_type": (payload.get("script_type") or "auto").strip().lower(),
        "guide_language": (payload.get("guide_language") or "english").strip().lower(),
        "plan_model": (payload.get("plan_model") or "").strip() or fallback_model,
        "plan_thinking_level": (payload.get("plan_thinking_level") or "").strip().upper() or fallback_thinking,
        "code_model": (payload.get("code_model") or "").strip() or fallback_model,
        "code_thinking_level": (payload.get("code_thinking_level") or "").strip().upper() or fallback_thinking,
    }


@app.get("/")
def index():
    """Render the main YouTube-to-Pine-Script web interface."""
    return render_template(
        "index.html",
        providers=get_available_providers(),
        guide_languages=SUPPORTED_GUIDE_LANGUAGES,
        clean_model=os.getenv("GEMINI_CLEAN_MODEL", DEFAULT_GEMINI_CLEAN_MODEL),
        history=list_generations(limit=25),
    )


@app.get("/api/history")
def api_history_list():
    """Return recent generation history from SQLite."""
    return jsonify({"items": list_generations(limit=50)})


@app.get("/api/history/<int:record_id>")
def api_history_detail(record_id: int):
    """Return a single full history record by ID."""
    record = get_generation(record_id)
    if record is None:
        return jsonify({"error": f"History record {record_id} not found."}), 404
    return jsonify(record)


@app.patch("/api/history/<int:record_id>")
def api_history_rename(record_id: int):
    """Rename a saved history record's display title."""
    payload = request.get_json(silent=True) or {}
    if "video_title" not in payload:
        return jsonify({"error": "Missing 'video_title' field."}), 400
    new_title = str(payload.get("video_title") or "").strip()
    updated = rename_generation(record_id, new_title)
    if not updated:
        return jsonify({"error": f"History record {record_id} not found."}), 404
    return jsonify({"id": record_id, "video_title": new_title or None})


@app.delete("/api/history/<int:record_id>")
def api_history_delete(record_id: int):
    """Delete a history record by ID."""
    deleted = delete_generation(record_id)
    if not deleted:
        return jsonify({"error": f"History record {record_id} not found."}), 404
    return jsonify({"deleted": True, "id": record_id})


@app.post("/api/export-guide-pdf")
def api_export_guide_pdf():
    """Render a Markdown user guide as a downloadable PDF document."""
    payload = request.get_json(silent=True) or {}
    user_guide = (payload.get("user_guide") or "").strip()
    video_id = (payload.get("video_id") or "").strip()
    title = (payload.get("title") or "").strip() or (
        f"Pine Script User Guide - {video_id}" if video_id else "Pine Script User Guide"
    )
    subtitle = f"YouTube Video ID: {video_id}" if video_id else ""

    if not user_guide:
        return jsonify({"error": "No user guide content available to export."}), 400

    pdf_bytes = markdown_to_pdf_bytes(user_guide, title=title, subtitle=subtitle)
    raw_slug = re.sub(r"[^A-Za-z0-9_-]+", "_", video_id or title).strip("_") or "strategy"
    return Response(
        pdf_bytes,
        mimetype="application/pdf",
        headers={
            "Content-Disposition": f'attachment; filename="{raw_slug}_user_guide.pdf"',
        },
    )


@app.post("/api/generate")
def api_generate():
    """Run the LangGraph pipeline synchronously and return generated outputs."""
    opts = _parse_generate_payload(request.get_json(silent=True) or {})
    video_url = opts["video_url"] or ""
    provider = opts["provider"] or "gemini"
    script_type = opts["script_type"] or "auto"
    guide_language = opts["guide_language"] or "english"

    if not video_url:
        return jsonify({"error": "Please enter a YouTube video URL or video ID."}), 400

    try:
        result = run_pipeline(
            video_url=video_url,
            provider=provider,
            script_type=script_type,
            guide_language=guide_language,
            plan_model=opts["plan_model"],
            plan_thinking_level=opts["plan_thinking_level"],
            code_model=opts["code_model"],
            code_thinking_level=opts["code_thinking_level"],
        )
    except ValueError as exc:
        print(f"[Pipeline] ERROR: {exc}", flush=True)
        save_generation(
            video_url=video_url,
            video_id="",
            provider=provider,
            script_type=script_type,
            status="error",
            error_message=str(exc),
        )
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:  # pragma: no cover - runtime provider/network errors
        print(f"[Pipeline] ERROR: {exc}\n{traceback.format_exc()}", flush=True)
        save_generation(
            video_url=video_url,
            video_id="",
            provider=provider,
            script_type=script_type,
            status="error",
            error_message=f"Pipeline failed: {exc}",
        )
        return jsonify({"error": f"Pipeline failed: {exc}"}), 500

    raw = result.get("raw_transcript") or ""
    history_id = save_generation(
        video_url=video_url,
        video_id=result["video_id"],
        provider=result["provider"],
        script_type=script_type,
        status="success",
        transcript_chars=len(raw),
        transcript_words=len(raw.split()),
        raw_transcript=raw,
        cleaned_transcript=result["cleaned_transcript"],
        implementation_steps=result["implementation_steps"],
        pine_script=result["pine_script"],
        user_guide=result.get("user_guide", ""),
        guide_language=result.get("guide_language", guide_language),
        translated_guide=result.get("translated_guide", ""),
    )
    return jsonify(_serialize_result(result, history_id=history_id))


@app.post("/api/generate-stream")
def api_generate_stream():
    """Stream live transcript download, node execution, and ETA events via SSE."""
    opts = _parse_generate_payload(request.get_json(silent=True) or {})
    video_url = opts["video_url"] or ""
    provider = opts["provider"] or "gemini"
    script_type = opts["script_type"] or "auto"
    guide_language = opts["guide_language"] or "english"

    if not video_url:
        return jsonify({"error": "Please enter a YouTube video URL or video ID."}), 400

    def event_stream():
        current_stage = "initializing"
        video_id = ""
        raw_transcript: str | None = None
        transcript_chars: int | None = None
        transcript_words: int | None = None

        try:
            for event in iter_pipeline(
                video_url=video_url,
                provider=provider,
                script_type=script_type,
                guide_language=guide_language,
                plan_model=opts["plan_model"],
                plan_thinking_level=opts["plan_thinking_level"],
                code_model=opts["code_model"],
                code_thinking_level=opts["code_thinking_level"],
            ):
                current_stage = event.get("stage") or current_stage
                if event.get("video_id"):
                    video_id = event["video_id"]
                if event.get("raw_transcript") is not None:
                    raw_transcript = event["raw_transcript"]
                if event.get("transcript_chars") is not None:
                    transcript_chars = event["transcript_chars"]
                if event.get("transcript_words") is not None:
                    transcript_words = event["transcript_words"]

                if event["type"] == "complete":
                    state = event["result"]
                    history_id = save_generation(
                        video_url=video_url,
                        video_id=state["video_id"],
                        provider=state["provider"],
                        script_type=script_type,
                        status="success",
                        transcript_chars=transcript_chars,
                        transcript_words=transcript_words,
                        duration_seconds=event.get("duration_seconds"),
                        raw_transcript=state["raw_transcript"],
                        cleaned_transcript=state["cleaned_transcript"],
                        implementation_steps=state["implementation_steps"],
                        pine_script=state["pine_script"],
                        user_guide=state.get("user_guide", ""),
                        guide_language=state.get("guide_language", guide_language),
                        translated_guide=state.get("translated_guide", ""),
                    )
                    out = {
                        **{k: v for k, v in event.items() if k != "result"},
                        "result": _serialize_result(state, history_id=history_id),
                    }
                    yield f"data: {json.dumps(out)}\n\n"
                else:
                    yield f"data: {json.dumps(event)}\n\n"
        except ValueError as exc:
            print(f"[Pipeline] ERROR at {current_stage}: {exc}", flush=True)
            save_generation(
                video_url=video_url,
                video_id=video_id,
                provider=provider,
                script_type=script_type,
                status="error",
                transcript_chars=transcript_chars,
                transcript_words=transcript_words,
                raw_transcript=raw_transcript,
                error_message=str(exc),
            )
            yield f"data: {json.dumps({'type': 'error', 'stage': current_stage, 'error': str(exc)})}\n\n"
        except Exception as exc:  # pragma: no cover - runtime provider/network errors
            print(f"[Pipeline] ERROR at {current_stage}: {exc}\n{traceback.format_exc()}", flush=True)
            save_generation(
                video_url=video_url,
                video_id=video_id,
                provider=provider,
                script_type=script_type,
                status="error",
                transcript_chars=transcript_chars,
                transcript_words=transcript_words,
                raw_transcript=raw_transcript,
                error_message=f"Pipeline failed: {exc}",
            )
            yield f"data: {json.dumps({'type': 'error', 'stage': current_stage, 'error': f'Pipeline failed: {exc}'})}\n\n"

    return Response(
        stream_with_context(event_stream()),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5000)
