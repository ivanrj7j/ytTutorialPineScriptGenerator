"""Unit tests for transcript extraction, LLM factory, LangGraph pipeline, SQLite history, and Flask UI."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage

from app import app
from src.db import delete_generation, get_generation, list_generations, rename_generation, save_generation
from src.graph import (
    chunk_text,
    estimate_node_durations,
    estimate_remaining_seconds,
    iter_pipeline,
    prepend_plan_comment,
    run_pipeline,
)
from src.llm_factory import (
    MODEL_INGESTION_PROFILES,
    get_available_providers,
    get_clean_llm,
    get_ingestion_profile,
    get_llm,
    resolve_clean_target,
)
from src.transcript import extract_video_id


class _FakeLLM:
    """Deterministic fake chat model that records every prompt it receives."""

    def __init__(self) -> None:
        self.calls: list[list] = []

    def invoke(self, messages):
        self.calls.append(messages)
        call_num = len(self.calls)
        if call_num == 1:
            return AIMessage(content="- Use 20 EMA and 50 EMA crossover on 15m chart.")
        if call_num == 2:
            return AIMessage(content="1. Define inputs\n2. Compute EMAs\n3. Plot crossover")
        return AIMessage(
            content=(
                "```pinescript\n"
                "//@version=5\n"
                "indicator('EMA Cross', overlay=true)\n"
                "plot(ta.ema(close, 20))\n"
                "```"
            )
        )


@pytest.fixture(autouse=True)
def _isolated_history_db(tmp_path, monkeypatch):
    monkeypatch.setenv("HISTORY_DB_PATH", str(tmp_path / "test_history.db"))


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("https://www.youtube.com/watch?v=dQw4w9WgXcQ", "dQw4w9WgXcQ"),
        ("https://youtu.be/dQw4w9WgXcQ?t=42", "dQw4w9WgXcQ"),
        ("https://www.youtube.com/shorts/dQw4w9WgXcQ", "dQw4w9WgXcQ"),
        ("https://www.youtube.com/embed/dQw4w9WgXcQ", "dQw4w9WgXcQ"),
        ("dQw4w9WgXcQ", "dQw4w9WgXcQ"),
    ],
)
def test_extract_video_id_valid(raw: str, expected: str):
    assert extract_video_id(raw) == expected


@pytest.mark.parametrize("raw", ["", "https://example.com/watch?v=dQw4w9WgXcQ", "not-an-id"])
def test_extract_video_id_invalid(raw: str):
    with pytest.raises(ValueError):
        extract_video_id(raw)


def test_llm_factory_defaults_to_gemini_and_validates_keys(monkeypatch):
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("DEFAULT_LLM_PROVIDER", raising=False)

    providers = get_available_providers()
    gemini = next(p for p in providers if p["key"] == "gemini")
    assert gemini["is_default"] is True
    assert gemini["configured"] is False

    with pytest.raises(ValueError, match="GOOGLE_API_KEY"):
        get_llm()

    with pytest.raises(ValueError, match="Unsupported LLM provider"):
        get_llm(provider="unknown")


def test_gemini_lowest_cost_default_and_explicit_hydrogen_selection(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "test-google-key")
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    monkeypatch.delenv("GEMINI_CLEAN_MODEL", raising=False)
    monkeypatch.delenv("GEMINI_THINKING_LEVEL", raising=False)

    clean_model = get_clean_llm("gemini")
    assert clean_model.model == "gemini-3.5-flash-lite"

    default_model = get_llm("gemini")
    assert default_model.model == "gemini-3.5-flash-lite"

    medium_hydrogen = get_llm("gemini", model="gemini-4-hydrogen", thinking_level="MEDIUM")
    assert medium_hydrogen.model == "gemini-4-hydrogen"
    assert medium_hydrogen.thinking_config == {"thinking_level": "MEDIUM"}

    high_model = get_llm("gemini", model="gemini-4-hydrogen", thinking_level="HIGH")
    assert high_model.thinking_config == {"thinking_level": "HIGH"}

    providers = get_available_providers()
    gemini_opts = next(p for p in providers if p["key"] == "gemini")["model_options"]
    assert gemini_opts[0]["model"] == "gemini-3.5-flash-lite"
    claude_opts = next(p for p in providers if p["key"] == "claude")["model_options"]
    assert claude_opts[0]["model"] == "claude-3-5-haiku-latest"


def test_static_model_ingestion_profiles_and_lowest_tier_routing(monkeypatch):
    assert "gemini-3.5-flash-lite" in MODEL_INGESTION_PROFILES
    assert "gemini-4-hydrogen" in MODEL_INGESTION_PROFILES
    assert "gpt-4o-mini" in MODEL_INGESTION_PROFILES
    assert "claude-3-5-sonnet-latest" in MODEL_INGESTION_PROFILES

    for model_name, profile in MODEL_INGESTION_PROFILES.items():
        assert profile["ideal_chunk_chars"] > profile["overlap_chars"] > 0
        assert profile["context_window_tokens"] >= profile["ideal_chunk_tokens"] > 0

    fallback = get_ingestion_profile("some-future-model")
    assert fallback["ideal_chunk_chars"] > fallback["overlap_chars"] > 0

    # Lowest-tier routing uses gemini-3.5-flash-lite when GOOGLE_API_KEY is present
    monkeypatch.setenv("GOOGLE_API_KEY", "test-google-key")
    assert resolve_clean_target("openai") == ("gemini", "gemini-3.5-flash-lite")

    # Falls back to chosen provider's lowest tier if GOOGLE_API_KEY is absent
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    assert resolve_clean_target("openai") == ("openai", "gpt-4o-mini")
    assert resolve_clean_target("claude") == ("claude", "claude-3-5-haiku-latest")


def test_eta_estimation_scales_with_transcript_length_and_node():
    short_est = estimate_node_durations(1000)
    long_est = estimate_node_durations(24000)

    assert sum(long_est.values()) > sum(short_est.values())
    assert estimate_remaining_seconds(long_est, 1) > estimate_remaining_seconds(long_est, 2)
    assert estimate_remaining_seconds(long_est, 2) > estimate_remaining_seconds(long_est, 3)


def test_sqlite_history_crud():
    row_id = save_generation(
        video_url="https://youtu.be/dQw4w9WgXcQ",
        video_id="dQw4w9WgXcQ",
        provider="gemini",
        script_type="indicator",
        status="success",
        transcript_chars=120,
        transcript_words=24,
        duration_seconds=3.4,
        raw_transcript="Raw transcript body",
        cleaned_transcript="Cleaned body",
        implementation_steps="1. Step",
        pine_script="//@version=5\nindicator('DB Test')",
    )
    items = list_generations()
    assert len(items) == 1
    assert items[0]["id"] == row_id
    assert items[0]["video_id"] == "dQw4w9WgXcQ"

    full = get_generation(row_id)
    assert full is not None
    assert full["raw_transcript"] == "Raw transcript body"
    assert full["pine_script"].startswith("//@version=5")

    assert rename_generation(row_id, "EMA 20/50 Strategy") is True
    renamed_list = list_generations()
    assert renamed_list[0]["video_title"] == "EMA 20/50 Strategy"

    assert delete_generation(row_id) is True
    assert get_generation(row_id) is None


def test_langgraph_three_node_pipeline(monkeypatch, capsys):
    raw_text = "Hey guys smash subscribe! Today we use 20 EMA crossing above 50 EMA."
    monkeypatch.setattr(
        "src.transcript.YouTubeTranscriptApi.fetch",
        lambda self, video_id, languages=("en",): [SimpleNamespace(text=raw_text)],
    )

    fake_llm = _FakeLLM()
    events = list(
        iter_pipeline(
            video_url="https://youtu.be/dQw4w9WgXcQ",
            provider="gemini",
            script_type="indicator",
            llm=fake_llm,
        )
    )
    stages = [e["stage"] for e in events]
    assert stages == [
        "downloading_transcript",
        "transcript_downloaded",
        "clean_transcript",
        "clean_transcript",
        "clean_transcript_done",
        "plan_steps",
        "plan_steps_done",
        "generate_pinescript",
        "generate_pinescript_done",
        "complete",
    ]
    assert events[1]["transcript_chars"] == len(raw_text)
    assert events[1]["raw_transcript"] == raw_text
    assert events[2]["eta_seconds"] >= events[5]["eta_seconds"] >= events[7]["eta_seconds"]

    result = events[-1]["result"]
    assert result["video_id"] == "dQw4w9WgXcQ"
    assert result["raw_transcript"] == raw_text
    assert "20 EMA" in result["cleaned_transcript"]
    assert "1. Define inputs" in result["implementation_steps"]
    assert result["pine_script"].startswith("//@version=5")
    assert "// Source / Credit" in result["pine_script"]
    assert "// YouTube Video: https://youtu.be/dQw4w9WgXcQ" in result["pine_script"]
    assert "// Video ID: dQw4w9WgXcQ" in result["pine_script"]
    assert "// Cleaned Transcript" in result["pine_script"]
    assert "// - Use 20 EMA and 50 EMA crossover on 15m chart." in result["pine_script"]
    assert "// Step-by-Step Implementation Plan" in result["pine_script"]
    assert "// 1. Define inputs" in result["pine_script"]
    assert "// 2. Compute EMAs" in result["pine_script"]
    assert "indicator('EMA Cross', overlay=true)" in result["pine_script"]
    assert "```" not in result["pine_script"]

    # Verify node 3 receives ONLY the step-by-step plan (not raw_transcript)
    assert len(fake_llm.calls) == 3
    node3_human_msg = fake_llm.calls[2][1].content
    assert "1. Define inputs" in node3_human_msg
    assert raw_text not in node3_human_msg

    # Verify terminal progress output
    stdout = capsys.readouterr().out
    assert "Downloading transcript" in stdout
    assert "Running Node 1/3" in stdout
    assert "Estimated remaining" in stdout


def test_prepend_plan_comment_programmatic_header():
    raw_code = "//@version=5\nindicator('Demo')\nplot(close)"
    plan = "1. Load close\n\n2. Plot close"
    combined = prepend_plan_comment(
        raw_code,
        plan,
        video_url="dQw4w9WgXcQ",
        video_id="dQw4w9WgXcQ",
        cleaned_transcript="- Plot close price",
    )
    lines = combined.splitlines()
    assert lines[0] == "//@version=5"
    assert "// Source / Credit" in lines
    assert "// YouTube Video: https://www.youtube.com/watch?v=dQw4w9WgXcQ" in lines
    assert "// Video ID: dQw4w9WgXcQ" in lines
    assert "// Cleaned Transcript" in lines
    assert "// - Plot close price" in lines
    assert "// Step-by-Step Implementation Plan" in lines
    assert "// 1. Load close" in lines
    assert "//" in lines
    assert "// 2. Plot close" in lines
    assert combined.endswith("indicator('Demo')\nplot(close)")
    assert prepend_plan_comment(raw_code, "") == raw_code


def test_run_pipeline_still_returns_final_state(monkeypatch):
    raw_text = "Use RSI 14 oversold below 30."
    monkeypatch.setattr(
        "src.transcript.YouTubeTranscriptApi.fetch",
        lambda self, video_id, languages=("en",): [SimpleNamespace(text=raw_text)],
    )
    result = run_pipeline(
        video_url="dQw4w9WgXcQ",
        provider="gemini",
        script_type="auto",
        llm=_FakeLLM(),
    )
    assert result["pine_script"].startswith("//@version=5")


def test_chunk_text_and_multi_chunk_pipeline(monkeypatch):
    long_text = " ".join(
        [f"segment{i} uses EMA 20 and RSI 14" for i in range(40)]
    )
    chunks = chunk_text(long_text, max_chars=250, overlap=40)
    assert len(chunks) > 2
    assert all(len(c) <= 250 for c in chunks)
    # Verify adjacent chunks actually overlap so boundary context is preserved
    for prev, nxt in zip(chunks, chunks[1:]):
        prev_words = set(prev.split()[-8:])
        nxt_words = set(nxt.split()[:8])
        assert prev_words & nxt_words

    monkeypatch.setattr(
        "src.transcript.YouTubeTranscriptApi.fetch",
        lambda self, video_id, languages=("en",): [SimpleNamespace(text=long_text)],
    )

    class _ChunkedLLM:
        def __init__(self) -> None:
            self.prompts: list[str] = []

        def invoke(self, messages):
            prompt = messages[1].content
            self.prompts.append(prompt)
            if "from the raw YouTube transcript" in prompt:
                return AIMessage(content="NONE" if "Chunk 1 of" in prompt else "- EMA 20 rule")
            if "Cleaned trading tutorial transcript" in prompt:
                return AIMessage(content="1. Step one\n2. Step two")
            return AIMessage(content="//@version=5\nindicator('Chunked', overlay=true)")

    fake = _ChunkedLLM()
    events = list(
        iter_pipeline(
            video_url="dQw4w9WgXcQ",
            provider="gemini",
            script_type="indicator",
            llm=fake,
            chunk_size=250,
            chunk_overlap=40,
        )
    )
    assert events[1]["total_chunks"] == len(chunks)
    # 1st chunk returned NONE so only remaining chunks appear in cleaned_transcript
    final_state = events[-1]["result"]
    assert "NONE" not in final_state["cleaned_transcript"]
    assert "- EMA 20 rule" in final_state["cleaned_transcript"]
    assert final_state["pine_script"].startswith("//@version=5")
    # Ensure no single LLM prompt received the entire unchunked transcript
    assert all(long_text not in p for p in fake.prompts)
    # Expected LLM calls: N clean chunks + 1 plan_steps + 1 generate_pinescript (plan only)
    assert len(fake.prompts) == len(chunks) + 2


def test_separate_clean_plan_and_code_llms(monkeypatch):
    raw_text = "Use MACD crossover on 1h chart."
    monkeypatch.setattr(
        "src.transcript.YouTubeTranscriptApi.fetch",
        lambda self, video_id, languages=("en",): [SimpleNamespace(text=raw_text)],
    )

    clean_calls: list[str] = []
    plan_calls: list[str] = []
    code_calls: list[str] = []

    class _CleanOnlyLLM:
        def invoke(self, messages):
            clean_calls.append(messages[1].content)
            return AIMessage(content="- MACD crossover on 1h")

    class _PlanOnlyLLM:
        def invoke(self, messages):
            plan_calls.append(messages[1].content)
            return AIMessage(content="1. Compute MACD")

    class _CodeOnlyLLM:
        def invoke(self, messages):
            code_calls.append(messages[1].content)
            return AIMessage(content="//@version=5\nindicator('MACD')")

    result = run_pipeline(
        video_url="dQw4w9WgXcQ",
        provider="gemini",
        plan_model="gemini-3.5-flash-lite",
        code_model="gemini-4-hydrogen",
        code_thinking_level="MEDIUM",
        clean_llm=_CleanOnlyLLM(),
        plan_llm=_PlanOnlyLLM(),
        code_llm=_CodeOnlyLLM(),
    )
    assert len(clean_calls) == 1
    assert len(plan_calls) == 1
    assert len(code_calls) == 1
    assert result["pine_script"].startswith("//@version=5")


def test_flask_ui_and_generate_endpoint(monkeypatch):
    client = app.test_client()

    home_resp = client.get("/")
    assert home_resp.status_code == 200
    assert b"Google Gemini (Default)" in home_resp.data
    assert b"Planning Model (Node 2)" in home_resp.data
    assert b"Coding Model (Node 3)" in home_resp.data
    assert b"gemini-3.5-flash-lite" in home_resp.data
    assert b"Gemini 4 Hydrogen" in home_resp.data
    assert b"Download Transcript" in home_resp.data
    assert b"History" in home_resp.data
    assert b"renderMarkdown" in home_resp.data
    assert b"highlightPineScript" in home_resp.data
    assert b"markdown-body" in home_resp.data

    bad_resp = client.post("/api/generate", json={"video_url": ""})
    assert bad_resp.status_code == 400

    monkeypatch.setattr(
        "app.run_pipeline",
        lambda video_url, provider, script_type, plan_model=None, plan_thinking_level=None, code_model=None, code_thinking_level=None: {
            "video_id": "dQw4w9WgXcQ",
            "provider": provider,
            "cleaned_transcript": "Cleaned notes",
            "implementation_steps": "1. Step one",
            "pine_script": "//@version=5\nindicator('Test')",
            "raw_transcript": "Raw text",
        },
    )
    ok_resp = client.post(
        "/api/generate",
        json={"video_url": "dQw4w9WgXcQ", "provider": "gemini", "script_type": "auto"},
    )
    assert ok_resp.status_code == 200
    data = ok_resp.get_json()
    assert data["video_id"] == "dQw4w9WgXcQ"
    assert data["pine_script"].startswith("//@version=5")
    assert isinstance(data["history_id"], int)


def test_flask_generate_stream_and_history_endpoints(monkeypatch):
    client = app.test_client()

    def fake_iter_ok(
        video_url,
        provider,
        script_type,
        plan_model=None,
        plan_thinking_level=None,
        code_model=None,
        code_thinking_level=None,
    ):
        yield {"type": "progress", "stage": "downloading_transcript", "progress_pct": 5, "message": "Downloading..."}
        yield {
            "type": "progress",
            "stage": "transcript_downloaded",
            "progress_pct": 15,
            "message": "Downloaded",
            "video_id": "dQw4w9WgXcQ",
            "raw_transcript": "Raw stream transcript",
            "transcript_chars": 21,
            "transcript_words": 3,
        }
        yield {
            "type": "complete",
            "stage": "complete",
            "progress_pct": 100,
            "message": "Done",
            "duration_seconds": 1.25,
            "result": {
                "video_id": "dQw4w9WgXcQ",
                "provider": provider,
                "cleaned_transcript": "Cleaned",
                "implementation_steps": "Steps",
                "pine_script": "//@version=5\nindicator('Stream')",
                "raw_transcript": "Raw stream transcript",
            },
        }

    monkeypatch.setattr("app.iter_pipeline", fake_iter_ok)
    resp = client.post(
        "/api/generate-stream",
        json={"video_url": "dQw4w9WgXcQ", "provider": "gemini", "script_type": "auto"},
    )
    assert resp.status_code == 200
    assert resp.mimetype == "text/event-stream"
    chunks = [
        json.loads(line[6:])
        for line in resp.get_data(as_text=True).splitlines()
        if line.startswith("data: ")
    ]
    assert chunks[1]["raw_transcript"] == "Raw stream transcript"
    assert chunks[-1]["type"] == "complete"
    history_id = chunks[-1]["result"]["history_id"]

    # Verify history API returns and deletes the saved run
    hist_list = client.get("/api/history").get_json()["items"]
    assert len(hist_list) == 1
    assert hist_list[0]["id"] == history_id
    assert hist_list[0]["status"] == "success"

    hist_detail = client.get(f"/api/history/{history_id}").get_json()
    assert hist_detail["raw_transcript"] == "Raw stream transcript"

    rename_resp = client.patch(
        f"/api/history/{history_id}",
        json={"video_title": "My Custom Strategy Name"},
    )
    assert rename_resp.status_code == 200
    assert rename_resp.get_json()["video_title"] == "My Custom Strategy Name"
    assert client.get("/api/history").get_json()["items"][0]["video_title"] == "My Custom Strategy Name"

    # Also verify error runs are recorded in SQLite and returned via SSE
    def fake_iter_err(
        video_url,
        provider,
        script_type,
        plan_model=None,
        plan_thinking_level=None,
        code_model=None,
        code_thinking_level=None,
    ):
        yield {"type": "progress", "stage": "clean_transcript", "progress_pct": 20, "message": "Cleaning..."}
        raise ValueError("Missing API key for Google Gemini.")

    monkeypatch.setattr("app.iter_pipeline", fake_iter_err)
    err_resp = client.post(
        "/api/generate-stream",
        json={"video_url": "dQw4w9WgXcQ", "provider": "gemini", "script_type": "auto"},
    )
    err_chunks = [
        json.loads(line[6:])
        for line in err_resp.get_data(as_text=True).splitlines()
        if line.startswith("data: ")
    ]
    assert err_chunks[-1]["type"] == "error"
    assert err_chunks[-1]["stage"] == "clean_transcript"
    assert "Missing API key" in err_chunks[-1]["error"]

    hist_after_err = client.get("/api/history").get_json()["items"]
    assert len(hist_after_err) == 2
    assert hist_after_err[0]["status"] == "error"

    del_resp = client.delete(f"/api/history/{history_id}")
    assert del_resp.status_code == 200
    assert client.get(f"/api/history/{history_id}").status_code == 404
