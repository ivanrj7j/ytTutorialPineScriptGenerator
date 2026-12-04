# YT Tutorial Pine Script Generator

Convert YouTube trading tutorial videos into TradingView Pine Script v5 using **LangChain**, **LangGraph**, **youtube-transcript-api**, and a **Flask** web UI.

## How It Works

```text
YouTube URL / ID
   │
   ▼
youtube-transcript-api ──► Download Raw Transcript (immediately downloadable as .txt)
   │                       + Guardrails: length, size cap, & trading relevance check
   ▼
Node 1: clean_transcript    (Lowest-cost model: gemini-3.5-flash-lite, overlapping chunks)
   │
   ▼
Node 2: plan_steps          (Selectable Planning model, lowest-cost default)
   │
   ▼
Node 3: generate_pinescript (Selectable Coding model, plan-only + programmatic header)
   │
   ▼
Node 4: generate_guide      (Lowest-cost model: English theory, usage & code walkthrough)
   │
   ▼ (optional, when non-English language such as Malayalam is selected)
Node 5: translate_guide     (Lowest-cost model: translates English guide directly)
```

### Features
- **LangGraph Pipeline**:
  1. `clean_transcript` filters intros, sponsor reads, and filler in overlapping chunks sized from a static model ingestion profile (`MODEL_INGESTION_PROFILES`) using the lowest-tier model (`gemini-3.5-flash-lite` by default).
  2. `plan_steps` produces a structured step-by-step Pine Script v5 implementation blueprint.
  3. `generate_pinescript` generates Pine Script v5 directly from the step-by-step plan and programmatically prepends **Source / Credit**, **Cleaned Transcript**, and **Step-by-Step Implementation Plan** comment sections right after `//@version=5`.
  4. `generate_guide` always generates an English Markdown User Guide explaining **Trading Theory & Strategy Concepts**, **How to Read & Use the Output**, and **What Is Happening in the Code**.
  5. `translate_guide` (conditional) translates the English User Guide into the selected language (e.g. **Malayalam**) using the lowest-cost model so no extra thinking time is spent regenerating from scratch.
- **Multi-Provider & Per-Step Model Selection**:
  - Supports **Google Gemini** (default), **OpenAI**, and **Anthropic Claude**.
  - Separate UI dropdowns for **Planning Model (Node 2)** and **Coding Model (Node 3)**, defaulting to the lowest-cost model (`gemini-3.5-flash-lite` for Gemini, `gpt-4o-mini` for OpenAI, `claude-3-5-haiku-latest` for Claude) while allowing upgrades such as `gemini-4-hydrogen` (`LOW`/`MEDIUM`/`HIGH` thinking).
- **Guardrails**:
  - Rejects empty, too-short, oversized (`MAX_TRANSCRIPT_CHARS`), or non-trading videos before wasting planning/coding tokens (`IrrelevantVideoError`, `TranscriptGuardrailError`).
  - Isolates untrusted YouTube captions inside `<untrusted_transcript>` tags to prevent prompt injection.
  - Validates generated Pine Script for `indicator`/`strategy`/`library` declarations, balanced parentheses, and accidental HTML/Python or API key leaks (`PineScriptValidationError`).
  - Converts `TranscriptsDisabled`, `NoTranscriptFound`, and `VideoUnavailable` into clear UI/terminal errors.
- **Live Progress, ETA & Terminal Logs**: Streams transcript download status, active LangGraph node, chunk progress, transcript-length-based ETA countdown, and errors to both the web UI (via SSE) and the terminal.
- **Rich Output Viewer & Portable PDF Export**:
  - Pine Script token colorization, Markdown rendering for the User Guide (English & translated), Step-by-Step Plan, and Cleaned Transcript.
  - One-click **Copy Script**, **Download `.pine`**, immediate **Download Transcript (`.txt`)**, and **Download Guide (`.pdf`)** using bundled Noto Sans & Noto Sans Malayalam fonts (`static/fonts/`) with `uharfbuzz` shaping so PDFs work on any OS without local system font dependencies.
- **SQLite History**: Persists completed and failed runs locally in `data/history.db` with **Load**, inline **Rename**, and **Delete** actions.

---

## Installation Guide

### Prerequisites
- Python `>= 3.12`
- [`uv`](https://docs.astral.sh/uv/) package manager
- An API key for at least one provider (Google Gemini is used by default and offers a free tier via Google AI Studio)

### 1. Clone the Repository
```bash
git clone https://github.com/ivanrj7j/ytTutorialPineScriptGenerator.git
cd ytTutorialPineScriptGenerator
```

### 2. Install Dependencies
```bash
uv sync
```

### 3. Configure Environment Variables
Copy `.env.example` to `.env` and add your credentials:

**Windows (PowerShell):**
```powershell
Copy-Item .env.example .env
```

**macOS / Linux:**
```bash
cp .env.example .env
```

Edit `.env` and set your API key(s):
```dotenv
DEFAULT_LLM_PROVIDER=gemini

GOOGLE_API_KEY=your_gemini_api_key_here
GEMINI_CLEAN_MODEL=gemini-3.5-flash-lite
GEMINI_MODEL=gemini-3.5-flash-lite
GEMINI_THINKING_LEVEL=MEDIUM
```

Optional overrides:
- `OPENAI_API_KEY` / `OPENAI_MODEL` — enable OpenAI models in the UI
- `ANTHROPIC_API_KEY` / `ANTHROPIC_MODEL` — enable Claude models in the UI
- `TRANSCRIPT_CHUNK_SIZE` / `TRANSCRIPT_CHUNK_OVERLAP` — override automatic `MODEL_INGESTION_PROFILES` chunking
- `MAX_TRANSCRIPT_CHARS` — override the `300000` char transcript size guardrail
- `HISTORY_DB_PATH` — override the default `data/history.db` SQLite path

### 4. Run the Flask Web UI
```bash
uv run python app.py
```
Open `http://127.0.0.1:5000` in your browser.

---

## Project Structure

```text
├── app.py                   # Flask server, SSE streaming, history & PDF endpoints
├── pyproject.toml           # Project dependencies and pytest config
├── .env.example             # Sample environment configuration
├── src/
│   ├── transcript.py        # YouTube URL parsing & youtube-transcript-api wrapper
│   ├── llm_factory.py       # Multi-provider factory + MODEL_INGESTION_PROFILES
│   ├── guardrails.py        # Relevance, size, prompt-isolation & Pine Script checks
│   ├── graph.py             # LangGraph workflow, chunking, ETA & programmatic header
│   ├── pdf_export.py        # Portable Markdown-to-PDF exporter (fpdf2 + uharfbuzz)
│   └── db.py                # SQLite history persistence & schema migrations
├── templates/index.html     # Web UI
├── static/
│   ├── style.css            # Dark-mode styling & Pine Script syntax colors
│   └── fonts/               # Bundled Noto Sans & Noto Sans Malayalam TTF fonts
└── tests/test_pipeline.py   # Automated pytest suite
```

## API Endpoints
- `GET /` — Web UI
- `POST /api/generate` — Run pipeline synchronously and return JSON
- `POST /api/generate-stream` — Stream live progress, ETA, and result events via SSE
- `GET /api/history` — List saved runs
- `GET /api/history/<id>` — Fetch full saved run details
- `PATCH /api/history/<id>` — Rename a saved run (`{"video_title": "..."}`)
- `DELETE /api/history/<id>` — Delete a saved run
- `POST /api/export-guide-pdf` — Render a Markdown user guide to downloadable PDF

---

## Running Tests
Run the unit test suite (external YouTube and LLM calls are mocked):
```bash
uv run pytest -v
```
