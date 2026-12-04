# YT Tutorial Pine Script Generator

Convert YouTube trading tutorial videos into TradingView Pine Script v5 using **LangChain**, **LangGraph**, **youtube-transcript-api**, and a **Flask** web UI.

## How It Works

```text
YouTube URL / ID
   │
   ▼
youtube-transcript-api ──► Download Raw Transcript (immediately downloadable as .txt)
   │
   ▼
Node 1: clean_transcript  (Lowest-cost model: gemini-3.5-flash-lite, overlapping chunks)
   │
   ▼
Node 2: plan_steps        (Selectable Planning model, lowest-cost default)
   │
   ▼
Node 3: generate_pinescript (Selectable Coding model, uses the plan + programmatic header)
   │
   ▼
Node 4: generate_guide      (Lowest-cost model: English theory, usage & code walkthrough)
   │
   ▼ (optional, when non-English language like Malayalam is selected)
Node 5: translate_guide     (Lowest-cost model: translates English guide directly)
```

### Features
- **LangGraph Pipeline**:
  1. `clean_transcript` filters intros, sponsor reads, and filler in overlapping chunks sized from a static model ingestion profile (`MODEL_INGESTION_PROFILES`) using the lowest-tier model (`gemini-3.5-flash-lite` by default).
  2. `plan_steps` produces a structured step-by-step Pine Script v5 implementation blueprint.
  3. `generate_pinescript` generates Pine Script v5 directly from the step-by-step plan and programmatically prepends **Source / Credit**, **Cleaned Transcript**, and **Step-by-Step Implementation Plan** comment sections right after `//@version=5`.
  4. `generate_guide` writes an English Markdown User Guide explaining the underlying **trading theory**, how to read/use the TradingView output, and what each part of the generated code does.
  5. `translate_guide` (conditional) translates the English User Guide into the selected language (e.g. **Malayalam**) using the lowest-cost model so no extra thinking time is spent regenerating from scratch.
- **Multi-Provider Support**: Supports **Google Gemini** (default), **OpenAI**, and **Anthropic Claude**, with separate dropdowns for Planning and Coding models (lowest-cost defaults across the board).
- **Live Progress, ETA & Terminal Logs**: Streams transcript download status, active LangGraph node, chunk progress, transcript-length-based ETA countdown, and errors to both the web UI (via SSE) and the terminal.
- **Rich Output Viewer**: Pine Script token colorization, Markdown rendering for the User Guide (English & translated), Step-by-Step Plan, and Cleaned Transcript, one-click Copy, Download `.pine`, Download Guide as portable Unicode `.pdf` (bundled Noto Sans & Noto Sans Malayalam fonts), and immediate Download `.txt` for the raw transcript.
- **SQLite History**: Saves completed and failed runs locally in `data/history.db` with Load, inline Rename, and Delete actions.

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
*(Optional: add `OPENAI_API_KEY` or `ANTHROPIC_API_KEY` to use OpenAI or Claude from the UI.)*

### 4. Run the Flask Web UI
```bash
uv run python app.py
```
Open `http://127.0.0.1:5000` in your browser.

---

## Running Tests
Run the unit test suite (external YouTube and LLM calls are mocked):
```bash
uv run pytest -v
```
