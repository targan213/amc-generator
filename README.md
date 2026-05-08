# AMC Question Generator

Generate AMC 10/12-style math problems using Claude and a vector-search retrieval pipeline.

## How it works

1. **Data prep** — clean AoPS-scraped problems into JSONL, tag topics with Claude, embed into ChromaDB
2. **Generation** — retrieve similar problems, prompt Claude to write a new one
3. **Verification** — SymPy symbolic check + Claude second-opinion
4. **Export** — approved problems saved to `data/generated/question_bank.jsonl`
5. **Review** — Streamlit UI to browse and inspect the bank

## Setup

### Prerequisites
- [uv](https://docs.astral.sh/uv/) installed (`winget install astral-sh.uv` on Windows)
- An [Anthropic API key](https://console.anthropic.com/)

### Install

```bash
# Clone and enter the repo
git clone <your-repo-url>
cd amc-generator

# Create virtual environment and install dependencies
uv sync

# Copy the env template and add your key
cp .env.example .env
# Edit .env: ANTHROPIC_API_KEY=sk-ant-...
```

### Run

```bash
# Activate the environment
.venv\Scripts\activate   # Windows
source .venv/bin/activate  # macOS/Linux

# Generate a batch of 1000 problems
python scripts/generate_bank.py

# Launch the review UI
streamlit run ui/app.py

# Run tests
pytest
```

## Project layout

```
data/
  raw/          # Scraped HTML/text (not committed)
  processed/    # Cleaned JSONL
  generated/    # Output question bank (not committed)
  rejected/     # Problems that failed verification
src/amc_gen/    # Core library
scripts/        # CLI entry points
notebooks/      # Exploration notebooks
tests/          # Pytest suite
ui/             # Streamlit review app
```
