# AMC Problem Generator — Project Brief

## What this project does

Generates novel AMC 10/12 competition math problems using Claude API + retrieval-augmented generation. Full pipeline:

1. **Ingest** — download `EleutherAI/hendrycks_math` from Hugging Face
2. **Clean** — normalize LaTeX, extract answer choices, validate with Pydantic
3. **Tag** — classify each problem (topic, subtopic, concepts, difficulty 1-5) using Claude
4. **Embed** — encode into ChromaDB vector index using `BAAI/bge-large-en-v1.5`
5. **Retrieve** — find similar problems by topic/difficulty/concepts
6. **Generate** — use retrieved problems as few-shot examples, generate new ones with Claude
7. **Verify** — three-layer correctness check (structural + SymPy + LLM judge)
8. **Export** — format for use / distribution *(stub)*

Steps 1-7 are **complete and working**. Step 8 (export) is a stub.

---

## Environment

- **OS**: Windows 11, PowerShell
- **Package manager**: `uv` (not pip)
- **Python**: 3.11+
- **Critical env var**: always set `$env:UV_LINK_MODE="copy"` before `uv` commands — OneDrive blocks hardlinks
- **Install local package**: `uv pip install --no-deps -e .` (needed after `uv sync` if module not found)
- **Unicode**: set `$env:PYTHONIOENCODING="utf-8"` for any script that prints LaTeX/math
- **Run scripts directly**: use `.\.venv\Scripts\python.exe` instead of `uv run` — `uv run` triggers a sync that hits OneDrive lock errors on `fsspec` dist-info

### Standard run prefix
```powershell
$env:PYTHONIOENCODING="utf-8"
.\.venv\Scripts\python.exe scripts/<script>.py
# or for modules:
.\.venv\Scripts\python.exe -m amc_gen.<module>
```

---

## Source files

| File | Purpose | Status |
|------|---------|--------|
| `src/amc_gen/config.py` | Pydantic settings, paths, model names | Done |
| `src/amc_gen/schema.py` | `AMCProblem`, `GeneratedProblem`, `Difficulty` Pydantic models | Done |
| `src/amc_gen/ingest_hf.py` | Download `EleutherAI/hendrycks_math` → `data/raw/hf_amc.jsonl` | Done |
| `src/amc_gen/clean_dataset.py` | Normalize LaTeX, extract choices, validate → `amc_clean.jsonl` | Done |
| `src/amc_gen/tag_problems.py` | Async Claude tagging (streaming, 10 concurrent) | Done |
| `src/amc_gen/tag_problems_batch.py` | Batch API tagging (50% cheaper, async) | Done |
| `src/amc_gen/embed.py` | Build ChromaDB index with `BAAI/bge-large-en-v1.5` | Done — index needs rebuild |
| `src/amc_gen/retrieve.py` | `retrieve_similar(topic, difficulty, concepts, n, exclude_ids)` | Done |
| `src/amc_gen/generate.py` | `AMCGenerator` class — RAG-based problem generation with Claude | Done |
| `src/amc_gen/verify.py` | Three-layer verification: structural + SymPy + LLM judge | Done |
| `src/amc_gen/pipeline.py` | `generate_and_verify()` — orchestrates generate → verify → write | Done |
| `src/amc_gen/export.py` | Export generated problems | Stub |
| `src/amc_gen/prompts/generator_v1.txt` | Generator prompt template v1 (archived) | Done |
| `src/amc_gen/prompts/generator_v2.txt` | Generator prompt template v2 (current) | Done |

### Scripts

| File | Purpose |
|------|---------|
| `scripts/generate_one.py` | Generate a single problem; `--flat` bypasses ChromaDB; `--dry-run` prints prompt |
| `scripts/generate_bank.py` | Batch runner from YAML plan; supports `--until-approved N`, `--resume`, `--max-spend` |
| `scripts/show_tags.py` | Inspect tagged problems |

### Plans

| File | Description |
|------|-------------|
| `plans/smoke_test.yaml` | 3 tasks: geometry-2, algebra-3, number_theory-4 |
| `plans/balanced_bank.yaml` | 30 tasks: 5 topics × 3 difficulties × 2 each |

---

## Data files

| File | Description |
|------|-------------|
| `data/raw/hf_amc.jsonl` | 12,460 raw problems from HuggingFace |
| `data/processed/amc_clean.jsonl` | 12,439 cleaned + validated problems |
| `data/processed/amc_tagged.jsonl` | 12,439 problems with topic/subtopic/concepts/difficulty |
| `data/rejected/amc_rejected.jsonl` | 21 problems that failed cleaning |
| `chroma_db/` | ChromaDB vector index — **currently broken** (see below) |
| `data/generated/approved/approved.jsonl` | Approved generated problems |
| `data/generated/needs_review/needs_review.jsonl` | Approved-with-revisions or SymPy/judge disagreement |
| `data/generated/rejected/rejected.jsonl` | Generated problems that failed verification |
| `data/generated/errors/error.jsonl` | Generation failures (parse errors, API errors) |

---

## Current status

### ChromaDB index is broken — using flat-file fallback

`fsspec` has a broken dist-info on OneDrive causing `chromadb` imports to fail (`No module named 'fsspec.core'`). The pipeline automatically falls back to `_FlatFileRetriever`, which reads `amc_tagged.jsonl` directly and filters by topic+difficulty.

**Known consequence**: the flat-file retriever returns the same top examples every time for a given topic+difficulty, causing generated problems to cluster around similar setups (e.g., all geometry-2 problems involving squares and midpoints). Fixing requires rebuilding the ChromaDB index after resolving fsspec:

```powershell
$env:UV_LINK_MODE="copy"
.\.venv\Scripts\python.exe -m amc_gen.embed --rebuild
```

### Generation pipeline is working

The smoke test (`plans/smoke_test.yaml --until-approved 3`) completed successfully:
- 7 attempts, 4 approved, 3 rejected, 0 errors
- $0.48 total cost
- ~57% approval rate with prompt v2

Approved problems are in `data/generated/approved/approved.jsonl`. Each record includes `prompt_template_version` for traceability.

---

## Key design decisions

### Three-layer verification (verify.py)

1. **Layer 1 — Structural** (no API): choice keys A-E, non-empty/distinct values, answer in A-E, problem 50-3000 chars, solution 100-5000 chars, balanced `$` signs
2. **Layer 2 — SymPy** (no API, optional): evaluates `problem["sympy_check"]` in a sandboxed spawned subprocess, compares to stated answer numerically
3. **Layer 3 — LLM judge** (Claude Opus): independent solve, distractor check, difficulty rating, AMC-level appropriateness check, verbosity check (>800 output tokens flags problem as too hard)

Overall pass = layer_1_ok AND (layer_2_ok in {True, None}) AND layer_3_verdict == 'approve'

Pipeline status mapping:
- `approved`: passed all layers
- `needs_review`: layer_1 ok, but judge said `approve_with_revisions` OR (layer_2 False and judge approved)
- `rejected`: layer_1 ok but judge rejected
- `error`: generation failed (parse error, API error)

### Prompt template versioning (generate.py)

Prompt templates live in `src/amc_gen/prompts/generator_vN.txt` with `<<PLACEHOLDER>>` substitution. `GENERATOR_PROMPT_VERSION = "v2"` in `generate.py` controls which file is loaded. Every generated record carries `"prompt_template_version"` so quality changes can be attributed to specific prompt edits. **Never edit an existing template file — create a new vN+1.**

Current version: **v2** (added 150-word solution cap, 3-minute solvability requirement).

### Tagging taxonomy (tag_problems.py)

Topics are **lowercase**: `algebra`, `geometry`, `number_theory`, `combinatorics`, `probability`, `trigonometry`. The tagged JSONL bypasses `AMCProblem` validation — don't run tagged records through `AMCProblem`.

### ChromaDB metadata constraints

Values must be `str`, `int`, or `float`. Concepts stored as pipe-delimited string: `"concepts_str": "similar triangles|area ratios"`.

### BGE query prefix (retrieve.py)

BGE models require a prefix on **queries** (not documents):
```python
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
```

### JSON extraction (generate.py)

`_extract_json()` uses `json.JSONDecoder().raw_decode()` at every `{` position, collects all valid JSON objects, and returns the **last** one that has all required keys. This handles Claude writing inline LaTeX `\{...\}` or placeholder JSON before the real answer.

### Batch API custom_id sanitization

Batch API only allows `[a-zA-Z0-9_-]` max 64 chars. `tag_problems_batch.py` sanitizes with `_safe_id()` and saves a reverse mapping to `data/processed/.batch_id_map.json`.

---

## Common commands

```powershell
# Generate one problem (inspect prompt, no API call)
$env:PYTHONIOENCODING="utf-8"
.\.venv\Scripts\python.exe scripts/generate_one.py --topic algebra --difficulty 3 --flat --dry-run

# Generate one problem (real API call)
.\.venv\Scripts\python.exe scripts/generate_one.py --topic geometry --difficulty 2 --flat

# Run until N approved problems exist
.\.venv\Scripts\python.exe scripts/generate_bank.py --plan plans/smoke_test.yaml --until-approved 3

# Run a fixed plan
.\.venv\Scripts\python.exe scripts/generate_bank.py --plan plans/balanced_bank.yaml --concurrency 3

# Resume an interrupted run
.\.venv\Scripts\python.exe scripts/generate_bank.py --plan plans/balanced_bank.yaml --resume

# Run tests
.\.venv\Scripts\python.exe -m pytest tests/ -v
.\.venv\Scripts\python.exe -m pytest tests/test_retrieve.py -v   # needs rebuilt ChromaDB index

# Rebuild vector index
$env:UV_LINK_MODE="copy"
.\.venv\Scripts\python.exe -m amc_gen.embed --rebuild

# Tag problems (batch API — cheaper)
.\.venv\Scripts\python.exe -m amc_gen.tag_problems_batch submit --yes
.\.venv\Scripts\python.exe -m amc_gen.tag_problems_batch status
.\.venv\Scripts\python.exe -m amc_gen.tag_problems_batch collect
```

---

## Dependencies (pyproject.toml)

`anthropic`, `chromadb`, `datasets`, `jupyterlab`, `pandas`, `pydantic`, `pytest`, `python-dotenv`, `pyyaml`, `sentence-transformers`, `streamlit`, `sympy`, `tqdm`

---

## .env file

```
ANTHROPIC_API_KEY=sk-ant-...
```

Loaded automatically by `config.py` via `pydantic-settings`.
