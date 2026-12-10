# PLC Code Explainer and Parsing Project

This workspace contains the PLC Parser V2, a local browser demo, analysis and ingestion notebooks, and the PLC code datasets used by the project.

## Clone the repository

Clone with submodules to include the ESBMC PLC benchmark suite:

```bash
git clone --recurse-submodules https://github.com/<your-github-user>/plc-copilot.git
cd plc-copilot
```

The large raw PLC corpus, local workspaces, credentials, and locally acquired third-party documents are not published. Keep your local `plc_ingestion/raw/` data in place when running ingestion notebooks. A clone includes the parser outputs and retrieval artifacts used by the demos.

## Project layout

```text
app/                         Browser demo and reusable parser module
benchmarks/                  ESBMC PLC benchmark suite
examples/                    Small PLC examples used by the demo
notebooks/                   Parser and entity-relationship notebooks
plc_ingestion/
  raw/                       Original source datasets
  normalized/                Normalized data and manifests
  parsed/                    Earlier parsed dataset outputs
  parsed_v2/                 PLC Parser V2 data, reports, and demo JSON
  knowledge_graph_v1/        PLC Knowledge Graph V1 nodes, relationships, and summary
  notebooks/                 Dataset ingestion notebooks
scripts/                     Build, ingest, and launch scripts
notebooks/week11/            Knowledge graph schema/design and implementation notebooks
```

The raw dataset remains under `plc_ingestion/raw`; it is large, so keep it in place when running the ingestion notebooks. Generated parser outputs remain under `plc_ingestion/parsed_v2`.

## Run the browser demo

From the project root:

```bash
./scripts/run_demo.sh
```

Or run it directly:

```bash
python3 app/plc_demo.py
```

Open `http://127.0.0.1:8001`. The demo uses the project parser and dataset, and accepts Structured Text plus PLCopen/GEB XML exports for Ladder/FBD.

The demo uses only the Python standard library. The notebooks use additional packages listed in `requirements.txt`. Install them into the project virtual environment with:

```bash
.venv/bin/python -m pip install -r requirements.txt
```

Some ingestion notebook cells run specifically in Google Colab. OCR cells also require the system Tesseract executable in addition to the Python package.

## Notebooks

- `notebooks/PLC_Parser_V2.ipynb` — parser development and V2 dataset generation.
- `notebooks/PLC_Entities_Relationships.ipynb` — entity and relationship extraction from V2 parsed output.
- `notebooks/week11/PLC_Knowledge_Graph_Schema_Design.ipynb` — Week 11 design deliverable: graph schema, node/edge catalog, provenance, and query patterns.
- `notebooks/week11/PLC_Knowledge_Graph_V1.ipynb` — implementation notebook that builds the graph files from Parser V2 and engineering NLP outputs.
- `notebooks/week11/PLC_Graph_Query_Demo.ipynb` — implementation demo for exploring graph nodes and documentation evidence from JSONL.
- `notebooks/week11/PLC_Neo4j_Setup_Ingestion.ipynb` — implementation extension for Neo4j setup, graph ingestion, and Cypher queries.
- `plc_ingestion/notebooks/` — original and revised dataset ingestion notebooks.

### Week 11 design and implementation extensions

**Week 11's main deliverable is PLC Knowledge Graph Schema and Graph Design:** [PLC_Knowledge_Graph_Schema_Design.ipynb](notebooks/week11/PLC_Knowledge_Graph_Schema_Design.ipynb). It defines node types, relationships, direction, properties, provenance, identity rules, and query patterns.

The graph builder, JSONL query demo, and Neo4j setup/import notebooks are implementation extensions that apply the schema. To run the Neo4j extension, create `.env` from `.env.example`, set `NEO4J_PASSWORD`, and start Neo4j with `docker compose up -d`. Build graph files if needed with `python3 scripts/build_knowledge_graph_v1.py`, then ingest them with `python3 scripts/ingest_knowledge_graph_neo4j.py`. Neo4j Browser is at `http://localhost:7474`; Bolt is at `bolt://localhost:7687`.

The parser core used by the browser demo is `app/plc_parser_core.py`; the V2 notebook remains the parser research/source notebook.

## Unified PLC Intelligence Copilot

Launch the single unified application shell at `http://127.0.0.1:8012`:

```bash
./scripts/run_unified_copilot.sh
```

The unified app integrates project workspaces, Structured Text parsing, supported PLCopen/GEB Ladder parsing, entity/relationship inspection, the existing hybrid RAG retrieval and the existing Knowledge Graph. It preserves the standalone demos:

- Code Parser: `http://127.0.0.1:8001`
- Knowledge Graph: `http://127.0.0.1:8002`
- Hybrid RAG: `http://127.0.0.1:8004`
- Unified Copilot: `http://127.0.0.1:8012`

Project workspaces are isolated under `plc_ingestion/workspaces/`. Ladder support is intentionally limited to validated PLCopen XML and GEB XML formats already supported by `app/plc_parser_core.py`; proprietary or plain `.ld` exports return an explicit unsupported-format result.

## PLC Knowledge Graph V1 and Graph Query Demo

Build the graph files from the existing Parser V2 entity/relationship JSONL and Week 9 engineering NLP outputs:

```bash
python3 scripts/build_knowledge_graph_v1.py
```

The build includes the existing `Motor_Control.knowledge_model.json` in addition to corpus entities, so the condition, `Motor_1` assignments, TON invocation and `Motor_Running` assignment are explorable. It retains the Week 9 exact normalized-name linking policy; it does not infer physical I/O roles.

### Native macOS setup (Homebrew)

Neo4j Community Edition can run as a local Homebrew service. Install Neo4j and the project dependencies:

```bash
brew install neo4j
.venv/bin/python -m pip install -r requirements.txt
```

Before Neo4j's first start, set an initial password and store it in the ignored `.env` file. This command generates a unique password and restricts `.env` to the current user:

```bash
python3 - <<'PY'
from pathlib import Path
import secrets, subprocess
p = Path('.env')
password = secrets.token_urlsafe(32)
values = {'NEO4J_URI':'bolt://localhost:7687','NEO4J_USER':'neo4j','NEO4J_DATABASE':'neo4j','NEO4J_PASSWORD':password}
p.write_text(''.join(f'{k}={v}\n' for k,v in values.items()))
p.chmod(0o600)
subprocess.run(['/opt/homebrew/opt/neo4j/bin/neo4j-admin','dbms','set-initial-password',password],check=True)
PY
brew services start neo4j
```

If the database has already started, change its password with Neo4j Browser or Cypher Shell and update `.env` to match. Check the connection and ingest the graph with:

```bash
.venv/bin/python scripts/check_neo4j.py
.venv/bin/python scripts/ingest_knowledge_graph_neo4j.py
```

### Docker alternative

Alternatively, copy `.env.example` to `.env`, replace the sample password with a unique value, and start Compose:

```bash
cp .env.example .env
docker compose up -d
```

Keep `.env` private; it is git-ignored. Neo4j Browser is at `http://localhost:7474` and Bolt is at `bolt://localhost:7687`. Ingestion is repeatable and uses `MERGE` with stable IDs:

```bash
python3 scripts/ingest_knowledge_graph_neo4j.py
```

The script verifies connectivity and writes `plc_ingestion/knowledge_graph_v1/neo4j_ingestion_report.json` with per-type counts and skipped-record counts. If the database is unavailable, the generated JSONL remains usable for offline exploration.

Launch the graph query browser at `http://127.0.0.1:8002` with:

```bash
./scripts/run_graph_demo.sh
```

It provides program/variable/function-block listings, search, one-hop connected entities, and bounded multi-hop neighborhoods with source properties. Queries operate on generated graph JSONL and therefore work without a running Neo4j service. The existing parser demo remains at port 8001.

## Week 10 — Semantic-search evaluation

The original 12-query evaluation remains in `plc_ingestion/semantic_search/evaluation_summary.json`; its current labels cap Precision@5 at 0.333. The separately versioned seven-query evaluation mixes broader multi-evidence questions with targeted checks, uses content-reviewed relevance labels, and preserves a fixed denominator of five:

```bash
.venv/bin/python scripts/evaluate_semantic_search_v2.py
```

It writes `evaluation_queries_v2.jsonl`, `evaluation_results_v2.jsonl`, and `evaluation_summary_v2.json` beside the Week 10 search index. The current v2 result is Precision@5 **0.771** versus **0.600** for dense-only retrieval, with a reviewed-label ceiling of **0.800**. This score uses a different query scope and must not be compared as though the original benchmark improved.

## Hybrid RAG prototype

The local hybrid prototype compares **independent dense cosine** and **BM25 sparse** rankings over the Week 13 PLC chunk index at `plc_ingestion/rag_v1/index/`. Their ranked lists are merged by stable `chunk_id` using symmetric Reciprocal Rank Fusion (`RRF k=60`); similarity and BM25 scores are retained as diagnostics, not added together. Existing exact PLC identifier matching in the Week 13 retriever remains available. The RRF result and the knowledge-graph result are separate evidence channels. The hybrid path classifies broad query intent, annotates each raw result with a relevance decision, and only sends admitted evidence to generation. If evidence does not cover the query, it abstains.

The graph channel searches the generated Knowledge Graph V1 JSONL, gives exact PLC identifier/name matches preference, expands bounded relationships, and retains graph/source provenance. Context assembly sends only relevance-admitted RRF passages, graph evidence, and related documents to the citation-grounded answer generator. The model answer is checked for citation support, query relevance, and unrequested PLC code, with one bounded retry. The UI's debugging report shows the original query, classified intent, ranked Dense/BM25/RRF/Graph results with text and scores, final evidence, answer, and validation status. Neo4j is not required.

The Week 13 corpus includes reference notes for TON timers and project engineering examples, but does not currently document PLC hardware manufacturing stages or their quality checks. For that manufacturing question, the prototype reports insufficient documentation instead of treating generated PLC control-program prompts as manufacturing evidence.

The browser presents document passages as readable source cards and graph results as entity summaries with descriptions and relationship labels; the full structured context is available in a collapsed inspector.

```bash
./scripts/run_hybrid_rag_demo.sh
```

Open `http://127.0.0.1:8004`. Retrieval works without model credentials. Answer generation uses local Ollama by default (`LLM_PROVIDER=ollama`, `OLLAMA_MODEL=qwen2.5:3b`). Install Ollama, start its local server, and pull the configured model before use:

```bash
brew install ollama
ollama serve
ollama pull qwen2.5:3b
```

An OpenAI-compatible hosted fallback remains available by setting `LLM_PROVIDER=openai` and configuring `OPENAI_API_KEY`, `OPENAI_BASE_URL`, and `OPENAI_MODEL`. Retrieval and assembled context remain in the API response if local generation fails.

Run the focused checks with:

```bash
.venv/bin/python -m unittest discover -s tests -p 'test_hybrid_rag.py' -v
.venv/bin/python -m unittest discover -s tests -p 'test_rag_v1.py' -v
```

## Week 13 — RAG Pipeline V1.1 and Retrieval Evaluation

V1.1 improves the existing Week 13 RAG implementation in place. The separate `plc_ingestion/rag_v1/index/` currently contains 17,705 vectors, including Week 10 vectors, Parser V2 summaries, Week 9 engineering records, three attributed technical notes, and the curated document expansion. Week 10 outputs remain unchanged. Unaffected vectors are reused; overlength chunks are split and only new child chunks are embedded. Retrieval adds exact PLC identifier/tag matching, program-name metadata filtering and an adjusted dense/BM25 blend. The RAG adapter uses exact NumPy cosine search; the Week 10 demo retains its original FAISS path.

Install dependencies and build the Week 13 index from the project root:

```bash
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m plc_ingestion.rag_v1.build_index --reset
```

The default build uses `plc_ingestion/parsed_v2/plc_parsed_v2.jsonl`, Week 9 engineering relationships, and `plc_ingestion/rag_v1/data/external/`. Add additional PDF, TXT, Markdown, CSV, ST, JSON or JSONL files by passing paths to the builder. Re-run without `--reset` to add new sources incrementally; use `--reset` to rebuild from Week 10 plus the supplied/default sources. PDF extraction uses `pypdf[crypto]`; scanned PDFs need OCR before ingestion. Original vendor documents are not redistributed in this project: locally authored notes are concise, source-linked summaries, with source URLs in the chunk metadata.

Run the original 36-question comparison, the eight task-specific checks, the independent holdout, and open the RAG demo:

```bash
.venv/bin/python -m plc_ingestion.rag_v1.evaluate
.venv/bin/python -m plc_ingestion.rag_v1.evaluate_knowledge_base_expansion
.venv/bin/python -m plc_ingestion.rag_v1.workflow_checks
.venv/bin/python -m plc_ingestion.rag_v1.evaluate_holdout
.venv/bin/python -m plc_ingestion.rag_v1.report
.venv/bin/python app/plc_rag_demo.py
```

Open `http://127.0.0.1:8003`. Retrieval works without an LLM credential. Answer generation uses local Ollama by default. Copy `.env.example` to `.env`, start Ollama, and pull the configured model; use `LLM_PROVIDER=openai` only if you want the optional hosted Responses API path. Both paths validate citation IDs and append source details.

The same 36-question development set at k=5 now measures Precision 0.289, Recall 0.746, MRR 0.912, and Hit Rate 0.972; mean retrieval latency is about 26 ms. Original Week 13 results are preserved under `plc_ingestion/rag_v1/reports/v1_baseline_*`. The new 18-question holdout is reported separately in `holdout_evaluation.json`; the eight requested end-to-end checks are in `workflow_checks.json`. Chunking now records no inputs above 254 content tokens (the encoder's 256-token limit includes special tokens). These are small authored benchmarks; answer quality and safety were not independently evaluated.
