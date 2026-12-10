# PLC RAG Pipeline V1.1

## Reused Week 10 components

- 2,556 source chunks and their 384-dimensional `all-MiniLM-L6-v2` embeddings.
- Saved FAISS `IndexFlatIP` and exact NumPy vectors.
- Existing hybrid retriever in `app/plc_semantic_search.py` (dense cosine + BM25 reciprocal-rank fusion).
- Existing Week 9 comments, engineering-documentation chunks, and extracted entity descriptions already represented in that index.

Week 13 stores a separate combined index under `index/`, leaving Week 10 outputs unchanged. The current build contains 17,705 vectors, including 1,133 reused Week 10 vectors and the acquired official documentation. It adds token-safe splits for overlength content. Re-ingestion refreshes source/type pairs, uses stable chunk IDs, and reuses embeddings for unchanged chunks. The curated knowledge base currently indexes 20 distinct source files: 12 PDFs, two downloaded HTML documents, three locally authored source summaries, and three project engineering references.

## Sources and provenance

Three concise, locally authored external-source notes are under `data/external/`;
they are summaries, not source manuals. The official acquisition catalog is
`data/official_document_catalog.json`; it tracks source identity, publisher,
vendor, version/date when verified, technical scope, and collection/access
status. The indexed expansion includes IEC 61131-3 preview material, PLCopen
guidelines, Mitsubishi MELSEC iQ-R and Siemens S7-1200/1500 programming
references, Modbus, PROFINET, EtherNet/IP, NIST OT security, and Siemens pump
applications. The IEC preview is not the full normative standard. The
acquisition report records 14 downloaded documents, eight sources blocked by
robots.txt, and two PDFs over the 30 MiB collector limit; three catalog entries
are intentionally not fetched or remain access-check-only.

Collect only the explicitly enabled HTTPS sources, then incrementally refresh
the existing RAG index:

```bash
.venv/bin/python scripts/acquire_official_docs.py
.venv/bin/python -m plc_ingestion.rag_v1.build_index
```

The collector checks `robots.txt`, follows only allowlisted HTTPS redirects,
limits document size, avoids duplicate canonical URLs, writes provenance
sidecars, and records blocked/error responses in
`data/acquired/acquisition_report.json`. A failed or restricted download is
reported rather than silently treated as collected. HTML extraction retains
headings, code, lists and tables; PDF extraction preserves page numbers. The
index builder skips metadata sidecars and the acquisition report, and indexes
source metadata with each chunk. Dense and BM25 rankings are combined by RRF; verified source authority
breaks exact-score ties without adding incomparable raw scores. Vendor-specific
questions do not treat a different vendor's manual as authoritative evidence.
Knowledge-graph/document links are emitted only when
an indexed source explicitly declares the exact function-block name. Downloaded
source files are for local indexing; redistribution remains subject to each
publisher's terms.

Graph retrieval is query-aware: dependency, identifier, PLC logic, and entity
relationship questions use the existing knowledge graph, while straightforward
technical-documentation questions skip graph loading and traversal. Graph
matching uses an in-memory term-to-node index, ignores overly common terms when
choosing identifier candidates, and bounds neighbor expansion.
Hybrid results remove exact duplicate passage text, context assembly preserves
the strongest copy, and answer source footers group chunks from the same
document/page reference.

Timer evidence distinguishes standard non-retentive TON (IN falling edge resets
Q and ET) from Siemens TONR (elapsed time accumulates across timing periods
until its R input resets it). TONR-specific answers require matching TONR
documentation evidence; unsupported behavior is withheld or reported as
insufficient evidence.

The local source notes are:

- CODESYS Standard Library TON: <https://content.helpme-codesys.com/en/libs/Standard/3.5.22.0/Timer/TON.html>
- Siemens S7-1200 System Manual timer instructions, 04/2012, A5E02486680-06: <https://support.industry.siemens.com/cs/attachments/download/36932465/s71200_system_manual_en-US_en-US.pdf>
- PLCopen IEC 61131-3 overview: <https://www.plcopen.org/standards/logic/iec-61131-3/>

They are locally authored summaries, not downloaded or copied source manuals. Their metadata records source URL, title, publisher, version, document section and attribution. The CODESYS and PLCopen notes were checked against their cited pages; Siemens' official indexed manual text was checked, while direct PDF fetch was unavailable (403). No separate license is claimed for these summaries; source materials remain subject to their publishers' terms.

## Build and query

```bash
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m plc_ingestion.rag_v1.build_index --reset
.venv/bin/python -m plc_ingestion.rag_v1.evaluate
.venv/bin/python -m plc_ingestion.rag_v1.workflow_checks
.venv/bin/python -m plc_ingestion.rag_v1.evaluate_holdout
.venv/bin/python -m plc_ingestion.rag_v1.report
.venv/bin/python app/plc_rag_demo.py
```

The builder accepts files or directories for PDF, TXT, Markdown, HTML, CSV, Structured Text, JSON and JSONL. It preserves ST POU/VAR/control-flow blocks, Markdown/HTML headings, PDF page numbers, CSV headers, JSONL records, and parser POU summaries. Text chunks use stable IDs. PDF extraction uses `pypdf[crypto]`; image-only/scanned PDFs require prior OCR.

The builder measures content with the model's full, untruncated fast tokenizer. It splits overlength chunks at line, statement or whitespace boundaries, preserves every source character and source metadata, and reuses vectors for chunks that did not need repair. Current maximum input length is 254 tokens against the model's 256-token sequence limit; zero indexed chunks exceed the limit. PLC POU and variable metadata remain attached to split chunks.

V1.1 retrieval adds exact matching for PLC identifiers and tag names, program-name metadata matching/filtering, a 55/45 dense/BM25 reciprocal-rank blend and a small exact-match boost. It caps repeated results from the same source file. The RAG adapter uses exact NumPy cosine search because FAISS crashed when called with this Python/macOS embedding stack; the Week 10 demo keeps its existing FAISS route.

Without `--reset`, the builder opens the current Week 13 index, refreshes only the source/type pairs supplied, and repairs any overlength chunks. Use `--reset` to start again from Week 10 vectors and the sources supplied to that invocation. Use `--help` for source path options.

The retriever returns chunk text, similarity, source type, source file, parser program name, section, page, URL and chunk ID. `pipeline.answer_question` returns retrieval results independently from generation. Answer generation uses local Ollama by default. Set `LLM_PROVIDER=ollama`, `OLLAMA_BASE_URL=http://127.0.0.1:11434`, and `OLLAMA_MODEL=qwen2.5:3b` in `.env`, start Ollama, and pull the model locally. The adapter requests evidence-only answers with citations, removes invalid citation IDs, attaches citations to uncited sentences only when they match retrieved text, and appends a deterministic source list. The Hybrid RAG path classifies broad query intent, gates evidence before generation, rejects unrequested PLC code, and abstains if no relevant evidence remains. Set `LLM_PROVIDER=openai` to use the optional hosted Responses API fallback. Use `generate=False` to skip generation.

### Local answer generation with Ollama

The RAG demos use Ollama by default. Install and start Ollama, then pull the configured model:

```bash
brew install ollama
ollama serve
ollama pull qwen2.5:3b
```

`OLLAMA_BASE_URL`, `OLLAMA_MODEL`, `OLLAMA_TIMEOUT_SECONDS`, `OLLAMA_NUM_PREDICT`, and `OLLAMA_KEEP_ALIVE` can be set in `.env`. To use the previous hosted provider, set `LLM_PROVIDER=openai` and provide its OpenAI-compatible settings. Retrieval still works when Ollama is stopped; answer generation returns a local setup error and leaves the retrieved evidence available.

## Retrieval evaluation

`evaluation/evaluation_questions.jsonl` contains 36 questions across PLC code, variable identification, timers/function blocks, PLC documentation, industrial tags, and multi-source questions. Each query stores manually defined source/phrase evidence and the matching chunk IDs resolved against the real index. `evaluation/evaluation_results.jsonl` contains the ranked IDs and per-query metrics. The aggregated `reports/retrieval_evaluation.json` is generated by execution; do not edit its metric values by hand.

The original V1 results are retained in `reports/v1_baseline_retrieval_evaluation.json`. The archived pre-expansion V1.1 development benchmark at k=5 measured Precision 0.289, Recall 0.746, MRR 0.912, and Hit Rate 0.972; mean retrieval latency was 26 ms. After this expansion, the 17,705-vector index measured Precision 0.200, Recall 0.592, MRR 0.778, Hit Rate 0.861, and mean latency 64 ms on the same 36-question development set. This historical comparison is not fully controlled: the archived report used a different index snapshot and one stale evidence phrase was corrected before the current run.

`evaluation/knowledge_base_expansion_questions.jsonl` adds 30 source-oriented queries. Run it with `.venv/bin/python -m plc_ingestion.rag_v1.evaluate_knowledge_base_expansion`; detailed evidence, source metadata, and the 5-result retrieval coverage are written to `reports/knowledge_base_expansion_evaluation.json`. The current run found the expected source for 22 of 26 supported questions (84.6%); four deliberate coverage-gap questions are included separately. This is retrieval coverage, not an answer-accuracy score. Local answer generation was unavailable during validation because Ollama did not respond; no generated-answer quality is claimed. See `reports/knowledge_base_expansion.md` for the curated inventory and acquisition/evaluation limitations.

`evaluate_holdout.py` runs a separately authored 18-question holdout, three questions per category. It is kept separate from tuning; its current metrics are in `reports/holdout_evaluation.json`. `workflow_checks.py` runs the eight requested task queries and records retrieved passages, evidence hits, source metadata, and generation status in `reports/workflow_checks.json`.

Both evaluation sets are small and authored against known project sources. The holdout is independent at the question/tuning level, not a broad external benchmark. Retrieval metrics do not assess generated answer correctness. Treat results as navigation to evidence, not as a substitute for vendor manuals or engineering review.
