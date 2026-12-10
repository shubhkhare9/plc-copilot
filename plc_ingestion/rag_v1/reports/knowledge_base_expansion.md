# PLC Knowledge Base Expansion

## Status

The existing RAG index was incrementally expanded; no new vector database or answer-generation pipeline was created. The current index has **17,705 vectors**. The curated technical/project collection contains **20 unique indexed source files**, up from the audited 10-record starting collection.

The official source catalog is [`../data/official_document_catalog.json`](../data/official_document_catalog.json). The consolidated metadata catalog, generated from the indexed chunk metadata, is [`../data/knowledge_base_manifest.json`](../data/knowledge_base_manifest.json). It records publisher, vendor, PLC family, language, topic, function block, version/date when known, source URL, PDF page numbers, and indexed chunk count. Unknown version/date fields remain empty rather than inferred.

## Categorized inventory

| Category | Document | Indexed source |
|---|---|---|
| Standards and PLC programming | IEC 61131-3 Edition 4.0 preview | `plc_ingestion/rag_v1/data/acquired/plcopen-iec-61131-3-preview.pdf` |
| Standards and PLC programming | PLCopen Software Construction Guidelines | `plc_ingestion/rag_v1/data/acquired/plcopen-software-construction-guidelines.html` |
| Standards and PLC programming | Creating PLCopen-Compliant Function Block Libraries | `plc_ingestion/rag_v1/data/acquired/plcopen-function-block-library-guidelines.pdf` |
| Standards and PLC programming | PLCopen IEC 61131-3 programming languages (local source summary) | `plc_ingestion/rag_v1/data/external/plcopen_iec61131_3.md` |
| Vendor programming | Programming Guideline for S7-1200/1500 | `plc_ingestion/rag_v1/data/acquired/siemens-s7-1200-s7-1500-programming-guideline.pdf` |
| Vendor programming | MELSEC iQ-R Programming Manual (Program Design) | `plc_ingestion/rag_v1/data/acquired/mitsubishi-iq-r-program-design.pdf` |
| Function blocks and timers | CODESYS Standard Library TON (local source summary) | `plc_ingestion/rag_v1/data/external/codesys_ton.md` |
| Function blocks and timers | Siemens S7-1200 timer instructions (local source summary) | `plc_ingestion/rag_v1/data/external/siemens_s7_1200_timers.md` |
| Industrial communication | MODBUS Application Protocol Specification | `plc_ingestion/rag_v1/data/acquired/modbus-application-protocol.pdf` |
| Industrial communication | PROFINET System Description | `plc_ingestion/rag_v1/data/acquired/profinet-system-description.pdf` |
| Industrial communication | PROFINET Commissioning Guideline | `plc_ingestion/rag_v1/data/acquired/profinet-commissioning-guideline.pdf` |
| Industrial communication | PROFINET Design Guideline | `plc_ingestion/rag_v1/data/acquired/profinet-design-guideline.pdf` |
| Industrial communication | PROFINET Installation Guideline | `plc_ingestion/rag_v1/data/acquired/profinet-installation-guideline.pdf` |
| Industrial communication | EtherNet/IP Technology Overview (ODVA Publication 138) | `plc_ingestion/rag_v1/data/acquired/odva-ethernet-ip-overview.html` |
| Industrial OT | Guide to Operational Technology Security (NIST SP 800-82 Rev. 3) | `plc_ingestion/rag_v1/data/acquired/nist-ics-security-guide-rev3.pdf` |
| Industrial applications | Pressure-Controlled Pumps | `plc_ingestion/rag_v1/data/acquired/siemens-pressure-controlled-pumps.pdf` |
| Industrial applications | Monitoring of Centrifugal Pumps using PumpMon | `plc_ingestion/rag_v1/data/acquired/siemens-pumpmon-application.pdf` |
| Project engineering reference | Conveyor notes | `examples/week9/docs/equipment/conveyor_notes.txt` |
| Project engineering reference | Instrument index | `examples/week9/docs/instrument_index.md` |
| Project engineering reference | Tank-level control | `examples/week9/docs/process/tank_level_control.md` |

The collection has 12 PDFs, two downloaded HTML documents, three locally authored source summaries, and three project engineering references. The IEC file is a public **preview**, not the complete normative IEC standard. The CODESYS TON and Siemens timer notes are locally authored summaries with source URLs; they are not the original vendor manuals. The Siemens timer note has no source-manual page citation because the linked PDF could not be fetched.

Downloaded PDFs retain extracted page numbers and sections where the source exposes them. HTML sources retain headings and section content but have no PDF page numbers. Citations are only emitted from metadata present on each indexed chunk.

## Collection outcome

The catalog contains 27 records. The attempted acquisition outcomes were:

| Outcome | Count | Notes |
|---|---:|---|
| Downloaded and indexed | 14 | 12 PDFs and two HTML documents; ten were additions in this expansion |
| Blocked by publisher robots.txt | 8 | Six CODESYS pages, Siemens S7-1200 G2 manual, and Rockwell Logix 5000 manual |
| Over the collector's 30 MiB limit | 2 | Mitsubishi CPU Application and Module Configuration manuals |
| Not fetched / access-check-only | 3 | Commercial IEC standard, existing PLCopen summary metadata, and Siemens system manual access check |

The acquired files and provenance sidecars remain in `plc_ingestion/rag_v1/data/acquired/`. [`../data/acquired/acquisition_report.json`](../data/acquired/acquisition_report.json) reconciles downloaded files with their sidecars and records blocked/size-limited outcomes from the catalog. Original vendor documents remain local for indexing and are not redistributed by this report.

The collector report itself is excluded from document ingestion. Five stale chunks representing that operational JSON report were removed during the incremental rebuild; the document corpus is therefore not polluted by collection status text.

## Indexing and retrieval

- Index: **17,705 vectors**, 384 dimensions, `all-MiniLM-L6-v2`, FAISS index plus the existing exact-NumPy RAG adapter.
- The normal dense + BM25 reciprocal-rank fusion path was retained.
- The incremental build added 3,072 new vectorized chunks; unchanged vectors were reused.
- The PDF loader needed the `pypdf[crypto]` optional extra to extract the PROFINET design PDF. Image-only PDFs still require OCR.

## Evaluation

The reproducible 30-question test set is [`../evaluation/knowledge_base_expansion_questions.jsonl`](../evaluation/knowledge_base_expansion_questions.jsonl). Detailed top-five results, evidence excerpts, source files, page/section metadata, and timings are in [`knowledge_base_expansion_evaluation.json`](./knowledge_base_expansion_evaluation.json).

| Measure | Result |
|---|---:|
| Questions | 30 |
| Supported questions with expected source in top 5 | 22 / 26 (84.6%) |
| Mean retrieval latency | 45.29 ms |
| Median retrieval latency | 33.28 ms |
| Category hit rate | Standards/ST 5/5; function blocks 4/4; timers 3/5; communications/OT 7/8; applications/project references 3/4 |
| Deliberate coverage-gap questions | 4 |

Three timer/pump questions returned no results at the existing high-confidence cosine cutoff. The PROFINET installation question retrieved related cabling evidence from the design and commissioning manuals, but not the specifically expected installation guide in the top five. These misses are preserved in the per-question report rather than hidden by changing the existing retrieval pipeline.

The existing 36-question development benchmark was also run after index expansion: Precision@5 **0.200**, Recall@5 **0.592**, MRR **0.778**, Hit Rate@5 **0.861**, and mean latency **64.20 ms**. The archived pre-expansion report recorded 0.289 / 0.746 / 0.912 / 0.972 and 25.73 ms on a 14,451-vector snapshot. This is not a fully controlled before/after comparison: the archived report used an earlier index snapshot and the current run corrected stale timer-evidence labels. The expanded corpus has more evidence but retrieval relevance on the legacy set needs further tuning.

### Evidence and answer-generation check

For **“In the MELSEC iQ-R program design manual, how does a function block differ from a function?”**, the top evidence was page 23, section 3.3, “Function Blocks (FB)” of the Mitsubishi manual. It states that a function block can retain variable values and use those values in later processing. The retrieved citation is `[S1]` in [`knowledge_base_generation_check.json`](./knowledge_base_generation_check.json), with the source URL and exact page/section metadata.

No generated answer is presented: the one local Ollama check returned `api_error` after a five-second timeout because `http://127.0.0.1:11434` was unavailable. The answer field is null and the retrieved evidence remains available. No hosted provider was used, and no answer correctness or abstention rate is claimed.

## Remaining gaps

- The full normative IEC 61131-3 standard was not downloaded; the index has preview material and PLCopen's public overview.
- CODESYS official timer/counter/trigger pages were blocked by robots.txt; the existing TON local summary is not a substitute for their full manuals.
- The Siemens S7-1200 G2 and Rockwell Logix 5000 manuals were blocked by robots.txt. Vendor-specific answers for those documents must state that the corresponding source is unavailable.
- Two large Mitsubishi CPU/module manuals exceed the collector limit and were not indexed.
- Dedicated authoritative sources are still needed for water-treatment dosing, milk pasteurisation, SCADA/HMI fundamentals, and detailed CTU/CTD/CTUD semantics.
- Timer and pump query retrieval needs further tuning; current answer generation needs a reachable local Ollama service before generated-answer validation can be completed.
