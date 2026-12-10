# Existing PLC Intelligence Copilot — Integration Inventory

## Existing architecture

| Existing module | Current functionality | Location | Reuse / integration |
|---|---|---|---|
| Structured Text parser | Deterministic lexer, AST parser, declarations, assignments, conditions, function blocks, timers/counters, ST and PLCopen/GEB graph parsing | `app/plc_parser_core.py` | Reused directly; wrapping modules add Ladder-specific extraction and unified IR normalization |
| Parser demo | Local browser parser, Knowledge Model, ST/XML upload | `app/plc_demo.py`, `app/plc_demo.html` | Preserved on port 8001 |
| Dense/BM25/RRF retrieval | Dense cosine retrieval, BM25, exact identifier matching, RRF fusion | `app/plc_semantic_search.py`, `plc_ingestion/rag_v1/pipeline.py`, `plc_ingestion/rag_v1/hybrid_pipeline.py` | Reused without replacing or rebuilding retrieval |
| Knowledge Graph | JSONL graph entities and relationships with bounded traversal | `plc_ingestion/knowledge_graph_v1/`, `plc_ingestion/rag_v1/graph_retrieval.py` | Reused as the only graph database |
| Hybrid RAG chatbot | Retrieval evidence, graph evidence, context assembly, optional OpenRouter/Ollama generation | `app/plc_hybrid_rag_demo.py`, `plc_ingestion/rag_v1/pipeline.py`, `plc_ingestion/rag_v1/hybrid_pipeline.py` | Reused by unified APIs; answer-generation behavior is unchanged |
| Graph demo | Standalone graph search and relationship display | `app/plc_graph_demo.py` | Preserved on port 8002 |
| Dense search demo | Standalone dense/BM25 comparison | `app/plc_semantic_search.py` | Preserved on existing demo port |
| Parser graph builder | Grounded entity/relationship model for a parsed record | `app/plc_demo.py` | Reused for demo-level parsed source entities |
| Tests | Parser, retrieval, hybrid RAG, answer validation, document ingestion | `tests/` | Extended with Ladder, IR, workspace and integration tests |

## Audit findings

- Existing ST parsing is implemented and rule-based in `plc_parser_core.py`.
- PLCopen XML and GEB/FBD XML graph parsing already exists in the parser core.
- A browser parser is available at `app/plc_demo.py` on port 8001.
- Hybrid retrieval and knowledge graph retrieval are already implemented and can be reused directly.
- LLM generation is optional and retrieval remains independent of provider availability.
- There are multiple standalone demo servers instead of one unified application shell.
- The repository does not have persistent project workspaces; demo artifacts are filename-based under `parsed_v2/demo`.
- Ladder extraction is embedded in graph parsing but has no dedicated validated Ladder module or project JSON/export API.
- There is no common normalized PLC IR module yet.

## Implemented in this integration

- Added a dedicated Ladder wrapper for validated PLCopen XML and GEB XML exports in `app/plc_ladder_parser.py`.
- Added Unified PLC IR for ST and Ladder sources in `app/plc_unified_ir.py`.
- Added persistent, isolated workspaces in `app/plc_project_workspace.py`.
- Added one unified application shell and APIs in `app/plc_unified_app.py` and `app/plc_unified.html`.
- Preserved existing ST, hybrid RAG, knowledge graph and LLM/answer-generation modules.
- Added launcher `scripts/run_unified_copilot.sh` and unified-platform tests.

## Implementation approach

1. Add a dedicated Ladder parser wrapper around existing PLCopen/GEB support.
2. Add a unified IR model that normalizes ST and Ladder structures while preserving source-language details.
3. Add persistent project workspaces and API routes.
4. Add a unified application shell that invokes existing parser, graph, and RAG modules.
5. Keep existing demo servers and working retrieval contracts unchanged.
6. Extend tests for unsupported formats, equivalent logic, validation, workspace isolation and RAG regressions.
