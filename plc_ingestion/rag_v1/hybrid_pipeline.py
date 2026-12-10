"""Hybrid vector and knowledge-graph retrieval for the local PLC RAG prototype."""
from __future__ import annotations

import time
import logging
import re
from typing import Any

from app import plc_semantic_search
from plc_ingestion.rag_v1 import graph_retrieval, pipeline

RRF_K = 60
logger = logging.getLogger(__name__)

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "does", "for", "from",
    "how", "in", "is", "it", "might", "of", "on", "or", "the", "to", "what",
    "when", "which", "why", "with", "work", "works", "explain", "main", "each",
    "user", "question", "plc", "system",
}
_INTENT_TERMS = {
    "manufacturing_process": {"manufacturing", "manufacture", "stage", "stages", "quality", "check", "checks", "inspection", "inspect", "assembly", "production", "process"},
    "plc_programming": {"structured", "text", "program", "programming", "code", "function", "block", "timer", "ton", "delay", "preset", "elapsed", "input", "output"},
    "technical_documentation": {
        "structured", "text", "timer", "ton", "delay", "preset", "elapsed",
        "input", "output", "reset", "function", "block", "ctu", "ctd",
        "ctud", "tof", "tp", "r_trig", "f_trig", "counter", "plcopen",
        "standard", "guideline", "modbus", "profinet", "communication",
        "protocol", "scada", "hmi", "sensor", "actuator", "data", "type",
        "variable", "declaration", "iec",
    },
    "troubleshooting": {"motor", "start", "command", "fail", "failure", "fault", "stop", "emergency", "interlock", "contactor", "feedback", "power", "overload", "reset"},
    "equipment_control_logic": {"motor", "start", "stop", "command", "emergency", "interlock", "contactor", "feedback", "running", "status", "condition"},
    "knowledge_graph": {"sensor", "sensors", "pump", "associated", "association", "relationship", "related", "instrument", "transmitter", "equipment", "tag"},
}
_QUERY_EXPANSIONS = {
    "manufacturing_process": "manufacturing assembly production stages quality inspection checks",
    "technical_documentation": "TON timer turn-on delay function block IN PT Q ET preset elapsed rising edge falling edge reset",
    "troubleshooting": "motor start interlock emergency stop fault contactor feedback overload",
    "equipment_control_logic": "motor start stop command emergency stop contactor feedback running status conditions",
    "knowledge_graph": "sensor pump instrument transmitter equipment entity relationship connected",
}
_SOURCE_AUTHORITY_PRIORITY = {
    "official_standard": 5,
    "official_standards_organization": 4,
    "official_vendor_manual": 3,
    "official_vendor_documentation": 2,
    "official_industry_organization": 1,
}
_GENERIC_DOCUMENTATION_TERMS = {
    "application", "block", "communication", "data", "function", "iec",
    "language", "languages", "plcopen", "programming", "protocol", "standard",
    "type",
}
_PLC_FUNCTION_BLOCKS = {
    "TON", "TONR", "TOF", "TP", "CTU", "CTD", "CTUD",
    "SR", "RS", "R_TRIG", "F_TRIG",
}
_TECHNICAL_DOMAINS = {"modbus", "profinet", "scada", "hmi"}
_GRAPH_QUERY_PATTERNS = (
    r"\bdependenc(?:y|ies)\b", r"\brelationship(?:s)?\b",
    r"\bconnected\b", r"\bconnection(?:s)?\b", r"\bassociated\b",
    r"\bexecution flow\b", r"\bcall graph\b", r"\bcalls?\b",
    r"\bused by\b", r"\breferences?\b", r"\bwhich variables\b",
    r"\bwhat variables\b", r"\bfunction.block connections?\b",
    r"\bcontrols? the pump\b", r"\bfeeds?\b",
)


def _requested_function_blocks(question: str) -> set[str]:
    return {
        match.upper()
        for match in re.findall(
            r"\b(TONR|TON|TOF|TP|CTUD|CTU|CTD|SR|RS|R_TRIG|F_TRIG)\b",
            question,
            re.I,
        )
    }


def _declared_function_blocks(row: dict[str, Any]) -> set[str]:
    return {
        value.strip().upper()
        for value in re.split(r"[;,|/]", str(row.get("function_block") or ""))
        if value.strip().upper() in _PLC_FUNCTION_BLOCKS
    }


def _metadata_matches_question(row: dict[str, Any], question: str) -> bool:
    requested_vendor = _requested_vendor(question)
    source_vendor = str(row.get("vendor") or "").casefold()
    if requested_vendor and source_vendor and source_vendor != requested_vendor:
        return False

    requested_blocks = _requested_function_blocks(question)
    if requested_blocks and row.get("source_type") in {
        "external_documentation", "technical_pdf",
    }:
        declared_blocks = _declared_function_blocks(row)
        if declared_blocks and not requested_blocks.intersection(declared_blocks):
            return False
        if not declared_blocks and not any(
            re.search(rf"\b{re.escape(block)}\b", str(row.get("content") or ""), re.I)
            for block in requested_blocks
        ):
            return False

    requested_domains = _TECHNICAL_DOMAINS.intersection(_query_terms(question))
    if requested_domains and row.get("source_type") in {
        "external_documentation", "technical_pdf",
    }:
        metadata_text = " ".join(
            str(row.get(field) or "")
            for field in ("document_title", "source_file", "technical_topic")
        ).casefold()
        domain_text = f"{metadata_text} {row.get('content') or ''}"
        if not requested_domains.intersection(_query_terms(domain_text)):
            return False
    return True


def _should_retrieve_graph(question: str, intent: str) -> bool:
    if intent in {
        "knowledge_graph", "troubleshooting", "equipment_control_logic",
        "identifier_lookup", "plc_programming",
    }:
        return True
    return any(re.search(pattern, question, re.I) for pattern in _GRAPH_QUERY_PATTERNS)


def _requested_vendor(question: str) -> str | None:
    lowered = question.casefold()
    return next(
        (vendor for vendor in ("siemens", "mitsubishi", "rockwell", "codesys")
         if re.search(rf"\b{vendor}\b", lowered)),
        None,
    )


def _query_terms(value: object) -> set[str]:
    terms: set[str] = set()
    for token in re.findall(r"[a-z0-9_]+", str(value or "").casefold()):
        pieces = [token, *token.split("_")]
        for piece in pieces:
            if len(piece) > 1 and piece not in _STOPWORDS:
                terms.add(piece)
                if piece.endswith("s") and len(piece) > 4:
                    terms.add(piece[:-1])
    return terms


def classify_query(question: str) -> dict[str, Any]:
    """Classify broad task intent while preserving the original query verbatim."""
    text = str(question or "").casefold()
    if re.search(r"\b(manufactur\w*|production stage|quality check|quality inspection|assembly line)\b", text):
        intent = "manufacturing_process"
    elif re.search(r"\b(why|fail\w*|troubleshoot\w*|not start|won't start|doesn't start|cause of)\b", text):
        intent = "troubleshooting"
    elif re.search(r"\bmotor\w*\b.*\b(start|stop|feedback|condition|running|status)\b|\b(start|stop|feedback)\b.*\bmotor\w*\b", text):
        intent = "equipment_control_logic"
    elif re.search(r"\b(find|show|list)\b.*\b(all )?(references?|occurrences?)\b", text) and plc_semantic_search._identifiers(question):
        intent = "identifier_lookup"
    elif re.search(r"\b(which|what)\b.*\b(sensor|pump|equipment|instrument|entity|relationship|associated|connected)\b", text):
        intent = "knowledge_graph"
    elif re.search(r"\b(write|generate|create|develop|implement)\b.*\b(code|program|function block|structured text)\b", text):
        intent = "plc_programming"
    elif re.search(
        r"\b(tonr|ton|tof|tp|ctu|ctd|ctud|r_trig|f_trig|timer|counter|structured text|"
        r"iec 61131|plcopen|modbus|profinet|scada|hmi|sensor|actuator|"
        r"programming language|data type|variable declaration|guideline|standard)\b",
        text,
    ):
        intent = "technical_documentation"
    else:
        intent = "general_plc"
    terms = _query_terms(question) | _INTENT_TERMS.get(intent, set())
    expansion = _QUERY_EXPANSIONS.get(intent, "")
    if intent == "technical_documentation" and not {"ton", "timer"}.intersection(_query_terms(question)):
        expansion = ""
    return {"original_query": question, "intent": intent, "retrieval_terms": sorted(terms),
            "retrieval_query": (str(question).strip() + " " + expansion).strip()}


def _mark_relevance(rows: list[dict[str, Any]], intent: str, question: str) -> list[dict[str, Any]]:
    topical = _INTENT_TERMS.get(intent, set())
    marked = []
    for rank, row in enumerate(rows, 1):
        content = str(row.get("content") or "")
        terms = _query_terms(content)
        query_hits = terms.intersection(topical)
        requested_identifiers = set(plc_semantic_search._identifiers(question))
        evidence_identifiers = set(plc_semantic_search._identifiers(" ".join(
            str(row.get(field) or "")
            for field in ("content", "program_name", "document_title", "source_file")
        )))
        identifier_matches = requested_identifiers.intersection(evidence_identifiers)
        is_instruction_prompt = '"instruction"' in content[:100].casefold()
        is_generated_record = bool(re.search(r"\.jsonl#row\d+", str(row.get("source_file") or ""), re.I))
        is_entity_duplicate = row.get("source_type") == "engineering_entity_description"
        # A manufacturing-of-PLCs question must have explicit quality/process
        # evidence; a PLC program for a factory line is not sufficient evidence.
        if intent == "manufacturing_process":
            process_hits = terms.intersection({"manufacturing", "manufacture", "assembly", "production", "fabrication"})
            quality_hits = terms.intersection({"quality", "check", "checks", "inspection", "inspect", "test", "testing"})
            controller_terms = bool(re.search(r"\bPLC\b|programmable logic controller", content, re.I)) or bool(
                {"controller", "programmable", "logic"}.intersection(terms)
            )
            relevant = bool(process_hits and quality_hits and controller_terms) and not (is_instruction_prompt or is_generated_record)
            reason = "requires controller-manufacturing/process plus quality/check evidence"
        elif intent == "technical_documentation":
            question_terms = _query_terms(question)
            requested_blocks = _requested_function_blocks(question)
            requested_timer = bool(
                requested_blocks.intersection({"TON", "TONR", "TOF", "TP"})
                or "timer" in question_terms
            )
            is_graph = row.get("source_type") == "knowledge_graph"
            if requested_timer:
                if requested_blocks:
                    topic_match = bool(
                        requested_blocks.intersection(_declared_function_blocks(row))
                        or requested_blocks.intersection(
                            {
                                token.upper()
                                for token in re.findall(
                                    r"\b(TONR|TON|TOF|TP|CTUD|CTU|CTD|SR|RS|R_TRIG|F_TRIG)\b",
                                    content,
                                    re.I,
                                )
                            }
                        )
                    )
                    if pipeline._asks_ton_comparison(question):
                        topic_match = (
                            "TON" in requested_blocks and _ton_evidence(row)
                        ) or (
                            "TONR" in requested_blocks and _tonr_evidence(row)
                        )
                    elif (
                        "TONR" in requested_blocks
                        and re.search(
                            r"\b(retain|retentive|accumulat\w*|elapsed|multiple|R reset)\b",
                            question,
                            re.I,
                        )
                    ):
                        topic_match = _tonr_evidence(row)
                    if (
                        "TON" in requested_blocks
                        and "TONR" not in requested_blocks
                        and re.search(r"\b(low|false|falling|reset)\b", question, re.I)
                    ):
                        topic_match = topic_match and bool(
                            re.search(r"falling edge.{0,100}reset", content, re.I)
                            and re.search(r"\bq\b.{0,100}\bfalse\b", content, re.I)
                            and re.search(r"\bet\b.{0,100}(?:t#0s|zero)", content, re.I)
                        )
                else:
                    topic_match = "timer" in terms and bool(
                        {"delay", "preset", "elapsed", "pt"}.intersection(terms)
                    )
                reason = "requires evidence about the requested timer behavior; prompt-only chunks excluded"
            else:
                meaningful_terms = {
                    term for term in question_terms
                    if not term.isnumeric() and term not in _GENERIC_DOCUMENTATION_TERMS
                }
                topic_match = bool(terms.intersection(meaningful_terms))
                if not meaningful_terms:
                    topic_match = bool(terms.intersection(question_terms).intersection(topical))
                reason = "requires overlap with the requested technical topic; prompt-only chunks excluded"
            relevant = (
                topic_match and not is_graph
                and _metadata_matches_question(row, question)
                and not (is_instruction_prompt or is_generated_record)
            )
        elif intent == "troubleshooting":
            diagnostic_terms = terms.intersection({"start", "command", "emergency", "interlock", "fault", "feedback", "contactor", "overload", "stop"})
            relevant = "motor" in terms and len(diagnostic_terms) >= 2 and not (is_instruction_prompt or is_generated_record)
            reason = "requires motor context and at least two diagnostic-condition terms; prompt-only chunks excluded"
        elif intent == "equipment_control_logic":
            control_terms = terms.intersection({"start", "stop", "command", "emergency", "interlock", "contactor", "feedback", "running", "status", "condition"})
            relevant = "motor" in terms and len(control_terms) >= 2 and not (is_instruction_prompt or is_generated_record)
            reason = "requires motor evidence covering at least two requested control conditions"
        elif intent == "knowledge_graph":
            if row.get("source_type") == "knowledge_graph":
                props = (row.get("entity") or {}).get("properties") or {}
                category = str(props.get("category") or "").casefold()
                query_terms = _query_terms(question)
                identifier_matches = set(plc_semantic_search._identifiers(question)).intersection(
                    set(plc_semantic_search._identifiers(content))
                )
                graph_terms = query_terms - {
                    "associated", "association", "connected", "connection",
                    "dependency", "dependencies", "entity", "entities",
                    "function", "block", "variable", "variables",
                    "relationship", "relationships", "plc", "graph",
                }
                relevant = bool(
                    identifier_matches or terms.intersection(graph_terms)
                )
                if {"sensor", "transmitter", "instrument"}.intersection(query_terms):
                    relevant = relevant and (
                        category == "sensor"
                        or bool({"sensor", "transmitter", "instrument"}.intersection(terms))
                    )
            else:
                query_terms = _query_terms(question)
                identifier_matches = set(plc_semantic_search._identifiers(question)).intersection(
                    evidence_identifiers
                )
                relevant = bool(
                    identifier_matches
                    or terms.intersection(query_terms - _STOPWORDS)
                ) and not (is_instruction_prompt or is_generated_record)
            reason = "requires a matching PLC identifier or graph entity/relationship relevant to the requested concept"
        elif intent == "identifier_lookup":
            relevant = bool(identifier_matches) and not (is_instruction_prompt or is_generated_record)
            reason = "requires an exact PLC identifier match"
        else:
            relevant = (
                len(query_hits) >= 2 or bool(identifier_matches)
            ) and not (is_instruction_prompt or is_generated_record)
            reason = (
                "exact PLC identifier match" if identifier_matches
                else f"{len(query_hits)} intent-term matches (minimum 2)"
            )
        if is_entity_duplicate:
            relevant = False
            reason = "entity-description duplicate excluded; source chunk or graph node is preferred"
        marked.append({**row, "channel_rank": rank,
                       "relevance_score": len(query_hits),
                       "relevance_terms": sorted(query_hits),
                       "relevant": relevant, "relevance_reason": reason})
    return marked


def _rrf_fuse(
    dense_results: list[dict[str, Any]],
    bm25_results: list[dict[str, Any]],
    top_k: int,
) -> list[dict[str, Any]]:
    documents: dict[str, dict[str, Any]] = {}
    source_ranks: dict[str, dict[str, int]] = {}
    for source_name, results in (("dense", dense_results), ("bm25", bm25_results)):
        for rank, result in enumerate(results, 1):
            chunk_id = str(result.get("chunk_id") or "")
            if not chunk_id:
                continue
            documents.setdefault(chunk_id, result)
            source_ranks.setdefault(chunk_id, {})[source_name] = rank

    fused = []
    for chunk_id, result in documents.items():
        ranks = source_ranks[chunk_id]
        score = sum(1.0 / (RRF_K + rank) for rank in ranks.values())
        fused.append(
            {
                **result,
                "chunk_id": chunk_id,
                "rrf_score": score,
                "retrieval_sources": sorted(ranks),
                "dense_rank": ranks.get("dense"),
                "bm25_rank": ranks.get("bm25"),
                "dense_similarity": next(
                    (row.get("similarity") for row in dense_results if row.get("chunk_id") == chunk_id),
                    None,
                ),
                "bm25_score": next(
                    (row.get("bm25_score") for row in bm25_results if row.get("chunk_id") == chunk_id),
                    None,
                ),
            }
        )
    fused.sort(
        key=lambda result: (
            -result["rrf_score"],
            -_SOURCE_AUTHORITY_PRIORITY.get(str(result.get("source_authority") or ""), 0),
            result["chunk_id"],
        )
    )
    unique: list[dict[str, Any]] = []
    seen_content: set[str] = set()
    for row in fused:
        content_key = " ".join(str(row.get("content") or "").casefold().split())
        if content_key and content_key in seen_content:
            continue
        if content_key:
            seen_content.add(content_key)
        unique.append(row)
        if len(unique) >= top_k:
            break
    return unique


def retrieve_hybrid(
    question: str,
    top_k: int = 5,
    source_types: list[str] | None = None,
    model: Any = None,
) -> dict[str, Any]:
    """Retrieve independently, fuse document rankings, and keep graph evidence separate."""
    if not 1 <= int(top_k) <= 20:
        raise ValueError("top_k must be between 1 and 20")
    started = time.perf_counter()
    query_info = classify_query(question)
    if model is None:
        # Load torch/SentenceTransformer before the retriever opens native FAISS
        # artifacts; this ordering is required by the local macOS/Python setup.
        from sentence_transformers import SentenceTransformer
        import json
        manifest = json.loads((pipeline.INDEX / "index_manifest.json").read_text(encoding="utf-8"))
        model = SentenceTransformer(manifest["model_name"], local_files_only=True)
    # Keep a wider channel trace so a relevant result below an irrelevant top-5
    # can still enter fusion. Raw channel rankings remain visible in the report.
    channel_k = min(20, max(10, int(top_k) * 4))
    retrieval_source_types = source_types
    if query_info["intent"] == "technical_documentation" and source_types is None:
        # Prefer indexed vendor/reference documents, including extracted PDFs;
        # direct PLC code remains available for explicit programming requests.
        retrieval_source_types = ["external_documentation", "technical_pdf"]
    components = plc_semantic_search.retrieve_components(
        query_info["retrieval_query"], top_k=channel_k, model=model,
        artifact_dir=pipeline.INDEX, source_types=retrieval_source_types
    )
    dense_raw = _mark_relevance(components["dense"]["results"], query_info["intent"], question)
    bm25_raw = _mark_relevance(components["bm25"]["results"], query_info["intent"], question)
    dense_results = [row for row in dense_raw if row["relevant"]]
    bm25_results = [row for row in bm25_raw if row["relevant"]]
    fusion_started = time.perf_counter()
    hybrid_results = _rrf_fuse(dense_results, bm25_results, top_k)
    fusion_ms = round((time.perf_counter() - fusion_started) * 1000, 2)

    graph_started = time.perf_counter()
    graph_retrieved = _should_retrieve_graph(question, query_info["intent"])
    if graph_retrieved:
        graph_top_k = max(int(top_k), 12) if query_info["intent"] == "knowledge_graph" else top_k
        graph = graph_retrieval.retrieve_graph(
            question,
            vector_results=hybrid_results,
            top_k=graph_top_k,
        )
        graph_evidence = _mark_relevance(graph["evidence"], query_info["intent"], question)
        if query_info["intent"] == "knowledge_graph":
            pump_files = set()
            for node in graph.get("nodes", []):
                props = node.get("properties") or {}
                label = " ".join(str(props.get(key) or "") for key in ("name", "instance", "target", "category", "description")).casefold()
                source = str(props.get("file") or props.get("source_file") or "").casefold()
                if source and "pump" in label:
                    pump_files.add(source)
            for row in graph_evidence:
                props = (row.get("entity") or {}).get("properties") or {}
                category = str(props.get("category") or "").casefold()
                source = str(row.get("source_file") or props.get("source_file") or "").casefold()
                if category == "sensor" and source in pump_files:
                    row["relevant"] = True
                    row["relevance_reason"] = "sensor entity shares a source document with a pump entity in the graph"
        graph = {**graph, "raw_evidence": graph["evidence"],
                 "annotated_raw_evidence": graph_evidence,
                 "evidence": [row for row in graph_evidence if row["relevant"]],
                 "retrieval_skipped": False}
    else:
        graph = {
            "nodes": [], "relationships": [], "evidence": [],
            "raw_evidence": [], "annotated_raw_evidence": [],
            "node_count": 0, "retrieval_skipped": True,
            "skip_reason": "query does not request PLC graph relationships or dependencies",
        }
    graph_ms = round((time.perf_counter() - graph_started) * 1000, 2)
    dense_ids = {row["chunk_id"] for row in dense_results}
    bm25_ids = {row["chunk_id"] for row in bm25_results}
    metrics = {
        "dense_ms": components["dense"]["latency_ms"],
        "bm25_ms": components["bm25"]["latency_ms"],
        "graph_ms": graph_ms,
        "rrf_ms": fusion_ms,
        "total_retrieval_ms": round((time.perf_counter() - started) * 1000, 2),
        "dense_retrieved_chunks": len(dense_results),
        "bm25_retrieved_chunks": len(bm25_results),
        "retrieved_chunks": len(dense_ids) + len(bm25_ids),
        "unique_chunks": len(dense_ids | bm25_ids),
        "graph_retrieval_skipped": not graph_retrieved,
    }
    return {
        "query": question,
        "query_processing": query_info,
        "dense": {**components["dense"], "results": dense_raw,
                  "relevant_results": dense_results},
        "bm25": {**components["bm25"], "results": bm25_raw,
                 "relevant_results": bm25_results},
        "vector": {
            "results": hybrid_results,
            "latency_ms": metrics["total_retrieval_ms"],
        },
        "hybrid": {"results": hybrid_results, "rrf_k": RRF_K, "latency_ms": fusion_ms},
        "graph": {**graph, "latency_ms": graph_ms},
        "metrics": metrics,
        "latency_ms": metrics["total_retrieval_ms"],
        "retrieval_method": "dense_cosine_plus_bm25_rrf_plus_knowledge_graph",
        "relevance_policy": "metadata_aware_intent_gate_v2",
    }


def assemble_context(retrieval: dict[str, Any]) -> dict[str, Any]:
    """Create traceable LLM context, including graph-linked source chunks."""
    hybrid_results = retrieval["hybrid"]["results"]
    graph = retrieval["graph"]
    graph_files = {
        str(row.get("source_file")).casefold()
        for row in graph["evidence"]
        if row.get("source_file")
    }
    dense_candidates = retrieval["dense"].get("relevant_results", retrieval["dense"]["results"])
    bm25_candidates = retrieval["bm25"].get("relevant_results", retrieval["bm25"]["results"])
    candidates = {
        row.get("chunk_id"): row
        for row in dense_candidates + bm25_candidates
        if row.get("chunk_id")
    }
    associated_documents = [
        row
        for row in candidates.values()
        if row.get("source_file")
        and str(row["source_file"]).casefold() in graph_files
        and row.get("relevant", True)
        and row.get("source_type") != "engineering_entity_description"
    ]
    associated_documents = associated_documents[:3]
    documents: dict[str, dict[str, Any]] = {}
    for row in hybrid_results + associated_documents:
        if row.get("chunk_id"):
            documents.setdefault(row["chunk_id"], row)
    graph_evidence = graph["evidence"]
    graph_document_links = []
    for node in graph["nodes"]:
        properties = node.get("properties") or {}
        entity_name = str(
            properties.get("name") or properties.get("instance")
            or properties.get("target") or properties.get("expression") or ""
        ).strip()
        if not entity_name:
            continue
        for document in hybrid_results:
            declared_blocks = {
                block.strip().casefold()
                for block in re.split(r"[;,]", str(document.get("function_block") or ""))
                if block.strip()
            }
            if entity_name.casefold() in declared_blocks:
                graph_document_links.append({
                    "entity_id": node.get("id"),
                    "entity_name": entity_name,
                    "document_chunk_id": document.get("chunk_id"),
                    "document_title": document.get("document_title"),
                    "source_file": document.get("source_file"),
                    "source_url": document.get("source_url"),
                })
    evidence: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    seen_content: set[str] = set()
    for row in list(documents.values()) + graph_evidence:
        chunk_id = str(row.get("chunk_id") or "")
        content_key = " ".join(str(row.get("content") or "").casefold().split())
        if (
            not chunk_id or not row.get("relevant", True)
            or chunk_id in seen_ids
            or content_key and content_key in seen_content
        ):
            continue
        seen_ids.add(chunk_id)
        if content_key:
            seen_content.add(content_key)
        evidence.append(row)
    return {
        "passages": hybrid_results,
        "graph_entities": graph["nodes"],
        "graph_relationships": graph["relationships"],
        "graph_document_links": graph_document_links,
        "associated_documents": associated_documents,
        "evidence": evidence,
    }


def _source_rows(evidence: list[dict[str, Any]]) -> list[dict[str, Any]]:
    fields = (
        "chunk_id", "source_file", "source_type", "document_title", "program_name",
        "section_name", "page_number", "source_url", "publisher", "vendor",
        "plc_family", "programming_language", "technical_topic", "function_block",
        "source_version", "publication_date", "source_authority",
        "similarity", "dense_similarity",
        "bm25_score", "rrf_score", "retrieval_sources", "entity_id", "entity_type",
    )
    return [
        {key: row.get(key) for key in fields if row.get(key) is not None}
        for row in evidence
    ]


def _ton_evidence(row: dict[str, Any]) -> bool:
    content = str(row.get("content") or "")
    blocks = _declared_function_blocks(row)
    return bool(
        "TON" in blocks
        and re.search(r"falling edge.{0,100}reset", content, re.I)
        and re.search(r"\bq\b.{0,100}\bfalse\b", content, re.I)
        and re.search(r"\bet\b.{0,100}(?:t#0s|zero)", content, re.I)
    )


def _tonr_evidence(row: dict[str, Any]) -> bool:
    content = str(row.get("content") or "")
    return bool(
        "TONR" in _declared_function_blocks(row)
        and re.search(r"\btonr\b", content, re.I)
        and re.search(r"accumulat\w*.{0,100}elapsed time", content, re.I)
        and re.search(r"multiple timing periods", content, re.I)
        and re.search(r"\bR input\b.{0,100}reset", content, re.I)
    )


def _fallback_citation(index: int, row: dict[str, Any]) -> dict[str, Any]:
    fields = (
        "chunk_id", "source_file", "source_url", "document_title", "source_type",
        "page_number", "section_name", "publisher", "vendor", "source_version",
        "source_authority",
    )
    return {
        "id": f"S{index}",
        **{key: row.get(key) for key in fields if row.get(key) is not None},
    }


def _evidence_backed_timer_fallback(
    question: str, evidence: list[dict[str, Any]]
) -> dict[str, Any] | None:
    asks_comparison = pipeline._asks_ton_comparison(question)
    asks_tonr = pipeline._asks_tonr_behavior(question)
    asks_ton = pipeline._asks_ton_input_behavior(question)
    if not (asks_comparison or asks_tonr or asks_ton):
        return None

    ton_sources = [
        (index, row) for index, row in enumerate(evidence, 1) if _ton_evidence(row)
    ]
    tonr_sources = [
        (index, row) for index, row in enumerate(evidence, 1) if _tonr_evidence(row)
    ]
    if asks_comparison:
        if not ton_sources or not tonr_sources:
            return None
        ton_id, ton_row = ton_sources[0]
        tonr_id, tonr_row = tonr_sources[0]
        citations = [
            _fallback_citation(ton_id, ton_row),
            _fallback_citation(tonr_id, tonr_row),
        ]
        answer = (
            f"Standard non-retentive TON resets when IN becomes FALSE: Q becomes FALSE and ET returns "
            f"to T#0s. [{citations[0]['id']}]\n\n"
            f"TONR is retentive: it accumulates elapsed time across multiple timing periods until its "
            f"R input resets the accumulated time. [{citations[1]['id']}]"
        )
    elif asks_tonr:
        if not tonr_sources:
            return None
        tonr_id, tonr_row = tonr_sources[0]
        citations = [_fallback_citation(tonr_id, tonr_row)]
        answer = (
            f"TONR is a retentive on-delay timer: it accumulates elapsed time across multiple timing "
            f"periods until its R input resets the accumulated time. [{citations[0]['id']}]"
        )
    else:
        if not ton_sources:
            return None
        ton_id, ton_row = ton_sources[0]
        citation_id = f"S{ton_id}"
        citations = [_fallback_citation(ton_id, ton_row)]
        answer = (
            f"A rising edge on IN starts the delay counter; while IN remains TRUE, ET advances toward PT. "
            f"When PT has elapsed and IN is still TRUE, Q becomes TRUE. [{citation_id}]\n\n"
            f"If IN goes FALSE before PT expires, Q remains FALSE (it never becomes TRUE) and ET resets "
            f"to T#0s. [{citation_id}]\n\n"
            f"If IN goes FALSE after PT expires, Q becomes FALSE and ET resets to T#0s; the falling edge "
            f"resets the non-retentive TON for a new cycle. [{citation_id}]\n\n"
            f"This is standard TON behavior, not retentive TONR behavior. [{citation_id}]"
        )

    source_lines = pipeline._source_reference_lines(
        citations, {citation["id"] for citation in citations}
    )
    answer += "\n\nSources:\n" + "\n".join(source_lines)
    return {
        "status": "generated", "answer": answer, "citations": citations,
        "provider": "evidence_template",
    }


def answer_hybrid_question(
    question: str,
    top_k: int = 5,
    source_types: list[str] | None = None,
    model: Any = None,
    generate: bool = True,
    extra_context: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    retrieval = retrieve_hybrid(question, top_k, source_types, model=model)
    query_processing = retrieval.get("query_processing") or classify_query(question)
    context = assemble_context(retrieval)
    if extra_context:
        merged = list(context.get("evidence") or [])
        existing = {
            str(row.get("chunk_id") or row.get("source_file") or row.get("document_title") or "")
            for row in merged
        }
        for row in extra_context:
            identity = str(row.get("chunk_id") or row.get("source_file") or row.get("document_title") or "")
            if identity and identity not in existing:
                merged.append(row)
                existing.add(identity)
        context = {**context, "evidence": merged}
    validation = {"status": "not_run", "issues": []}
    if generate and not context["evidence"]:
        generation = {
            "status": "insufficient_evidence", "answer": None,
            "message": "The available documentation does not contain enough relevant evidence to answer this question.",
            "citations": [],
        }
        validation = {"status": "abstained_insufficient_evidence", "issues": ["no relevant evidence passed the retrieval gate"]}
    elif generate:
        try:
            generation = pipeline.generate_answer(question, context["evidence"])
            validation = validate_answer(question, generation, context["evidence"],
                                         query_processing["intent"])
            if not validation["valid"]:
                # One bounded retry with a compact relevant-evidence set and
                # explicit response-shape constraints. Never retry on API error.
                if generation.get("status") in {"generated", "citation_validation_failed"}:
                    compact = context["evidence"][: min(4, len(context["evidence"]))]
                    retry_question = (
                        f"Original user question (answer this exact question): {question}\n"
                        f"Intent: {query_processing['intent']}. "
                        "Use only the supplied relevant evidence. Do not write PLC code unless the user explicitly asks for code. "
                        "If evidence does not answer the question, state that documentation is insufficient. "
                        "Cite each factual claim with its evidence ID."
                    )
                    generation = pipeline.generate_answer(retry_question, compact)
                    validation = validate_answer(question, generation, compact,
                                                 query_processing["intent"])
                if (
                    not validation["valid"]
                    and generation.get("status")
                    in {"generated", "citation_validation_failed"}
                ):
                    fallback = _evidence_backed_timer_fallback(
                        question, context["evidence"]
                    )
                    if fallback:
                        generation = fallback
                        validation = validate_answer(
                            question, generation, context["evidence"],
                            query_processing["intent"],
                        )
                if (
                    not validation["valid"]
                    and generation.get("status") not in {"api_error", "not_configured"}
                ):
                    generation = {**generation, "status": "answer_validation_failed", "answer": None,
                                  "message": "The generated response did not pass relevance and grounding checks; it was withheld."}
        except Exception as exc:
            logger.exception("Answer generation failed; returning retrieved context")
            generation = {
                "status": "api_error",
                "answer": None,
                "message": f"Answer generation failed: {exc}",
                "citations": [],
            }
    else:
        generation = {"status": "retrieval_only", "answer": None, "citations": []}
    debug_report = {
        "original_query": question,
        "classified_intent": query_processing,
        "dense_results": retrieval["dense"]["results"],
        "bm25_results": retrieval["bm25"]["results"],
        "rrf_results": retrieval["hybrid"]["results"],
        "knowledge_graph_results": retrieval["graph"].get("annotated_raw_evidence", []),
        "final_selected_evidence": context["evidence"],
        "generated_answer": generation.get("answer"),
        "evidence_relevance_status": "relevant_evidence_selected" if context["evidence"] else "no_relevant_evidence",
        "answer_validation": validation,
    }
    return {
        "question": question,
        "retrieval": retrieval,
        "context": context,
        "generation": generation,
        "sources": _source_rows(context["evidence"]),
        "debug_report": debug_report,
    }


def validate_answer(question: str, generation: dict[str, Any], evidence: list[dict[str, Any]], intent: str) -> dict[str, Any]:
    """Check response form, relevance, code leakage and source ID grounding."""
    answer = str(generation.get("answer") or "")
    issues: list[str] = []
    if not answer:
        if generation.get("status") == "insufficient_evidence":
            return {"valid": True, "status": "insufficient_evidence", "issues": []}
        return {"valid": False, "status": "missing_answer", "issues": ["answer text is empty"]}
    if generation.get("status") == "insufficient_evidence":
        return {"valid": True, "status": "insufficient_evidence", "issues": []}
    answer_body = re.split(
        r"\n\s*(?:Sources|Retrieved evidence):", answer, maxsplit=1, flags=re.I
    )[0]
    if pipeline._asks_ton_input_behavior(question):
        if not any(_ton_evidence(row) for row in evidence):
            issues.append("TON behavior is not established by the supplied evidence")
        asks_before = bool(re.search(r"\b(before|prior to)\b.{0,40}\bpt\b", question, re.I))
        asks_after = bool(re.search(r"\b(after|once)\b.{0,40}\bpt\b", question, re.I))
        check_before = asks_before or not asks_after
        check_after = asks_after or not asks_before
        early_low = bool(re.search(
            r"(?is)(?:before|prior to)\s+PT.{0,180}"
            r"(?:Q\s+(?:remains|stays)\s+FALSE|Q\s+never\s+becomes\s+TRUE).{0,100}"
            r"(?:ET.{0,40}(?:reset|T#0s|zero)|(?:reset|T#0s|zero).{0,40}ET)",
            answer_body,
        ))
        late_low = bool(re.search(
            r"(?is)(?:after|once)\s+PT.{0,180}Q\s+becomes\s+FALSE.{0,100}"
            r"(?:ET.{0,40}(?:reset|T#0s|zero)|(?:reset|T#0s|zero).{0,40}ET)",
            answer_body,
        ))
        if check_before and not early_low:
            issues.append("TON answer does not correctly cover IN going LOW before PT")
        if check_after and not late_low:
            issues.append("TON answer does not correctly cover IN going LOW after PT")
        if not re.search(r"\bnon[- ]retentive\b", answer_body, re.I):
            issues.append("TON answer does not identify the standard timer as non-retentive")
        if not re.search(r"\btonr\b", answer_body, re.I):
            issues.append("TON answer does not distinguish TONR")

    asks_tonr = pipeline._asks_tonr_behavior(question)
    if asks_tonr:
        tonr_supported = any(_tonr_evidence(row) for row in evidence)
        if not tonr_supported:
            issues.append("TONR accumulation behavior is not established by the supplied evidence")
        else:
            tonr_claim = bool(
                re.search(r"\b(retain\w*|retentive)\b", answer_body, re.I)
                and re.search(r"\baccumulat\w*\b", answer_body, re.I)
                and re.search(r"\bmultiple timing periods\b", answer_body, re.I)
                and re.search(r"\bR input\b.{0,100}\breset\w*\b", answer_body, re.I)
            )
            if not tonr_claim:
                issues.append("TONR answer omits retention, multi-period accumulation, or the R reset")
            if re.search(
                r"\bTONR\b.{0,120}\b(?:IN|input)\b.{0,80}"
                r"(?:falling edge|goes FALSE|goes LOW).{0,60}(?:resets?|clears?)",
                answer_body,
                re.I,
            ):
                issues.append("TONR answer incorrectly applies TON's IN-falling reset behavior")
    if pipeline._asks_ton_comparison(question):
        if not any(_ton_evidence(row) for row in evidence):
            issues.append("comparison lacks retrieved evidence for standard TON behavior")
        if not any(_tonr_evidence(row) for row in evidence):
            issues.append("comparison lacks retrieved evidence for TONR behavior")
        if not re.search(r"\bnon[- ]retentive\b", answer_body, re.I):
            issues.append("comparison does not identify TON as non-retentive")
        if not re.search(r"\btonr\b.{0,160}\b(retain\w*|retentive|accumulat\w*)\b", answer_body, re.I):
            issues.append("comparison does not identify TONR's retentive accumulation")
    if intent != "plc_programming" and re.search(r"\b(FUNCTION_BLOCK|END_VAR|VAR_INPUT|PROGRAM\s+\w+)\b", answer, re.I):
        issues.append("unrequested PLC code for a non-programming question")
    citation_ids = {f"S{i}" for i, row in enumerate(evidence, 1)}
    used = set(re.findall(r"\[(S\d+)\]", answer))
    if not used:
        issues.append("answer has no evidence citations")
    elif not used.issubset(citation_ids):
        issues.append("answer cites evidence IDs outside the supplied context")
    if not re.search(r"\b(insufficient|not enough|does not contain enough|cannot determine)\b", answer, re.I):
        answer_terms = _query_terms(answer)
        query_terms = _query_terms(question)
        overlap = answer_terms.intersection(query_terms)
        required_overlap = {
            "technical_documentation": (
                {"ton", "tonr"} if pipeline._asks_ton_comparison(question)
                else {"tonr"} if pipeline._asks_tonr_behavior(question)
                else {"ton", "timer"}
            ),
            "troubleshooting": {"motor", "start"},
            "equipment_control_logic": {"motor", "start", "stop", "feedback"},
            "knowledge_graph": {"sensor", "pump", "p101"},
            "manufacturing_process": {"manufacturing", "stage", "quality", "check"},
        }.get(intent)
        if required_overlap and len(answer_terms.intersection(required_overlap)) < min(2, len(required_overlap)):
            issues.append("answer does not cover the core entities or concepts in the original query")
        elif not required_overlap and len(overlap) < 1:
            issues.append("answer does not lexically address the original query")
        body = re.split(r"\n\s*(?:Sources|Retrieved evidence):", answer, maxsplit=1, flags=re.I)[0]
        citation_map = {f"S{i}": _query_terms(row.get("content", "")) for i, row in enumerate(evidence, 1)}
        for paragraph in re.split(r"\n\s*\n", body):
            paragraph = paragraph.strip()
            if not paragraph:
                continue
            paragraph_cites = set(re.findall(r"\[(S\d+)\]", paragraph)).intersection(citation_ids)
            if not paragraph_cites and re.search(r"\b(insufficient|not enough|cannot determine|can't determine)\b", paragraph, re.I):
                continue
            for sentence in re.split(r"(?<=[.!?])\s+(?!\[(?:S\d+)\])|\n+", paragraph):
                sentence = sentence.strip()
                if not sentence or not re.search(r"[A-Za-z]{3}", sentence):
                    continue
                cited = set(re.findall(r"\[(S\d+)\]", sentence)).intersection(citation_ids) or paragraph_cites
                if not cited:
                    issues.append("one or more factual sentences lack an evidence citation")
                    break
                sentence_terms = _query_terms(sentence)
                support_terms = set().union(*(citation_map[cid] for cid in cited))
                if len(sentence_terms.intersection(support_terms)) < 2:
                    issues.append("a cited sentence has too little lexical support in its cited evidence")
                    break
                if intent == "troubleshooting" and re.search(r"\b(because|due to|cause|caused by|therefore|might fail|may fail|could fail|fail to start)\b", sentence, re.I):
                    cited_text = " ".join(
                        str(evidence[int(cid[1:]) - 1].get("content") or "")
                        for cid in cited if int(cid[1:]) <= len(evidence)
                    ).casefold()
                    explicit_start_condition = bool(re.search(
                        r"\b(start\w*|starts)\b.{0,160}\b(when|if|unless|provided|only|clear|pressed|activated)\b|"
                        r"\b(when|if|unless|provided)\b.{0,160}\b(start\w*|starts)\b",
                        cited_text,
                    ))
                    if not explicit_start_condition:
                        issues.append("a troubleshooting cause is not explicitly linked to starting in its cited source")
                        break
            if issues:
                break
    return {"valid": not issues, "status": "passed" if not issues else "failed", "issues": issues}
