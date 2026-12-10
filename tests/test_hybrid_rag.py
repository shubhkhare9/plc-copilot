import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from plc_ingestion.rag_v1 import graph_retrieval, hybrid_pipeline


def _codesys_ton_evidence():
    return {
        "chunk_id": "codesys-ton",
        "source_file": "codesys_ton.md",
        "document_title": "CODESYS Standard Library — TON",
        "source_url": "https://content.helpme-codesys.com/en/libs/Standard/3.5.22.0/Timer/TON.html",
        "source_type": "external_documentation",
        "vendor": "CODESYS",
        "function_block": "TON",
        "section_name": "CODESYS Standard Library — TON",
        "content": (
            "TON is a standard non-retentive on-delay function block. A rising edge at IN "
            "starts the delay counter. While IN remains TRUE, ET reports elapsed time and "
            "advances toward PT. Q becomes TRUE when IN is TRUE and PT has elapsed. When IN "
            "changes from TRUE to FALSE, the falling edge resets the delay counter: Q becomes "
            "FALSE and ET returns to T#0s. If IN goes FALSE before PT expires, Q remains FALSE "
            "(it never becomes TRUE) and ET resets. If IN goes FALSE after PT expires, Q becomes "
            "FALSE and ET resets on the falling edge. This non-retentive TON behavior is distinct "
            "from a retentive TONR timer."
        ),
    }


def _siemens_tonr_evidence():
    return {
        "chunk_id": "siemens-tonr",
        "source_file": "siemens_s7_1200_timers.md",
        "document_title": "SIMATIC S7-1200 System Manual — Timer instructions",
        "source_url": "https://support.industry.siemens.com/cs/attachments/36932465/s71200_system_manual_en-US_en-US.pdf",
        "source_type": "external_documentation",
        "vendor": "Siemens",
        "plc_family": "SIMATIC S7-1200",
        "function_block": "TP; TON; TOF; TONR",
        "section_name": "7.2 Timers",
        "content": (
            "The Siemens manual describes TONR as a retentive on-delay timer. TONR accumulates "
            "elapsed time over multiple timing periods until its R input resets it."
        ),
    }


class GraphRetrievalTests(unittest.TestCase):
    def test_graph_search_expands_matches_and_finds_record_provenance(self):
        nodes = [
            {
                "id": "record:1",
                "type": "PLCRecord",
                "properties": {"file": "Motor_Control.st"},
            },
            {
                "id": "pou:1",
                "type": "POU",
                "properties": {"name": "Motor_Control", "kind": "PROGRAM"},
            },
            {
                "id": "variable:1",
                "type": "Variable",
                "properties": {"name": "Motor_1", "data_type": "BOOL"},
            },
            {
                "id": "condition:1",
                "type": "LogicCondition",
                "properties": {
                    "expression": "Start_Button AND NOT Emergency_Stop"
                },
            },
        ]
        relationships = [
            {
                "id": "rel:1",
                "type": "HAS_POU",
                "source": "record:1",
                "target": "pou:1",
                "properties": {},
            },
            {
                "id": "rel:2",
                "type": "HAS_VARIABLE",
                "source": "pou:1",
                "target": "variable:1",
                "properties": {},
            },
            {
                "id": "rel:3",
                "type": "HAS_CONDITION",
                "source": "pou:1",
                "target": "condition:1",
                "properties": {},
            },
        ]
        with tempfile.TemporaryDirectory() as temp_dir:
            graph_dir = Path(temp_dir)
            (graph_dir / "graph_entities.jsonl").write_text(
                "".join(json.dumps(node) + "\n" for node in nodes),
                encoding="utf-8",
            )
            (graph_dir / "graph_relationships.jsonl").write_text(
                "".join(json.dumps(edge) + "\n" for edge in relationships),
                encoding="utf-8",
            )
            result = graph_retrieval.retrieve_graph(
                "What does Motor_1 do when Emergency_Stop is pressed?",
                vector_results=[{"program_name": "Motor_Control"}],
                graph_dir=graph_dir,
            )

        entity_ids = {node["id"] for node in result["nodes"]}
        self.assertIn("variable:1", entity_ids)
        self.assertIn("pou:1", entity_ids)
        self.assertEqual(result["evidence"][0]["entity_id"], "variable:1")
        self.assertTrue(result["relationships"])
        self.assertTrue(
            any(
                evidence["source_file"] == "Motor_Control.st"
                for evidence in result["evidence"]
            )
        )

    def test_empty_query_returns_no_graph_evidence(self):
        result = graph_retrieval.retrieve_graph("")
        self.assertEqual(result["evidence"], [])
        self.assertEqual(result["nodes"], [])
 
    def test_graph_uses_inverted_term_index_for_entity_candidates(self):
        graph = {
            "nodes": {
                "var:1": {"id": "var:1", "type": "Variable", "properties": {"name": "Motor_1"}},
                "var:2": {"id": "var:2", "type": "Variable", "properties": {"name": "Pump_1"}},
            },
            "relationships": [],
            "adjacency": {},
            "postings": {"motor_1": {"var:1"}, "motor": {"var:1"}, "pump_1": {"var:2"}},
            "frequencies": {"motor_1": 1, "motor": 1, "pump_1": 1},
            "node_count": 2,
            "relationship_count": 0,
        }
        with patch.object(graph_retrieval, "load_graph", return_value=graph):
            result = graph_retrieval.retrieve_graph("Motor_1")
        self.assertIn("var:1", {node["id"] for node in result["nodes"]})

    def test_graph_ignores_common_acronym_when_selecting_identifier_candidates(self):
        graph = {
            "nodes": {
                "var:1": {
                    "id": "var:1",
                    "type": "Variable",
                    "properties": {"name": "Motor_1"},
                },
                "var:2": {
                    "id": "var:2",
                    "type": "Variable",
                    "properties": {"name": "Pump_1"},
                },
            },
            "relationships": [],
            "adjacency": {},
            "postings": {
                "motor_1": {"var:1"},
                "plc": {"var:1", "var:2"},
            },
            "frequencies": {"motor_1": 1, "plc": 501},
            "node_count": 10_000,
            "relationship_count": 0,
        }
        with patch.object(graph_retrieval, "load_graph", return_value=graph):
            result = graph_retrieval.retrieve_graph("PLC Motor_1")

        self.assertIn("var:1", {node["id"] for node in result["nodes"]})
        self.assertNotIn("var:2", {node["id"] for node in result["nodes"]})


class HybridPipelineTests(unittest.TestCase):
    def test_query_intent_preserves_original_query(self):
        query = "Explain how a TON timer works in Structured Text."
        parsed = hybrid_pipeline.classify_query(query)
        self.assertEqual(parsed["original_query"], query)
        self.assertEqual(parsed["intent"], "technical_documentation")
        self.assertIn("TON timer", parsed["retrieval_query"])
        self.assertEqual(
            hybrid_pipeline.classify_query("Write Structured Text code for a TON timer")['intent'],
            "plc_programming",
        )
        self.assertEqual(
            hybrid_pipeline.classify_query("What conditions start or stop Motor_1, and what does the contactor feedback indicate?")['intent'],
            "equipment_control_logic",
        )
        self.assertEqual(
            hybrid_pipeline.classify_query("Find all references to P101.")["intent"],
            "identifier_lookup",
        )

    def test_manufacturing_gate_rejects_unrelated_code_prompts(self):
        rows = [{
            "chunk_id": "unrelated", "source_type": "plc_code",
            "content": '"instruction": "Develop a PLC program for a bottle filling process with a weight check."',
        }]
        marked = hybrid_pipeline._mark_relevance(
            rows, "manufacturing_process",
            "What are the stages in PLC manufacturing and quality checks?",
        )
        self.assertFalse(marked[0]["relevant"])

    def test_answer_validation_rejects_unsupported_troubleshooting_cause(self):
        answer = {"status": "generated", "answer": "The motor may fail to start because it is already running. [S1]"}
        evidence = [{"content": "Motor_1 status is Running while contactor feedback is true; otherwise Stopped."}]
        result = hybrid_pipeline.validate_answer(
            "Why might a motor fail to start?", answer, evidence, "troubleshooting"
        )
        self.assertFalse(result["valid"])
        self.assertIn("cause is not explicitly linked", result["issues"][0])

    def test_hybrid_uses_rag_v1_index_not_shared_default_index(self):
        empty = {"results": [], "latency_ms": 0.0}
        graph = {"nodes": [], "relationships": [], "evidence": [], "node_count": 0}
        with patch.object(hybrid_pipeline.plc_semantic_search, "retrieve_components",
                          return_value={"dense": dict(empty), "bm25": dict(empty)}) as retrieve, \
             patch.object(hybrid_pipeline.graph_retrieval, "retrieve_graph", return_value=graph):
            hybrid_pipeline.retrieve_hybrid(
                "Which variables are connected to Motor_1?", model=object()
            )
        self.assertEqual(retrieve.call_args.kwargs["artifact_dir"], hybrid_pipeline.pipeline.INDEX)
        self.assertTrue(hybrid_pipeline._should_retrieve_graph(
            "Which variables are connected to Motor_1?", "knowledge_graph"
        ))

    def test_documentation_question_skips_graph_retrieval(self):
        empty = {"results": [], "latency_ms": 0.0}
        with patch.object(
            hybrid_pipeline.plc_semantic_search,
            "retrieve_components",
            return_value={"dense": dict(empty), "bm25": dict(empty)},
        ), patch.object(
            hybrid_pipeline.graph_retrieval, "retrieve_graph"
        ) as retrieve_graph:
            result = hybrid_pipeline.retrieve_hybrid(
                "How does a TON timer work?", model=object()
            )
        retrieve_graph.assert_not_called()
        self.assertTrue(result["graph"]["retrieval_skipped"])
        self.assertTrue(result["metrics"]["graph_retrieval_skipped"])

    def test_technical_relevance_uses_exact_timer_and_protocol_metadata(self):
        rows = [
            {**_codesys_ton_evidence(), "chunk_id": "ton"},
            {**_siemens_tonr_evidence(), "chunk_id": "tonr"},
            {
                "chunk_id": "modbus",
                "source_type": "external_documentation",
                "vendor": "Modbus Organization",
                "document_title": "MODBUS Application Protocol",
                "technical_topic": "Modbus communication protocol",
                "content": "The MODBUS protocol defines application messages.",
            },
        ]
        tonr_rows = hybrid_pipeline._mark_relevance(
            rows, "technical_documentation",
            "How does the TONR timer accumulate elapsed time?",
        )
        self.assertEqual(
            [row["chunk_id"] for row in tonr_rows if row["relevant"]],
            ["tonr"],
        )
        modbus_rows = hybrid_pipeline._mark_relevance(
            rows, "technical_documentation",
            "What does Modbus define for application messages?",
        )
        self.assertEqual(
            [row["chunk_id"] for row in modbus_rows if row["relevant"]],
            ["modbus"],
        )

    def test_rrf_deduplicates_exact_duplicate_content_and_keeps_best_rank(self):
        dense = [
            {"chunk_id": "best", "content": "same content", "similarity": 0.9},
            {"chunk_id": "duplicate", "content": " SAME   CONTENT ", "similarity": 0.8},
        ]
        fused = hybrid_pipeline._rrf_fuse(dense, [], top_k=5)
        self.assertEqual([row["chunk_id"] for row in fused], ["best"])

    def test_ton_input_low_before_pt_is_validated_against_evidence(self):
        question = "What happens if a TON timer IN goes LOW before PT expires?"
        answer = {
            "status": "generated",
            "answer": (
                "If IN goes FALSE before PT expires, Q remains FALSE and ET resets to T#0s. [S1] "
                "This is standard non-retentive TON timer behavior, unlike TONR. [S1]"
            ),
        }
        result = hybrid_pipeline.validate_answer(
            question, answer, [_codesys_ton_evidence()], "technical_documentation"
        )
        self.assertTrue(result["valid"], result["issues"])

    def test_ton_input_low_after_pt_is_validated_against_evidence(self):
        question = "What happens if a TON timer IN goes LOW after PT expires?"
        answer = {
            "status": "generated",
            "answer": (
                "If IN goes FALSE after PT expires, Q becomes FALSE and ET resets to T#0s. [S1] "
                "This is standard non-retentive TON timer behavior, unlike TONR. [S1]"
            ),
        }
        result = hybrid_pipeline.validate_answer(
            question, answer, [_codesys_ton_evidence()], "technical_documentation"
        )
        self.assertTrue(result["valid"], result["issues"])

    def test_tonr_multi_period_accumulation_requires_retention_and_reset_evidence(self):
        question = "How does the TONR timer accumulate elapsed time across multiple periods?"
        answer = {
            "status": "generated",
            "answer": (
                "TONR is retentive and accumulates elapsed time across multiple timing periods "
                "until its R input resets it. [S1]"
            ),
        }
        result = hybrid_pipeline.validate_answer(
            question, answer, [_siemens_tonr_evidence()], "technical_documentation"
        )
        self.assertTrue(result["valid"], result["issues"])

        unsupported = hybrid_pipeline.validate_answer(
            question, answer, [_codesys_ton_evidence()], "technical_documentation"
        )
        self.assertFalse(unsupported["valid"])
        self.assertTrue(any("not established" in issue for issue in unsupported["issues"]))

    def test_ton_vs_tonr_comparison_validates_both_evidence_sources(self):
        question = "Explain the difference between TON and TONR."
        answer = {
            "status": "generated",
            "answer": (
                "Standard non-retentive TON resets when IN becomes FALSE: Q becomes FALSE and ET "
                "returns to T#0s. [S1]\n\n"
                "TONR is retentive and accumulates elapsed time across multiple timing periods "
                "until its R input resets it. [S2]"
            ),
        }
        result = hybrid_pipeline.validate_answer(
            question, answer,
            [_codesys_ton_evidence(), _siemens_tonr_evidence()],
            "technical_documentation",
        )
        self.assertTrue(result["valid"], result["issues"])

    def test_tonr_question_abstains_when_retrieval_has_no_supporting_evidence(self):
        retrieval = {
            "query": "TONR timer",
            "dense": {"results": []},
            "bm25": {"results": []},
            "hybrid": {"results": []},
            "graph": {"evidence": [], "nodes": [], "relationships": []},
            "metrics": {},
        }
        with patch.object(hybrid_pipeline, "retrieve_hybrid", return_value=retrieval), \
             patch.object(hybrid_pipeline.pipeline, "generate_answer") as generate:
            result = hybrid_pipeline.answer_hybrid_question(
                "How does a TONR timer retain elapsed time?", generate=True
            )
        self.assertEqual(result["generation"]["status"], "insufficient_evidence")
        generate.assert_not_called()

    def test_ton_vs_tonr_comparison_falls_back_to_both_retrieved_sources(self):
        codesys = _codesys_ton_evidence()
        siemens = _siemens_tonr_evidence()
        retrieval = {
            "dense": {"results": [codesys, siemens]},
            "bm25": {"results": [codesys, siemens]},
            "hybrid": {"results": [codesys, siemens]},
            "graph": {"evidence": [], "nodes": [], "relationships": []},
            "metrics": {},
        }
        incomplete = {"status": "generated", "answer": "TON and TONR are timers. [S1]"}
        with patch.object(hybrid_pipeline, "retrieve_hybrid", return_value=retrieval), \
             patch.object(hybrid_pipeline.pipeline, "generate_answer", return_value=incomplete):
            result = hybrid_pipeline.answer_hybrid_question(
                "Explain the difference between TON and TONR.", generate=True
            )
        self.assertEqual(result["generation"]["provider"], "evidence_template")
        self.assertIn("Q becomes FALSE and ET returns to T#0s", result["generation"]["answer"])
        self.assertIn("accumulates elapsed time across multiple timing periods", result["generation"]["answer"])
        self.assertEqual(
            [citation["source_file"] for citation in result["generation"]["citations"]],
            ["codesys_ton.md", "siemens_s7_1200_timers.md"],
        )
        self.assertTrue(result["debug_report"]["answer_validation"]["valid"])

    def test_graph_relevance_accepts_plc_dependency_evidence(self):
        question = "Which variables and function blocks are connected to Motor_1?"
        evidence = {
            "chunk_id": "kg:Motor_1",
            "source_type": "knowledge_graph",
            "content": (
                "Knowledge-graph entity: Motor_1 (Variable).\n"
                "Relationship: Motor_1 -[USED_BY]-> Run_Timer (FunctionBlockInvocation)."
            ),
            "entity": {"properties": {"name": "Motor_1"}},
        }
        marked = hybrid_pipeline._mark_relevance(
            [evidence], "knowledge_graph", question
        )
        self.assertTrue(marked[0]["relevant"], marked[0]["relevance_reason"])

    def test_technical_documentation_search_includes_pdf_sources(self):
        empty = {"results": [], "latency_ms": 0.0}
        graph = {"nodes": [], "relationships": [], "evidence": [], "node_count": 0}
        with patch.object(
            hybrid_pipeline.plc_semantic_search,
            "retrieve_components",
            return_value={"dense": dict(empty), "bm25": dict(empty)},
        ) as retrieve, patch.object(
            hybrid_pipeline.graph_retrieval, "retrieve_graph", return_value=graph
        ):
            hybrid_pipeline.retrieve_hybrid("What does the Modbus protocol specify?", model=object())
        self.assertEqual(
            retrieve.call_args.kwargs["source_types"],
            ["external_documentation", "technical_pdf"],
        )

    def test_top_k_is_bounded(self):
        with self.assertRaisesRegex(ValueError, "between 1 and 20"):
            hybrid_pipeline.retrieve_hybrid("motor", top_k=0)

    def test_rrf_combines_rankings_and_deduplicates_by_chunk_id(self):
        dense = [
            {"chunk_id": "shared", "content": "dense source", "similarity": 0.9},
            {"chunk_id": "dense-only", "content": "dense only", "similarity": 0.8},
        ]
        bm25 = [
            {"chunk_id": "shared", "content": "sparse source", "bm25_score": 4.0},
            {"chunk_id": "sparse-only", "content": "sparse only", "bm25_score": 3.0},
        ]
        fused = hybrid_pipeline._rrf_fuse(dense, bm25, top_k=3)
        shared = next(row for row in fused if row["chunk_id"] == "shared")
        self.assertEqual(len(fused), 3)
        self.assertEqual(shared["retrieval_sources"], ["bm25", "dense"])
        self.assertAlmostEqual(shared["rrf_score"], 2 / 61)
        self.assertEqual(shared["dense_rank"], 1)
        self.assertEqual(shared["bm25_rank"], 1)

    def test_rrf_uses_document_authority_only_to_break_score_ties(self):
        dense = [
            {"chunk_id": "generic", "source_authority": "official_vendor_documentation"},
            {"chunk_id": "standard", "source_authority": "official_standards_organization"},
        ]
        bm25 = [
            {"chunk_id": "standard", "source_authority": "official_standards_organization"},
            {"chunk_id": "generic", "source_authority": "official_vendor_documentation"},
        ]
        fused = hybrid_pipeline._rrf_fuse(dense, bm25, top_k=2)
        self.assertEqual([row["chunk_id"] for row in fused], ["standard", "generic"])
        self.assertEqual(fused[0]["rrf_score"], fused[1]["rrf_score"])

    def test_vendor_specific_technical_question_excludes_other_vendor_docs(self):
        rows = [
            {
                "chunk_id": "codesys-ton", "source_type": "external_documentation",
                "vendor": "CODESYS", "content": "TON timer delay output.",
            },
            {
                "chunk_id": "siemens-ton", "source_type": "external_documentation",
                "vendor": "Siemens", "content": "TON timer delay output.",
            },
        ]
        marked = hybrid_pipeline._mark_relevance(
            rows, "technical_documentation", "How does the Siemens TON timer work?"
        )
        self.assertFalse(marked[0]["relevant"])
        self.assertTrue(marked[1]["relevant"])

    def test_general_technical_documentation_is_not_timer_only(self):
        question = "What does the Modbus Application Protocol specify?"
        parsed = hybrid_pipeline.classify_query(question)
        self.assertEqual(parsed["intent"], "technical_documentation")
        self.assertEqual(parsed["retrieval_query"], question)
        marked = hybrid_pipeline._mark_relevance(
            [{
                "chunk_id": "modbus:1",
                "source_type": "external_documentation",
                "content": "The MODBUS Application Protocol defines communication messages.",
            }],
            parsed["intent"],
            question,
        )
        self.assertTrue(marked[0]["relevant"])
        boilerplate = hybrid_pipeline._mark_relevance(
            [{
                "chunk_id": "cover:1",
                "source_type": "technical_pdf",
                "content": "IEC 61131-3:2025 International Standard.",
            }],
            parsed["intent"],
            "What does IEC 61131-3 say about Structured Text?",
        )
        self.assertFalse(boilerplate[0]["relevant"])

    def test_exact_plc_identifiers_admit_general_and_reference_lookup_evidence(self):
        question = "How does Run_Timer control the pump?"
        general = hybrid_pipeline._mark_relevance(
            [{"chunk_id": "timer:1", "content": "Run_Timer is called when the pump starts."}],
            "general_plc",
            question,
        )
        self.assertTrue(general[0]["relevant"])
        lookup = hybrid_pipeline._mark_relevance(
            [{"chunk_id": "p101:1", "content": "P101 is a pump tag in the source program."}],
            "identifier_lookup",
            "Find all references to P101.",
        )
        self.assertTrue(lookup[0]["relevant"])

    def test_context_retains_hybrid_graph_and_linked_documents(self):
        chunk = {
            "chunk_id": "chunk:1",
            "source_file": "Motor_Control.st",
            "content": "Motor condition",
        }
        graph_evidence = [
            {"chunk_id": "kg:variable:1", "source_file": "Motor_Control.st", "content": "Motor_1"},
        ]
        retrieval = {
            "dense": {"results": [chunk]},
            "bm25": {"results": [chunk]},
            "hybrid": {"results": [chunk]},
            "graph": {
                "evidence": graph_evidence,
                "nodes": [{"id": "variable:1"}],
                "relationships": [{"id": "rel:1"}],
            },
        }
        context = hybrid_pipeline.assemble_context(retrieval)
        self.assertEqual([row["chunk_id"] for row in context["passages"]], ["chunk:1"])
        self.assertEqual([row["chunk_id"] for row in context["associated_documents"]], ["chunk:1"])
        self.assertEqual(context["graph_entities"], [{"id": "variable:1"}])
        self.assertEqual(context["graph_relationships"], [{"id": "rel:1"}])

    def test_context_links_exact_function_block_metadata_to_graph_entity(self):
        retrieval = {
            "dense": {"results": []},
            "bm25": {"results": []},
            "hybrid": {"results": [{
                "chunk_id": "doc:ton", "document_title": "CODESYS TON",
                "source_file": "ton.html", "source_url": "https://example.org/ton",
                "function_block": "TON",
            }]},
            "graph": {
                "evidence": [],
                "nodes": [{"id": "function-block:ton", "properties": {"name": "TON"}}],
                "relationships": [],
            },
        }
        context = hybrid_pipeline.assemble_context(retrieval)
        self.assertEqual(context["graph_document_links"], [{
            "entity_id": "function-block:ton",
            "entity_name": "TON",
            "document_chunk_id": "doc:ton",
            "document_title": "CODESYS TON",
            "source_file": "ton.html",
            "source_url": "https://example.org/ton",
        }])

    def test_no_relevant_evidence_abstains_without_calling_generation(self):
        retrieval = {
            "query": "motor",
            "dense": {"results": []},
            "bm25": {"results": []},
            "hybrid": {"results": []},
            "graph": {"evidence": [], "nodes": [], "relationships": []},
            "metrics": {},
        }
        with patch.object(hybrid_pipeline, "retrieve_hybrid", return_value=retrieval), \
             patch.object(hybrid_pipeline.pipeline, "generate_answer", side_effect=RuntimeError("provider unavailable")) as generate:
            result = hybrid_pipeline.answer_hybrid_question("motor", generate=True)
        self.assertEqual(result["retrieval"], retrieval)
        self.assertEqual(result["generation"]["status"], "insufficient_evidence")
        generate.assert_not_called()
        self.assertIn("graph_entities", result["context"])

    def test_ton_input_high_low_question_returns_complete_reset_behavior(self):
        question = "How does a TON timer’s IN input affect Q and ET when the input goes high and then low?"
        codesys_evidence = {
            "chunk_id": "codesys-ton",
            "source_file": "codesys_ton.md",
            "document_title": "CODESYS Standard Library — TON",
            "source_url": "https://content.helpme-codesys.com/en/libs/Standard/3.5.22.0/Timer/TON.html",
            "source_type": "external_documentation",
            "vendor": "CODESYS",
            "function_block": "TON",
            "section_name": "CODESYS Standard Library — TON",
            "content": (
                "TON is a standard non-retentive on-delay function block. A rising edge at IN "
                "starts the delay counter. While IN remains TRUE, ET reports elapsed time and "
                "advances toward PT. Q becomes TRUE when IN is TRUE and PT has elapsed. When IN "
                "changes from TRUE to FALSE, the falling edge resets the delay counter: Q becomes "
                "FALSE and ET returns to T#0s. If IN goes FALSE before PT expires, Q never becomes "
                "TRUE and ET resets. If IN goes FALSE after PT expires, Q becomes FALSE and ET "
                "resets on the falling edge. This non-retentive TON behavior is distinct from a "
                "retentive TONR timer."
            ),
        }
        retrieval = {
            "dense": {"results": [codesys_evidence]},
            "bm25": {"results": [codesys_evidence]},
            "hybrid": {"results": [codesys_evidence]},
            "graph": {"evidence": [], "nodes": [], "relationships": []},
            "metrics": {},
        }
        incomplete_answer = {
            "status": "generated",
            "answer": "A rising edge starts the timer and Q becomes true after PT. [S1]",
            "citations": [{"id": "S1"}],
        }
        with patch.object(hybrid_pipeline, "retrieve_hybrid", return_value=retrieval), \
             patch.object(hybrid_pipeline.pipeline, "generate_answer", return_value=incomplete_answer) as generate:
            result = hybrid_pipeline.answer_hybrid_question(question, generate=True)

        answer = result["generation"]["answer"]
        self.assertEqual(generate.call_count, 2)
        self.assertEqual(result["generation"]["provider"], "evidence_template")
        self.assertIn("before PT", answer)
        self.assertIn("after PT", answer)
        self.assertRegex(answer, r"(?is)IN goes FALSE.*?Q remains FALSE.*?ET resets to T#0s")
        self.assertRegex(answer, r"(?is)IN goes FALSE after PT.*?Q becomes FALSE.*?ET resets to T#0s")
        self.assertIn("non-retentive TON", answer)
        self.assertIn("TONR", answer)
        self.assertTrue(result["debug_report"]["answer_validation"]["valid"])

    def test_ton_provider_error_is_not_hidden_by_evidence_fallback(self):
        question = "How does a TON timer’s IN input affect Q and ET when the input goes high and then low?"
        codesys_evidence = {
            "chunk_id": "codesys-ton",
            "source_file": "codesys_ton.md",
            "source_url": "https://content.helpme-codesys.com/en/libs/Standard/3.5.22.0/Timer/TON.html",
            "vendor": "CODESYS",
            "function_block": "TON",
            "content": (
                "A rising edge at IN starts the delay counter. A falling edge resets it. "
                "Q becomes FALSE and ET resets to T#0s. TON is non-retentive, unlike TONR."
            ),
        }
        retrieval = {
            "dense": {"results": [codesys_evidence]},
            "bm25": {"results": [codesys_evidence]},
            "hybrid": {"results": [codesys_evidence]},
            "graph": {"evidence": [], "nodes": [], "relationships": []},
            "metrics": {},
        }
        provider_error = {
            "status": "api_error",
            "answer": None,
            "message": "OpenRouter returned HTTP 429.",
        }
        with patch.object(hybrid_pipeline, "retrieve_hybrid", return_value=retrieval), \
             patch.object(hybrid_pipeline.pipeline, "generate_answer", return_value=provider_error):
            result = hybrid_pipeline.answer_hybrid_question(question, generate=True)

        self.assertEqual(result["generation"]["status"], "api_error")
        self.assertEqual(result["generation"]["message"], "OpenRouter returned HTTP 429.")
        self.assertEqual(result["retrieval"], retrieval)


if __name__ == "__main__":
    unittest.main()
