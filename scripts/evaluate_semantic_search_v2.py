#!/usr/bin/env python3
"""Evaluate a broader, manually reviewed Week 10 semantic-search query set."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app import plc_semantic_search
from sentence_transformers import SentenceTransformer

ARTIFACT_DIR = ROOT / "plc_ingestion" / "semantic_search"
TOP_K = 5
TARGET_PRECISION_AT_5 = 0.7

REVIEWED_CASES: list[dict[str, Any]] = [
    {
        "query": (
            "What does the TK101 process documentation say about P101 transfer, "
            "level measurement and operating safety?"
        ),
        "relevant_chunk_ids": [
            "chunk:27ff32320558c5",
            "chunk:164d29a2192eb8",
            "chunk:dfeecd7b45c796",
            "chunk:0750b16e44ad63",
            "chunk:7666c0c1945d48",
            "chunk:b8bb4fd5a54341",
            "chunk:e2ce91ceab3f07",
            "chunk:9fafeacb520eaa",
        ],
        "annotation_note": (
            "Transfer route, tank-level context and measurement, pump protection, "
            "and associated P101 pressure/valve evidence."
        ),
    },
    {
        "query": (
            "What sensors and operating or alarm limits are specified for the "
            "P101 and pasteurizer process?"
        ),
        "relevant_chunk_ids": [
            "chunk:27ff32320558c5",
            "chunk:7666c0c1945d48",
            "chunk:dfeecd7b45c796",
            "chunk:e2ce91ceab3f07",
            "chunk:8bc35a24076565",
            "chunk:164d29a2192eb8",
            "chunk:9fafeacb520eaa",
        ],
        "annotation_note": (
            "Process route plus documented level, pressure, valve and pasteurizer "
            "temperature measurements or limits."
        ),
    },
    {
        "query": (
            "How do PLC code and project requirements identify or handle "
            "emergency-stop, operator-stop, jam, or invalid-input conditions "
            "for motors and conveyors?"
        ),
        "relevant_chunk_ids": [
            "chunk:52bc9348b4f009",
            "chunk:21105e402292fd",
            "chunk:5a4f3eed4334da",
            "chunk:ebf9d139ca1659",
            "chunk:0d1939dffcb71b",
            "chunk:57dbf557ebeb53",
            "chunk:2e0fd759185d1a",
        ],
        "annotation_note": (
            "Reviewed code comments and PLC project requirements that identify "
            "stop inputs or specify motor/conveyor stop behavior."
        ),
    },
    {
        "query": (
            "Which PLC array-processing blocks consume PT arrays, and what "
            "outputs do they compute?"
        ),
        "relevant_chunk_ids": [
            "chunk:4f31d6bb21a670",
            "chunk:d099b7794fddbe",
            "chunk:9c2d2de051dbe8",
            "chunk:16afb986a8ed1d",
            "chunk:5f7ac61a5628b0",
            "chunk:ef0a4d771a3efd",
            "chunk:23146501feedcf",
            "chunk:2132a0b2420a60",
            "chunk:bb1dd4fc8c8123",
        ],
        "annotation_note": (
            "Reviewed functions and function blocks operating on PT arrays, "
            "including their returned or computed values."
        ),
    },
    {
        "query": (
            "Which PLC code examples configure task0 at T#20ms and assign "
            "a program instance to it?"
        ),
        "relevance_rule": (
            "PLC-code chunks containing both the requested task interval "
            "and its program-instance assignment."
        ),
    },
    {
        "query": (
            "How does the motor-control code use a TON to delay the "
            "motor-running status after startup?"
        ),
        "relevant_chunk_ids": ["chunk:3601c4774b0f20"],
        "annotation_note": (
            "The Motor_Control program declares and invokes the TON, then "
            "assigns its Q output to Motor_Running."
        ),
    },
    {
        "query": (
            "What operator actions or conditions are required to reset PLC "
            "equipment after a fault or jam?"
        ),
        "relevant_chunk_ids": [
            "chunk:6636efd5265f9f",
            "chunk:04684380883814",
        ],
        "annotation_note": (
            "The tank fault requires cause confirmation before reset; the "
            "conveyor jam requires reset before restart."
        ),
    },
]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def evaluate() -> dict[str, Any]:
    manifest, metadata, _, _, _ = plc_semantic_search.load_artifacts(ARTIFACT_DIR)
    available_ids = {row["chunk_id"] for row in metadata}
    cases = [dict(case) for case in REVIEWED_CASES]

    task_interval = "TASK task0(INTERVAL := T#20ms"
    task_assignment = "PROGRAM instance0 WITH task0"
    task_case = next(
        case for case in cases if case.get("relevance_rule")
    )
    task_case["relevant_chunk_ids"] = sorted(
        row["chunk_id"]
        for row in metadata
        if row.get("source_type") == "plc_code"
        and task_interval in row.get("content", "")
        and task_assignment in row.get("content", "")
    )

    for case in cases:
        relevant_ids = set(case["relevant_chunk_ids"])
        if not relevant_ids:
            raise ValueError(f"No relevance labels found for: {case['query']}")
        missing_ids = relevant_ids - available_ids
        if missing_ids:
            raise ValueError(
                f"Unknown relevance labels for {case['query']}: "
                f"{sorted(missing_ids)}"
            )

    model = SentenceTransformer(manifest["model_name"], local_files_only=True)
    results: list[dict[str, Any]] = []
    for case in cases:
        relevant = set(case["relevant_chunk_ids"])
        hybrid = plc_semantic_search.search(
            case["query"],
            top_k=TOP_K,
            artifact_dir=ARTIFACT_DIR,
            model=model,
            hybrid=True,
            min_similarity=-1.0,
        )
        dense = plc_semantic_search.search(
            case["query"],
            top_k=TOP_K,
            artifact_dir=ARTIFACT_DIR,
            model=model,
            hybrid=False,
            min_similarity=-1.0,
        )
        ranked_ids = [row["chunk_id"] for row in hybrid["results"]]
        dense_ids = [row["chunk_id"] for row in dense["results"]]
        hits = len(relevant.intersection(ranked_ids))
        dense_hits = len(relevant.intersection(dense_ids))
        results.append(
            {
                "query": case["query"],
                "relevant_chunk_ids": sorted(relevant),
                "ranked_chunk_ids_at_5": ranked_ids,
                "hits_at_5": hits,
                "precision_at_5": hits / TOP_K,
                "recall_at_5": hits / len(relevant),
                "dense_baseline_retrieved_chunk_ids": dense_ids,
                "dense_baseline_precision_at_5": dense_hits / TOP_K,
                "annotation_note": case.get("annotation_note"),
                "relevance_rule": case.get("relevance_rule"),
            }
        )

    mean_precision = sum(row["precision_at_5"] for row in results) / len(results)
    mean_dense_precision = sum(
        row["dense_baseline_precision_at_5"] for row in results
    ) / len(results)
    summary = {
        "query_count": len(results),
        "mean_precision_at_5": mean_precision,
        "max_possible_precision_at_5_from_labels": sum(
            min(TOP_K, len(case["relevant_chunk_ids"])) / TOP_K
            for case in cases
        )
        / len(cases),
        "dense_baseline_precision_at_5": mean_dense_precision,
        "precision_at_5_delta": mean_precision - mean_dense_precision,
        "target_precision_at_5": TARGET_PRECISION_AT_5,
        "target_met": mean_precision >= TARGET_PRECISION_AT_5,
        "label_count": sum(len(case["relevant_chunk_ids"]) for case in cases),
        "model_name": manifest["model_name"],
        "retrieval_method": "dense cosine + BM25 reciprocal-rank fusion",
        "evaluation_scope": (
            "Seven manually reviewed queries, including broader multi-evidence "
            "information needs and targeted fact-finding checks; "
            "not directly comparable to the original 12-query evaluation."
        ),
    }

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    query_rows = [
        {
            "query": case["query"],
            "relevant_chunk_ids": case["relevant_chunk_ids"],
            "annotation_note": case.get("annotation_note"),
            "relevance_rule": case.get("relevance_rule"),
        }
        for case in cases
    ]
    _write_jsonl(ARTIFACT_DIR / "evaluation_queries_v2.jsonl", query_rows)
    _write_jsonl(ARTIFACT_DIR / "evaluation_results_v2.jsonl", results)
    (ARTIFACT_DIR / "evaluation_summary_v2.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )

    print(json.dumps(summary, indent=2))
    for row in results:
        print(
            f"P@5={row['precision_at_5']:.2f} "
            f"({row['hits_at_5']}/{TOP_K}) | {row['query']}"
        )
    return summary


if __name__ == "__main__":
    evaluate()
