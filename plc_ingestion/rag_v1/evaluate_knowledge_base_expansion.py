"""Evaluate retrieval coverage for the curated PLC documentation expansion."""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[2]
INDEX = ROOT / "plc_ingestion" / "rag_v1" / "index"
QUESTIONS = ROOT / "plc_ingestion" / "rag_v1" / "evaluation" / "knowledge_base_expansion_questions.jsonl"
RESULTS = ROOT / "plc_ingestion" / "rag_v1" / "evaluation" / "knowledge_base_expansion_results.jsonl"
REPORT = ROOT / "plc_ingestion" / "rag_v1" / "reports" / "knowledge_base_expansion_evaluation.json"
MANIFEST = ROOT / "plc_ingestion" / "rag_v1" / "data" / "knowledge_base_manifest.json"
TOP_K = 5


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_document_manifest() -> dict:
    metadata = read_jsonl(INDEX / "embedding_metadata.jsonl")
    grouped = defaultdict(list)
    for row in metadata:
        if row.get("source_type") in {
            "technical_pdf",
            "external_documentation",
            "engineering_documentation",
        }:
            grouped[row.get("source_file")].append(row)

    documents = []
    for source_file, rows in sorted(grouped.items()):
        row = rows[0]
        path = ROOT / source_file
        sidecar = path.with_name(f"{path.stem}.metadata.json")
        sidecar_metadata = json.loads(sidecar.read_text(encoding="utf-8")) if sidecar.is_file() else {}
        documents.append(
            {
                "document_name": row.get("document_title"),
                "source_file": source_file,
                "format": path.suffix.lstrip(".").lower(),
                "source_type": row.get("source_type"),
                "publisher": row.get("publisher"),
                "vendor": row.get("vendor"),
                "plc_family": row.get("plc_family"),
                "programming_language": row.get("programming_language"),
                "technical_topic": row.get("technical_topic"),
                "function_block": row.get("function_block"),
                "version": row.get("source_version"),
                "publication_date": row.get("publication_date"),
                "source_url": row.get("source_url"),
                "source_authority": row.get("source_authority"),
                "page_numbers": sorted(
                    {item["page_number"] for item in rows if item.get("page_number") is not None}
                ),
                "indexed_chunk_count": len(rows),
                "content_sha256": sidecar_metadata.get("content_sha256"),
            }
        )

    manifest = {
        "schema_version": "plc-rag-knowledge-base-manifest/1.0",
        "index_vector_count": json.loads((INDEX / "index_manifest.json").read_text())["vector_count"],
        "curated_document_count": len(documents),
        "documents": documents,
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def evaluate() -> dict:
    from sentence_transformers import SentenceTransformer

    from .pipeline import retrieve

    questions = read_jsonl(QUESTIONS)
    if len(questions) < 25 or len(questions) > 30:
        raise ValueError(f"Expected 25-30 evaluation questions, found {len(questions)}")
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", local_files_only=True)
    rows = []

    for question in questions:
        result = retrieve(question["question"], top_k=TOP_K, model=model)
        retrieved = []
        for item in result["results"]:
            retrieved.append(
                {
                    "chunk_id": item.get("chunk_id"),
                    "source_file": item.get("source_file"),
                    "document_title": item.get("document_title"),
                    "page_number": item.get("page_number"),
                    "section_name": item.get("section_name"),
                    "source_url": item.get("source_url"),
                    "publisher": item.get("publisher"),
                    "similarity": item.get("similarity"),
                    "excerpt": str(item.get("content") or "")[:700],
                }
            )

        expected = set(question["expected_sources"])
        found = {item["source_file"] for item in retrieved}
        matched = sorted(expected.intersection(found))
        rows.append(
            {
                **question,
                "retrieved_source_coverage_at_5": (
                    len(matched) / len(expected) if expected else None
                ),
                "expected_sources_found": matched,
                "expected_source_hit_at_5": bool(matched) if expected else None,
                "latency_ms": result["latency_ms"],
                "retrieved_evidence": retrieved,
                "answer_generation": "not_run",
            }
        )

    grouped = defaultdict(list)
    for row in rows:
        grouped[row["category"]].append(row)
    supported_rows = [row for row in rows if row["expectation"] == "supported"]
    summary = {
        "question_count": len(rows),
        "top_k": TOP_K,
        "index_vector_count": json.loads((INDEX / "index_manifest.json").read_text())["vector_count"],
        "retrieval": "existing dense + BM25 reciprocal-rank fusion",
        "supported_question_source_hit_rate_at_5": mean(
            row["expected_source_hit_at_5"] for row in supported_rows
        ),
        "mean_retrieval_latency_ms": mean(row["latency_ms"] for row in rows),
        "median_retrieval_latency_ms": median(row["latency_ms"] for row in rows),
        "categories": {
            category: {
                "count": len(category_rows),
                "supported_source_hit_rate_at_5": (
                    mean(row["expected_source_hit_at_5"] for row in category_rows
                         if row["expectation"] == "supported")
                    if any(row["expectation"] == "supported" for row in category_rows)
                    else None
                ),
                "mean_latency_ms": mean(row["latency_ms"] for row in category_rows),
            }
            for category, category_rows in sorted(grouped.items())
        },
        "generation_statuses": dict(
            Counter(row["answer_generation"] for row in rows)
        ),
        "limitations": [
            "Source-hit labels assess retrieval coverage, not whether a generated answer is technically correct.",
            "The five-result cutoff is a navigation check; an absent label is not proof that no evidence exists elsewhere in the corpus.",
            "The four insufficient-evidence questions require an answer-generation abstention check; the local Ollama endpoint was unavailable during this run.",
        ],
    }

    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    manifest = write_document_manifest()
    report = {
        "summary": summary,
        "questions": rows,
        "citation_policy": "Citations are retrieved chunk IDs, source files, page numbers, sections, and source URLs as present in indexed metadata; no page values are inferred.",
        "document_manifest": str(MANIFEST.relative_to(ROOT)),
        "curated_document_count": manifest["curated_document_count"],
    }
    REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"report: {REPORT}")
    return report


if __name__ == "__main__":
    evaluate()
