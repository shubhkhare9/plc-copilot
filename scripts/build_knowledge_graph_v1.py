#!/usr/bin/env python3
"""Build PLC Knowledge Graph V1 from existing graph/NLP JSONL."""
from __future__ import annotations

from collections import Counter, defaultdict
from hashlib import sha1
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
PARSED = ROOT / "plc_ingestion" / "parsed_v2"
DOCS = ROOT / "plc_ingestion" / "documentation_nlp"
OUT = ROOT / "plc_ingestion" / "knowledge_graph_v1"


def read_jsonl(path: Path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def norm(value):
    return re.sub(r"\s+", " ", str(value or "").strip().casefold())


def stable_id(prefix, *parts):
    key = "|".join(map(str, parts))
    return f"{prefix}:{sha1(key.encode('utf-8')).hexdigest()[:16]}"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    entities = {e["id"]: e for e in read_jsonl(PARSED / "plc_entities.jsonl")}
    relationships = {r["id"]: r for r in read_jsonl(PARSED / "plc_relationships.jsonl")}
    # The corpus-wide extraction captures declarations and data flow. Add the parser's
    # detailed sample model so statement-level structures are available for the demo.
    demo_path = PARSED / "demo" / "Motor_Control.knowledge_model.json"
    demo = json.loads(demo_path.read_text(encoding="utf-8")) if demo_path.exists() else {"entities": [], "relationships": []}
    entities.update({e["id"]: e for e in demo.get("entities", [])})
    relationships.update({r["id"]: r for r in demo.get("relationships", [])})
    plc_by_name = defaultdict(list)
    for entity in entities.values():
        if entity.get("type") == "Variable":
            name = norm(entity.get("properties", {}).get("name"))
            if name:
                plc_by_name[name].append(entity["id"])

    doc_entities = read_jsonl(DOCS / "engineering_entities.jsonl")
    docs = {}
    canonical = {}
    mention_counts = Counter()
    for row in doc_entities:
        source_id = row.get("source_id") or row.get("source_file") or "unknown"
        file_name = row.get("source_file") or "unknown"
        doc_id = stable_id("doc", source_id, file_name)
        docs[doc_id] = {"id": doc_id, "type": "EngineeringDocument", "properties": {
            "source_id": source_id, "file": file_name, "source_type": row.get("source_type")}}
        name = norm(row.get("normalized_name") or row.get("entity_text"))
        if not name:
            continue
        eid = stable_id("eng", source_id, name)
        if eid not in canonical:
            canonical[eid] = {"id": eid, "type": "EngineeringEntity", "properties": {
                "name": row.get("entity_text"), "normalized_name": name,
                "category": row.get("entity_type"), "source_id": source_id,
                "source_file": file_name, "descriptions": [], "evidence": []}}
        props = canonical[eid]["properties"]
        unit = row.get("source_unit")
        if unit and unit not in props["descriptions"]:
            props["descriptions"].append(unit)
        evidence = {"source_type": row.get("source_type"), "source_unit": unit,
                    "confidence": row.get("confidence"), "extraction_method": row.get("extraction_method")}
        if evidence not in props["evidence"]:
            props["evidence"].append(evidence)
        mention_counts[(doc_id, eid)] += 1

    for node in canonical.values():
        node["properties"]["mention_count"] = sum(
            count for (_, eid), count in mention_counts.items() if eid == node["id"])
    entities.update(docs)
    entities.update(canonical)

    for (doc_id, eid), count in mention_counts.items():
        rid = stable_id("kgrel", "MENTIONS", doc_id, eid)
        relationships[rid] = {"id": rid, "type": "MENTIONS", "source": doc_id,
                              "target": eid, "properties": {"mention_count": count}}

    # Exact normalized-name links only; fuzzy/semantic matches are deliberately omitted.
    for eid, entity in canonical.items():
        name = entity["properties"]["normalized_name"]
        for plc_id in plc_by_name.get(name, []):
            rid = stable_id("kgrel", "EXACT_TAG_MATCH", eid, plc_id)
            relationships[rid] = {"id": rid, "type": "EXACT_TAG_MATCH", "source": eid,
                                  "target": plc_id, "properties": {"match_method": "exact_normalized_name"}}

    entity_by_source_name = {(e["properties"]["source_id"], e["properties"]["normalized_name"]): eid
                             for eid, e in canonical.items()}
    docrels = read_jsonl(DOCS / "engineering_relationships.jsonl")
    for row in docrels:
        source_id = row.get("source_id") or row.get("source_file") or "unknown"
        src = entity_by_source_name.get((source_id, norm(row.get("source_entity_name"))))
        dst = entity_by_source_name.get((source_id, norm(row.get("target_entity_name"))))
        if not src or not dst:
            continue
        rid = stable_id("kgrel", row.get("relationship_id"), src, dst)
        relationships[rid] = {"id": rid, "type": row.get("relationship_type", "RELATED_TO"),
                              "source": src, "target": dst,
                              "properties": {"source_id": source_id, "source_file": row.get("source_file"),
                                             "evidence_text": row.get("evidence_text"),
                                             "extraction_method": row.get("extraction_method")}}

    for filename, rows in (("graph_entities.jsonl", entities.values()),
                           ("graph_relationships.jsonl", relationships.values())):
        with (OUT / filename).open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    entity_types = Counter(e["type"] for e in entities.values())
    relation_types = Counter(r["type"] for r in relationships.values())
    summary = {"schema_version": "plc-knowledge-graph/1.0", "release": "knowledge-graph-v1",
               "entities": len(entities), "relationships": len(relationships),
               "entity_types": dict(sorted(entity_types.items())),
               "relationship_types": dict(sorted(relation_types.items())),
               "inputs": ["parsed_v2/plc_entities.jsonl", "parsed_v2/plc_relationships.jsonl",
                          "documentation_nlp/engineering_entities.jsonl",
                          "documentation_nlp/engineering_relationships.jsonl"],
               "linking_policy": "Engineering entities link to PLC variables only by exact normalized-name equality.",
               "demo_model": "parsed_v2/demo/Motor_Control.knowledge_model.json",
               "entities_file": "graph_entities.jsonl", "relationships_file": "graph_relationships.jsonl"}
    (OUT / "graph_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
