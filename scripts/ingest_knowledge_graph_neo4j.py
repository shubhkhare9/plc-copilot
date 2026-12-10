#!/usr/bin/env python3
"""Idempotently ingest Knowledge Graph V1 JSONL files into a local Neo4j DB."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
GRAPH_DIR = ROOT / "plc_ingestion" / "knowledge_graph_v1"


def load_dotenv(path: Path = ROOT / ".env"):
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def batches(rows, size):
    for start in range(0, len(rows), size):
        yield rows[start:start + size]


def neo4j_properties(properties):
    """Neo4j properties are scalar/scalar-list only; retain complex data as JSON."""
    flat = {}
    for key, value in (properties or {}).items():
        if value is None:
            continue
        if isinstance(value, (str, int, float, bool)):
            flat[key] = value
        elif isinstance(value, list) and all(v is None or isinstance(v, (str, int, float, bool)) for v in value):
            flat[key] = [v for v in value if v is not None]
        else:
            flat[key + "_json"] = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    return flat


def import_graph(uri, user, password, database, batch_size):
    try:
        from neo4j import GraphDatabase
    except ImportError as exc:
        raise SystemExit("Neo4j driver missing. Install with: python -m pip install 'neo4j>=5,<7'") from exc

    nodes = read_jsonl(GRAPH_DIR / "graph_entities.jsonl")
    edges = read_jsonl(GRAPH_DIR / "graph_relationships.jsonl")
    valid_nodes, invalid_nodes = [], 0
    for n in nodes:
        if isinstance(n, dict) and n.get("id") and re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", str(n.get("type", "Entity"))): valid_nodes.append(n)
        else: invalid_nodes += 1
    node_ids = {n["id"] for n in valid_nodes}
    valid_edges, invalid_edges, missing_refs = [], 0, 0
    for r in edges:
        if not isinstance(r, dict) or not r.get("id") or not r.get("source") or not r.get("target") or not re.fullmatch(r"[A-Z][A-Z0-9_]*", str(r.get("type", "RELATED_TO"))):
            invalid_edges += 1; continue
        if r["source"] not in node_ids or r["target"] not in node_ids:
            missing_refs += 1; continue
        valid_edges.append(r)
    node_rows = []
    for n in valid_nodes:
        props = neo4j_properties(n.get("properties"))
        # `type` is the graph entity kind; preserve conflicting source property separately.
        if "type" in props:
            props["declared_type"] = props.pop("type")
        node_rows.append({"id": n["id"], "type": n.get("type", "Entity"), "properties": props})
    grouped_edges = defaultdict(list)
    for rel in valid_edges:
        rel_type = str(rel.get("type", "RELATED_TO"))
        if not re.fullmatch(r"[A-Z][A-Z0-9_]*", rel_type):
            raise ValueError(f"Unsafe relationship type in graph: {rel_type!r}")
        grouped_edges[rel_type].append({"id": rel["id"], "source": rel["source"],
                                        "target": rel["target"],
                                        "properties": neo4j_properties(rel.get("properties"))})

    with GraphDatabase.driver(uri, auth=(user, password)) as driver:
        driver.verify_connectivity()
        driver.execute_query(
            "CREATE CONSTRAINT entity_id IF NOT EXISTS FOR (n:Entity) REQUIRE n.id IS UNIQUE",
            database_=database)
        for batch in batches(node_rows, batch_size):
            driver.execute_query(
                "UNWIND $rows AS row MERGE (n:Entity {id: row.id}) "
                "SET n.type = row.type, n.entity_type = row.type, n += row.properties",
                parameters_={"rows": batch}, database_=database)
        for rel_type, rows in sorted(grouped_edges.items()):
            query = (f"UNWIND $rows AS row MATCH (s:Entity {{id: row.source}}) "
                     f"MATCH (t:Entity {{id: row.target}}) "
                     f"MERGE (s)-[r:`{rel_type}` {{id: row.id}}]->(t) "
                     "SET r += row.properties")
            for batch in batches(rows, batch_size):
                driver.execute_query(query, parameters_={"rows": batch}, database_=database)
        record, _, _ = driver.execute_query(
            "MATCH (n:Entity) WITH count(n) AS nodes "
            "MATCH ()-[r]->() RETURN nodes, count(r) AS relationships",
            database_=database)
        by_label, _, _ = driver.execute_query("MATCH (n:Entity) RETURN n.entity_type AS type, count(n) AS count ORDER BY type", database_=database)
        by_rel, _, _ = driver.execute_query("MATCH ()-[r]->() RETURN type(r) AS type, count(r) AS count ORDER BY type", database_=database)
        totals = record[0] if record else {"nodes": 0, "relationships": 0}
        report = {"database": database, "nodes": totals["nodes"], "relationships": totals["relationships"],
                  "nodes_by_type": {r["type"]: r["count"] for r in by_label},
                  "relationships_by_type": {r["type"]: r["count"] for r in by_rel},
                  "invalid_nodes_skipped": invalid_nodes, "invalid_relationships_skipped": invalid_edges,
                  "relationships_missing_references_skipped": missing_refs}
        (GRAPH_DIR / "neo4j_ingestion_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=1000)
    parser.add_argument("--uri", default=None)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    load_dotenv()
    uri = args.uri or os.getenv("NEO4J_URI", "bolt://localhost:7687")
    user = os.getenv("NEO4J_USER", "neo4j")
    password = os.getenv("NEO4J_PASSWORD")
    database = os.getenv("NEO4J_DATABASE", "neo4j")
    if not password:
        parser.error("Set NEO4J_PASSWORD in .env or the environment")
    if not (GRAPH_DIR / "graph_entities.jsonl").exists():
        parser.error("Build Knowledge Graph V1 first: python3 scripts/build_knowledge_graph_v1.py")
    import_graph(uri, user, password, database, args.batch_size)


if __name__ == "__main__":
    main()
