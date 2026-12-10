"""Local retrieval over the generated PLC knowledge graph."""
from __future__ import annotations

from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
import json
import re
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
GRAPH_DIR = ROOT / "plc_ingestion" / "knowledge_graph_v1"
MAX_SEEDS = 8
MAX_NODES = 16
MAX_RELATIONSHIPS = 24
GENERIC_ANCHORS = {
    "program0",
    "config0",
    "resource0",
    "res0",
    "instance0",
    "task0",
}

_TOKEN_RE = re.compile(r"[a-z0-9_]+", re.IGNORECASE)


def _tokens(value: object) -> set[str]:
    tokens: set[str] = set()
    for token in _TOKEN_RE.findall(str(value or "").casefold()):
        tokens.add(token)
        if token.endswith("s") and len(token) > 4:
            tokens.add(token[:-1])
        tokens.update(part for part in token.split("_") if len(part) > 1)
    return tokens


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {path} at line {line_number}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"Expected a JSON object in {path} at line {line_number}")
            rows.append(row)
    return rows


@lru_cache(maxsize=2)
def load_graph(graph_dir: Path = GRAPH_DIR) -> dict[str, Any]:
    """Load graph rows and bounded traversal indexes once per graph directory."""
    nodes = _read_jsonl(graph_dir / "graph_entities.jsonl")
    relationships = _read_jsonl(graph_dir / "graph_relationships.jsonl")
    nodes_by_id = {node["id"]: node for node in nodes if node.get("id")}
    adjacency: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for relationship in relationships:
        source = relationship.get("source")
        target = relationship.get("target")
        if (
            isinstance(source, str)
            and isinstance(target, str)
            and source in nodes_by_id
            and target in nodes_by_id
        ):
            adjacency[source].append(relationship)
            adjacency[target].append(relationship)

    postings: dict[str, set[str]] = defaultdict(set)
    frequencies: Counter[str] = Counter()
    for node_id, node in nodes_by_id.items():
        properties = node.get("properties") or {}
        searchable = " ".join(
            [
                str(node.get("type") or ""),
                str(node_id),
                json.dumps(properties, ensure_ascii=False, sort_keys=True),
            ]
        )
        terms = _tokens(searchable)
        frequencies.update(terms)
        for term in terms:
            postings[term].add(node_id)

    return {
        "nodes": nodes_by_id,
        "relationships": relationships,
        "adjacency": dict(adjacency),
        "postings": dict(postings),
        "frequencies": frequencies,
        "node_count": len(nodes_by_id),
        "relationship_count": len(relationships),
    }


def _display_name(node: dict[str, Any]) -> str:
    properties = node.get("properties") or {}
    return str(
        properties.get("name")
        or properties.get("instance")
        or properties.get("target")
        or properties.get("expression")
        or node.get("id")
        or "unnamed entity"
    )


def _evidence_content(
    node: dict[str, Any],
    relationships: list[dict[str, Any]],
    nodes_by_id: dict[str, dict[str, Any]],
) -> str:
    properties = node.get("properties") or {}
    facts = [
        f"Knowledge-graph entity: {_display_name(node)} ({node.get('type', 'Entity')})."
    ]
    for key, value in properties.items():
        if value is None or value == "" or key in {"name"}:
            continue
        rendered = json.dumps(value, ensure_ascii=False)
        if len(rendered) > 500:
            rendered = rendered[:497] + "..."
        facts.append(f"{key}: {rendered}")

    for relationship in relationships:
        other_id = (
            relationship.get("target")
            if relationship.get("source") == node.get("id")
            else relationship.get("source")
        )
        if not isinstance(other_id, str):
            continue
        other = nodes_by_id.get(other_id)
        if other is None:
            continue
        facts.append(
            f"Relationship: {_display_name(node)} "
            f"-[{relationship.get('type', 'RELATED_TO')}]-> "
            f"{_display_name(other)} ({other.get('type', 'Entity')})."
        )
    return "\n".join(facts)


def _source_file_for_node(
    node_id: str,
    nodes_by_id: dict[str, dict[str, Any]],
    adjacency: dict[str, list[dict[str, Any]]],
) -> str | None:
    frontier = {node_id}
    visited = {node_id}
    for _ in range(2):
        next_frontier: set[str] = set()
        for current_id in frontier:
            for relationship in adjacency.get(current_id, []):
                other_id = (
                    relationship.get("target")
                    if relationship.get("source") == current_id
                    else relationship.get("source")
                )
                if (
                    not isinstance(other_id, str)
                    or other_id in visited
                    or other_id not in nodes_by_id
                ):
                    continue
                visited.add(other_id)
                other = nodes_by_id[other_id]
                properties = other.get("properties") or {}
                source_file = properties.get("file") or properties.get("source_file")
                if source_file:
                    return str(source_file)
                next_frontier.add(other_id)
        frontier = next_frontier
    return None


def retrieve_graph(
    query: str,
    vector_results: list[dict[str, Any]] | None = None,
    graph_dir: Path = GRAPH_DIR,
    top_k: int = 5,
) -> dict[str, Any]:
    """Find graph entities from query terms and vector metadata, then expand neighbors."""
    query = str(query or "").strip()
    if not query:
        return {"nodes": [], "relationships": [], "evidence": [], "node_count": 0}

    graph = load_graph(graph_dir)
    nodes_by_id = graph["nodes"]
    query_terms = _tokens(query)
    if not query_terms:
        return {"nodes": [], "relationships": [], "evidence": [], "node_count": 0}
    query_identifiers = {
        token.casefold()
        for token in _TOKEN_RE.findall(query)
        if "_" in token
        or re.search(r"[A-Za-z]\d", token)
        or (len(token) > 2 and token.isupper())
    }

    anchor_terms: set[str] = set()
    anchor_names: set[str] = set()
    source_files: set[str] = set()
    for result in vector_results or []:
        for field in ("program_name", "pou_name", "document_title"):
            value = str(result.get(field) or "").strip().casefold()
            if value and value not in GENERIC_ANCHORS:
                anchor_names.add(value)
                anchor_terms.update(_tokens(value))
        if result.get("source_file"):
            source_files.add(str(result["source_file"]).casefold())
    query_terms.update(anchor_terms)

    frequencies = graph["frequencies"]
    postings = graph["postings"]
    common_term_limit = max(128, graph["node_count"] // 20)
    exact_identifier_terms = {
        term
        for term in query_identifiers.intersection(postings)
        if frequencies[term] <= common_term_limit
    }
    if exact_identifier_terms:
        candidate_terms = exact_identifier_terms
    else:
        candidate_terms = {
            term for term in query_terms
            if frequencies[term] <= common_term_limit
        }
        if not candidate_terms:
            candidate_terms = set(sorted(
                (term for term in query_terms if frequencies[term]),
                key=lambda term: (frequencies[term], term),
            )[:3])

    candidate_scores: dict[str, float] = defaultdict(float)
    for term in candidate_terms:
        weight = 1.0 / (1.0 + frequencies[term].bit_length())
        for node_id in postings.get(term, ()):
            candidate_scores[node_id] += weight

    node_scores: list[tuple[float, str]] = []
    for node_id, score in candidate_scores.items():
        properties = nodes_by_id[node_id].get("properties") or {}
        name = str(
            properties.get("name")
            or properties.get("instance")
            or properties.get("target")
            or ""
        ).casefold()
        if name in query_identifiers:
            score += 6.0
        if name in anchor_names:
            score += 4.0
        name_terms = _tokens(name)
        if name_terms.intersection(query_terms):
            score += 3.0
        category = str(properties.get("category") or "").casefold()
        if category == "sensor" and {"sensor", "transmitter", "instrument"}.intersection(query_terms):
            score += 5.0
        source_file = str(properties.get("file") or properties.get("source_file") or "").casefold()
        if source_file and source_file in source_files:
            score += 2.0
        node_scores.append((score, node_id))

    node_scores.sort(key=lambda item: (-item[0], item[1]))
    seeds = node_scores[: min(MAX_SEEDS, max(1, int(top_k) * 2))]
    selected_scores = {node_id: score for score, node_id in seeds}
    selected_relationships: dict[str, dict[str, Any]] = {}

    for _, node_id in seeds:
        for relationship in graph["adjacency"].get(node_id, []):
            relationship_id = relationship.get("id")
            if relationship_id:
                selected_relationships[relationship_id] = relationship
            other_id = (
                relationship.get("target")
                if relationship.get("source") == node_id
                else relationship.get("source")
            )
            if other_id in nodes_by_id and other_id not in selected_scores:
                selected_scores[other_id] = 0.0

    sorted_nodes = sorted(
        selected_scores,
        key=lambda node_id: (-selected_scores[node_id], node_id),
    )[:MAX_NODES]
    included_ids = set(sorted_nodes)
    selected_edges = [
        relationship
        for relationship in selected_relationships.values()
        if relationship.get("source") in included_ids
        and relationship.get("target") in included_ids
    ][:MAX_RELATIONSHIPS]

    # Keep graph context useful for answer generation by attaching only the
    # selected node's incident edges, not its full high-degree neighborhood.
    evidence = []
    for node_id in sorted_nodes[: max(1, int(top_k))]:
        node = nodes_by_id[node_id]
        incident = [
            relationship
            for relationship in selected_edges
            if node_id in (relationship.get("source"), relationship.get("target"))
        ]
        properties = node.get("properties") or {}
        source_file = (
            properties.get("file")
            or properties.get("source_file")
            or _source_file_for_node(
                node_id, nodes_by_id, graph["adjacency"]
            )
        )
        evidence.append(
            {
                "chunk_id": f"kg:{node_id}",
                "source_type": "knowledge_graph",
                "source_file": source_file,
                "document_title": f"PLC knowledge graph: {_display_name(node)}",
                "content": _evidence_content(node, incident, nodes_by_id),
                "entity_id": node_id,
                "entity_type": node.get("type"),
                "entity": node,
                "score": selected_scores[node_id],
                "relationships": incident,
            }
        )

    return {
        "nodes": [nodes_by_id[node_id] for node_id in sorted_nodes],
        "relationships": selected_edges,
        "evidence": evidence,
        "node_count": len(nodes_by_id),
    }
