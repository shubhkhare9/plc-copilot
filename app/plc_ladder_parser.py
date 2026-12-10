"""Validated Ladder/PLCopen extraction built on the existing PLC Parser V2 core."""
from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

try:
    import plc_parser_core as parser
except ModuleNotFoundError:
    from app import plc_parser_core as parser

SUPPORTED_EXTENSIONS = {".xml", ".ld"}


def parse_ladder(source: str, source_file: str = "ladder.xml") -> dict[str, Any]:
    """Parse supported PLCopen XML or GEB ladder/FBD exports deterministically."""
    source = parser.strip_fences(source).strip()
    suffix = Path(source_file or "ladder.xml").suffix.casefold()
    if suffix not in SUPPORTED_EXTENSIONS:
        return {
            "format": "unsupported",
            "language": "unknown",
            "status": "failed",
            "errors": [{"code": "unsupported_format", "message": f"Unsupported Ladder file extension '{suffix or '(none)'}'. Use PLCopen XML or GEB XML."}],
            "rungs": [],
            "variables": [],
            "relationships": [],
            "export": {},
        }
    if suffix == ".ld":
        return {
            "format": "unsupported",
            "language": "LD",
            "status": "failed",
            "errors": [{"code": "unsupported_format", "message": "Plain .ld text is not a validated Ladder import format in this project."}],
            "rungs": [],
            "variables": [],
            "relationships": [],
            "export": {},
        }
    if not source.startswith("<"):
        return {
            "format": "unsupported",
            "language": "unknown",
            "status": "failed",
            "errors": [{"code": "unsupported_format", "message": "The Ladder/XML input is not valid XML."}],
            "rungs": [],
            "variables": [],
            "relationships": [],
            "export": {},
        }

    try:
        if "graphmodel" in source[:5000].casefold() or "<gnodes" in source[:5000].casefold():
            unit = parser.parse_geb(source)
            format_name = "geb_graphical"
        elif "plcopen.org" in source[:5000].casefold() or re.search(r"<pou\b", source[:5000], re.I):
            unit = parser.parse_plcopen(source)
            format_name = "plcopen_xml"
        else:
            return {
                "format": "unsupported",
                "language": "unknown",
                "status": "failed",
                "errors": [{"code": "unsupported_format", "message": "XML is not a recognized PLCopen or GEB Ladder export."}],
                "rungs": [],
                "variables": [],
                "relationships": [],
                "export": {},
            }
    except Exception as exc:
        return {
            "format": "unsupported",
            "language": "unknown",
            "status": "failed",
            "errors": [{"code": "invalid_xml", "message": f"Ladder XML could not be parsed: {exc}"}],
            "rungs": [],
            "variables": [],
            "relationships": [],
            "export": {},
        }

    rungs: list[dict[str, Any]] = []
    variables: list[dict[str, Any]] = []
    relationships: list[dict[str, Any]] = []
    pous = unit.get("pous") or []

    for pou_index, pou in enumerate(pous):
        pou_name = pou.get("name") or f"Ladder_{pou_index + 1}"
        graph = pou.get("graph") or {}
        language = graph.get("language") or pou.get("body_language") or "LD"
        nodes = graph.get("nodes") or []
        edges = graph.get("edges") or []
        node_by_id = {node.get("id"): node for node in nodes}

        for variable in pou.get("variables") or []:
            item = dict(variable)
            item.setdefault("source_file", source_file)
            item.setdefault("parent_program", pou_name)
            variables.append(item)

        equations = graph.get("equations") or []
        for rung_number, equation in enumerate(equations, 1):
            target = equation.get("target")
            expression = equation.get("expression")
            rungs.append({
                "rung_number": rung_number,
                "program": pou_name,
                "kind": equation.get("kind") or "assign",
                "output": target,
                "expression": expression,
                "source_file": source_file,
                "source_location": f"rung {rung_number}",
            })

        for edge in edges:
            source_node = node_by_id.get(edge.get("from")) or {}
            target_node = node_by_id.get(edge.get("to")) or {}
            relationships.append({
                "type": "CONNECTS_TO" if target_node.get("kind") == "coil" else "FEEDS",
                "source": source_node.get("name") or source_node.get("type_name") or str(source_node.get("id")),
                "target": target_node.get("name") or target_node.get("type_name") or str(target_node.get("id")),
                "source_kind": source_node.get("kind"),
                "target_kind": target_node.get("kind"),
                "source_port": edge.get("from_port"),
                "target_port": edge.get("to_port"),
                "source_file": source_file,
            })

        for node in nodes:
            kind = node.get("kind")
            if kind not in {"contact", "coil", "block", "variable_in", "variable_out"}:
                continue
            item_type = "function_block" if kind == "block" else ("coil" if kind in {"coil", "variable_out"} else ("contact" if kind == "contact" else "variable"))
            item = {
                "element_id": f"ladder:{hashlib.sha1((source_file + str(pou_name) + str(node.get('id'))).encode()).hexdigest()[:12]}",
                "element_type": item_type,
                "name": node.get("name") or node.get("instance") or node.get("type_name"),
                "kind": kind,
                "modifier": node.get("modifier"),
                "negated": bool(node.get("negated")),
                "parent_program": pou_name,
                "source_file": source_file,
                "source_location": f"node {node.get('id')}",
            }
            relationships.append({"type": "REFERENCE", "source": pou_name, "target": item["name"], "source_file": source_file})

    parsed_record = {
        "record_id": hashlib.sha256(source.encode("utf-")).hexdigest()[:16],
        "source_file": source_file,
        "format": format_name,
        "language": (pous[0].get("graph") or {}).get("language") if pous else "LD",
        "status": parser.split_status(unit.get("errors", []), bool(pous)),
        "errors": unit.get("errors", []),
        "warnings": unit.get("warnings", []),
        "programs": [{"name": pou.get("name"), "kind": pou.get("kind"), "body_language": pou.get("body_language"), "variables": pou.get("variables", [])} for pou in pous],
        "rungs": rungs,
        "variables": variables,
        "relationships": relationships,
        "graph": {"nodes": (pous[0].get("graph") or {}).get("nodes", []) if pous else [], "edges": (pous[0].get("graph") or {}).get("edges", []) if pous else [], "equations": (pous[0].get("graph") or {}).get("equations", []) if pous else []},
        "unit": unit,
    }
    parsed_record["export"] = {
        "record_id": parsed_record["record_id"],
        "source_file": source_file,
        "format": format_name,
        "language": parsed_record["language"],
        "status": parsed_record["status"],
        "errors": parsed_record["errors"],
        "warnings": parsed_record["warnings"],
        "programs": parsed_record["programs"],
        "rungs": rungs,
        "variables": variables,
        "relationships": relationships,
        "graph": parsed_record["graph"],
    }
    return parsed_record
