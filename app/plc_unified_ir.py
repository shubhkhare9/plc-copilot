"""Unified PLC Intermediate Representation for Structured Text and Ladder Logic."""
from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any, Iterable

try:
    import plc_parser_core as parser
except ModuleNotFoundError:
    from app import plc_parser_core as parser

SCHEMA_VERSION = "plc-unified-ir/1.0"


def _stable_id(*parts: object) -> str:
    text = "|".join(str(part) for part in parts)
    return "ir:" + hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


def _variables_from_unit(unit: dict[str, Any], source_file: str) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for sec in unit.get("global_variables") or []:
        for var in sec.get("variables") or []:
            name = var.get("name")
            if name:
                items.append({"element_id": _stable_id(source_file, "variable", name), "element_type": "Variable", "name": name, "original_name": name, "data_type": var.get("type", ""), "source_language": "ST", "source_file": source_file, "source_location": f"line {var.get('line')}" if var.get("line") else None, "parent_program": None, "section": sec.get("kind")})
    for pou in unit.get("pous") or []:
        for var in pou.get("variables") or []:
            name = var.get("name")
            if name:
                items.append({"element_id": _stable_id(source_file, pou.get("name"), "variable", name), "element_type": "Variable", "name": name, "original_name": name, "data_type": var.get("type", ""), "source_language": "ST", "source_file": source_file, "source_location": f"line {var.get('line')}" if var.get("line") else None, "parent_program": pou.get("name"), "section": var.get("section")})
    return items


def _iter_assignments(node: Any) -> Iterable[dict[str, Any]]:
    if isinstance(node, dict):
        if node.get("type") == "Assign":
            yield node
        for value in node.values():
            yield from _iter_assignments(value)
    elif isinstance(node, list):
        for value in node:
            yield from _iter_assignments(value)


def build_st_ir(unit: dict[str, Any], source_file: str = "source.st") -> dict[str, Any]:
    elements: list[dict[str, Any]] = []
    relationships: list[dict[str, Any]] = []
    variables = _variables_from_unit(unit, source_file)
    elements.extend(variables)

    for pou in unit.get("pous") or []:
        program_name = pou.get("name") or "UnnamedProgram"
        program_id = _stable_id(source_file, "program", program_name)
        elements.append({"element_id": program_id, "element_type": "Program", "name": program_name, "original_name": program_name, "source_language": "ST", "source_file": source_file, "source_location": f"lines {pou.get('lines', {}).get('start')}-{pou.get('lines', {}).get('end')}" if pou.get("lines") else None, "parent_program": program_name, "kind": pou.get("kind")})

        ast = pou.get("ast") or pou.get("body")
        if ast:
            for assignment in _iter_assignments(ast):
                target_node = assignment.get("target")
                target = target_node.get("name") if isinstance(target_node, dict) and target_node.get("type") == "Var" else str(target_node or "")
                expr = assignment.get("expr") or assignment.get("value")
                line = assignment.get("line")
                element_id = _stable_id(source_file, program_name, "assignment", target, line)
                elements.append({"element_id": element_id, "element_type": "Assignment", "name": str(target or "assignment"), "original_name": str(target or "assignment"), "source_language": "ST", "source_file": source_file, "source_location": f"line {line}" if line else None, "parent_program": program_name, "target": target, "expression": parser.unparse_expr(expr) if expr else None, "logical_operator": "AND" if expr and "AND" in parser.unparse_expr(expr).upper() else ("OR" if expr and "OR" in parser.unparse_expr(expr).upper() else None)})
                if target:
                    target_id = _stable_id(source_file, program_name, "variable", target)
                    relationships.append({"relationship_id": _stable_id(element_id, "writes", target), "type": "WRITES", "source": element_id, "target": target_id, "source_file": source_file, "source_location": f"line {line}" if line else None})
                if expr:
                    expr_text = parser.unparse_expr(expr)
                    reads = assignment.get("reads") or re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", expr_text)
                    reads = [read for read in reads if read.upper() not in {"AND", "OR", "NOT", "TRUE", "FALSE", "XOR"}]
                else:
                    reads = assignment.get("reads") or []
                for read in reads:
                    read_id = _stable_id(source_file, program_name, "variable", read)
                    relationships.append({"relationship_id": _stable_id(element_id, "reads", read), "type": "READS", "source": element_id, "target": read_id, "source_file": source_file, "source_location": f"line {line}" if line else None})

        for call in pou.get("calls") or []:
            name = call.get("name") or call.get("type") or "FunctionBlock"
            call_id = _stable_id(source_file, program_name, "call", name)
            elements.append({"element_id": call_id, "element_type": "FunctionBlock" if call.get("kind") == "function_block" else "FunctionCall", "name": name, "original_name": name, "source_language": "ST", "source_file": source_file, "source_location": None, "parent_program": program_name, "call_kind": call.get("kind")})
            relationships.append({"relationship_id": _stable_id(program_id, "calls", call_id), "type": "CALLS", "source": program_id, "target": call_id, "source_file": source_file})

    return {"schema_version": SCHEMA_VERSION, "source_language": "ST", "source_file": source_file, "elements": elements, "relationships": relationships, "errors": unit.get("errors", []), "warnings": unit.get("warnings", [])}


def build_ladder_ir(ladder_result: dict[str, Any]) -> dict[str, Any]:
    elements: list[dict[str, Any]] = []
    relationships: list[dict[str, Any]] = []
    source_file = ladder_result.get("source_file") or "ladder.xml"

    for var in ladder_result.get("variables") or []:
        name = var.get("name")
        if name:
            elements.append({"element_id": _stable_id(source_file, "ladder", "variable", name), "element_type": "Variable", "name": name, "original_name": name, "data_type": var.get("type", ""), "source_language": "Ladder", "source_file": source_file, "source_location": None, "parent_program": var.get("parent_program")})

    for program in ladder_result.get("programs") or []:
        name = program.get("name") or "UnnamedProgram"
        program_id = _stable_id(source_file, "ladder", "program", name)
        elements.append({"element_id": program_id, "element_type": "Program", "name": name, "original_name": name, "source_language": "Ladder", "source_file": source_file, "source_location": None, "parent_program": name})

    for rung in ladder_result.get("rungs") or []:
        rung_id = _stable_id(source_file, "rung", rung.get("rung_number"))
        elements.append({"element_id": rung_id, "element_type": "Rung", "name": f"Rung {rung.get('rung_number')}", "original_name": f"Rung {rung.get('rung_number')}", "source_language": "Ladder", "source_file": source_file, "source_location": rung.get("source_location"), "parent_program": rung.get("program"), "expression": rung.get("expression"), "target": rung.get("output")})
        if rung.get("output"):
            output_id = _stable_id(source_file, "ladder", "variable", rung.get("output"))
            relationships.append({"relationship_id": _stable_id(rung_id, "writes", rung.get("output")), "type": "WRITES", "source": rung_id, "target": output_id, "source_file": source_file, "source_location": rung.get("source_location")})
        for term in re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", rung.get("expression") or ""):
            if term.upper() in {"AND", "OR", "NOT", "TRUE", "FALSE"}:
                continue
            term_id = _stable_id(source_file, "ladder", "variable", term)
            relationships.append({"relationship_id": _stable_id(rung_id, "reads", term), "type": "READS", "source": rung_id, "target": term_id, "source_file": source_file, "source_location": rung.get("source_location")})

    for graph_edge in ladder_result.get("graph", {}).get("edges") or []:
        source = graph_edge.get("from")
        target = graph_edge.get("to")
        relationships.append({"relationship_id": _stable_id("ladder-edge", source, target), "type": "CONNECTED_TO", "source": _stable_id(source_file, "ladder-node", source), "target": _stable_id(source_file, "ladder-node", target), "source_file": source_file})

    return {"schema_version": SCHEMA_VERSION, "source_language": "Ladder", "source_file": source_file, "elements": elements, "relationships": relationships, "errors": ladder_result.get("errors", []), "warnings": ladder_result.get("warnings", [])}


def validate_ir(ir: dict[str, Any]) -> dict[str, Any]:
    elements = ir.get("elements") or []
    relationships = ir.get("relationships") or []
    ids = [element.get("element_id") for element in elements]
    counts: dict[str, int] = {}
    errors: list[dict[str, Any]] = []

    for element_id in ids:
        counts[element_id] = counts.get(element_id, 0) + 1
    for element_id, count in counts.items():
        if count > 1:
            errors.append({"code": "duplicate_identifier", "message": f"Duplicate IR identifier: {element_id}"})

    valid_ids = set(ids)
    for relationship in relationships:
        if relationship.get("source") not in valid_ids:
            errors.append({"code": "invalid_relationship_source", "message": f"Relationship source does not exist: {relationship.get('source')}"})
        if relationship.get("target") not in valid_ids:
            if relationship.get("type") not in {"READS", "WRITES"}:
                errors.append({"code": "invalid_relationship_target", "message": f"Relationship target does not exist: {relationship.get('target')}"})

    for element in elements:
        if not element.get("source_file"):
            errors.append({"code": "missing_source_reference", "message": f"IR element is missing source_file: {element.get('element_id')}"})
    if ir.get("source_language") not in {"ST", "Ladder"}:
        errors.append({"code": "unsupported_source_language", "message": "IR source_language must be ST or Ladder."})

    return {"valid": not errors, "errors": errors, "element_count": len(elements), "relationship_count": len(relationships)}
