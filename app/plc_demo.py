#!/usr/bin/env python3
"""Local web demo backed by the PLC Parser V2 core and project corpus."""
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse
import json
import os
import re
import hashlib
from urllib.parse import quote

import plc_parser_core as parser

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent
DATA_DIR = ROOT / "plc_ingestion" / "parsed_v2"
PARSED_DATA = DATA_DIR / "plc_parsed_v2.jsonl"
SAMPLE_FILE = ROOT / "examples" / "Motor_Control.st"
DEMO_DIR = DATA_DIR / "demo"
DEMO_PARSED_FILE = DEMO_DIR / "Motor_Control.parsed.json"
DEMO_KNOWLEDGE_FILE = DEMO_DIR / "Motor_Control.knowledge_model.json"


@lru_cache(maxsize=1)
def corpus():
    with PARSED_DATA.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


@lru_cache(maxsize=1)
def project_context():
    def read_json(name):
        path = DATA_DIR / name
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    return {"parse": read_json("parse_summary.json"), "graph": read_json("plc_entity_relationship_summary.json")}


def artifact_paths(source_file):
    stem = Path(Path(source_file or "Motor_Control.st").name).stem or "plc_input"
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", stem):
        stem = hashlib.sha256(stem.encode("utf-8")).hexdigest()[:12]
    return DEMO_DIR / f"{stem}.parsed.json", DEMO_DIR / f"{stem}.knowledge_model.json"


def all_pous(record):
    return record.get("pous") or []


def related_examples(pous):
    """Find corpus programs sharing parser-detected calls or PLC patterns."""
    calls = {c.get("name", "").casefold() for p in pous for c in p.get("calls", []) if c.get("name")}
    flags = {name for p in pous for name in (p.get("patterns") or {})
             if name != "flags" and (p.get("patterns") or {}).get(name)}
    control = {k for p in pous for k, v in (p.get("control_flow") or {}).items() if v}
    ranked = []
    for record in corpus():
        if record.get("status") not in ("ok", "partial") or record.get("format") not in ("st_program", "st_declarations", "st_fragment"):
            continue
        score = 0
        for p in all_pous(record):
            other_calls = {c.get("name", "").casefold() for c in p.get("calls", []) if c.get("name")}
            other_flags = {name for name, value in (p.get("patterns") or {}).items() if name != "flags" and value}
            other_control = {k for k, v in (p.get("control_flow") or {}).items() if v}
            score = max(score, len(calls & other_calls) * 3 + len(flags & other_flags) * 2 + len(control & other_control))
        if score:
            ranked.append((score, record))
    ranked.sort(key=lambda item: (-item[0], (item[1].get("origin") or {}).get("file") or ""))
    return [{"file": (r.get("origin") or {}).get("file"), "source": r.get("source"),
             "format": r.get("format"), "summary": r.get("summary") or {},
             "pous": [p.get("name") for p in all_pous(r)[:3]]}
            for _, r in ranked[:3]]


def flatten_vars(pou):
    result = []
    seen = set()
    for var in pou.get("variables", []) or []:
        name = var.get("name")
        if name and name.casefold() not in seen:
            result.append(var)
            seen.add(name.casefold())
    return result


def ast_refs(node):
    return {n.get("name") for n in parser.iter_nodes(node) if n.get("type") == "Var" and n.get("name")}


def ast_assignments(node):
    return [n for n in parser.iter_nodes(node) if n.get("type") == "Assign"]


def graph_for_record(record):
    """Build a graph-ready PLC Knowledge Model from the V2 parser record."""
    entities, relationships = [], []
    entity_ids, pou_ids = {}, {}

    def entity(key, entity_type, **properties):
        if key not in entity_ids:
            entity_ids[key] = "plc:" + "/".join(quote(str(part), safe="-_.~") for part in key)
            entities.append({"id": entity_ids[key], "type": entity_type, "properties": properties})
        return entity_ids[key]

    def relation(relation_type, source_key, target_key, **properties):
        if source_key in entity_ids and target_key in entity_ids:
            relationships.append({"id": f"plc:demo-rel/{len(relationships)}", "type": relation_type,
                                  "source": entity_ids[source_key], "target": entity_ids[target_key],
                                  "properties": properties})

    record_key = record.get("record_id") or "Motor_Control"
    root_key = (record_key, "record")
    entity(root_key, "PLCRecord", record_id=record.get("record_id"), source=record.get("source"),
           file=(record.get("origin") or {}).get("file"), language=record.get("language"), status=record.get("status"))
    type_keys = {}
    for i, item in enumerate(record.get("types") or []):
        key = (record_key, "type", i, str(item.get("name", "")).casefold())
        type_keys[str(item.get("name", "")).casefold()] = key
        entity(key, "DataType", **item)
        relation("DECLARES_TYPE", root_key, key)

    for i, pou in enumerate(record.get("pous") or []):
        name = str(pou.get("name") or f"POU_{i + 1}")
        key = (record_key, "pou", i, name.casefold())
        pou_ids[name.casefold()] = key
        entity(key, "POU", name=name, kind=pou.get("kind"), signature=pou.get("signature"),
               return_type=pou.get("return_type"), lines=pou.get("lines"))
        relation("HAS_POU", root_key, key)

    for i, pou in enumerate(record.get("pous") or []):
        name = str(pou.get("name") or f"POU_{i + 1}")
        pou_key = pou_ids[name.casefold()]
        var_keys = {}
        vars_by_name = {str(v.get("name", "")).casefold(): v for v in pou.get("variables") or []}
        for var_name, var in vars_by_name.items():
            vkey = (record_key, "pou", i, "variable", var_name)
            var_keys[var_name] = vkey
            entity(vkey, "Variable", name=var.get("name"), data_type=var.get("type"),
                   type_class=var.get("type_class"), section=var.get("section"),
                   initial=var.get("initial"), address=var.get("address"), declared=True)
            relation("HAS_VARIABLE", pou_key, vkey)
            type_key = type_keys.get(str(var.get("type", "")).casefold())
            if type_key:
                relation("VARIABLE_TYPE", vkey, type_key)
        flow = pou.get("data_flow") or {}
        for relation_type, field in (("READS", "reads"), ("WRITES", "writes")):
            for var_name in flow.get(field) or []:
                k = str(var_name).casefold()
                if k not in var_keys:
                    vkey = (record_key, "pou", i, "variable", k)
                    var_keys[k] = vkey
                    entity(vkey, "Variable", name=str(var_name), declared=False)
                    relation("HAS_VARIABLE", pou_key, vkey)
                relation(relation_type, pou_key, var_keys[k])

        body = pou.get("body") or []
        fb_ast_calls = {str(n.get("name") or "").casefold(): n
                        for n in parser.iter_nodes(body) if n.get("type") == "Call"}
        function_block_invocation_keys = {}
        for call in pou.get("calls") or []:
            call_name = str(call.get("name") or "unknown")
            target_key = pou_ids.get(call_name.casefold())
            if target_key is None:
                target_key = (record_key, "call", call_name.casefold())
                fb_declared = call.get("kind") == "fb_instance"
                ast_call = fb_ast_calls.get(call_name.casefold()) or {}
                args = ast_call.get("args") or []
                entity(target_key, "FunctionBlockInvocation" if fb_declared else "CallTarget",
                       name=call_name, instance=call_name if fb_declared else None,
                       function_block_type=call.get("type") if fb_declared else None,
                       arguments=[{"name": a.get("name"), "operator": a.get("op"),
                                   "value": parser.unparse_expr(a.get("value") or {})} for a in args] if fb_declared else None,
                       kind=call.get("kind"),
                       resolved=call.get("resolved") if call.get("resolved") is not None else fb_declared,
                       resolved_in=call.get("resolved_in") or ("POU variable declaration" if fb_declared else None))
                if fb_declared:
                    function_block_invocation_keys[call_name.casefold()] = target_key
                    instance_key = var_keys.get(call_name.casefold())
                    if instance_key:
                        relation("INVOCATION_INSTANCE", target_key, instance_key)
            relation("INVOKES_FUNCTION_BLOCK" if call.get("kind") == "fb_instance" else "CALLS",
                     pou_key, target_key, kind=call.get("kind"), count=call.get("count"))

        condition_index = 0
        assignment_index = 0

        def add_assignment(assignment, branch="SEQUENTIAL", condition_key=None,
                          branch_condition=None, branch_path=None):
            nonlocal assignment_index
            target = assignment.get("target") or {}
            value = assignment.get("value") or {}
            target_text = parser.unparse_expr(target)
            value_text = parser.unparse_expr(value)
            operator = assignment.get("op") or ":="
            assignment_key = (record_key, "pou", i, "assignment", assignment_index)
            assignment_index += 1
            entity(assignment_key, "Assignment", target=target_text, operator=operator,
                   value=value_text, branch=branch, branch_condition=branch_condition,
                   branch_path=branch_path, line=assignment.get("line"))
            relation("HAS_ASSIGNMENT", pou_key, assignment_key)
            if target.get("type") == "Var":
                variable_name = target.get("name", "")
                variable_key = var_keys.get(variable_name.casefold())
                if variable_key is None:
                    variable_key = (record_key, "pou", i, "variable", variable_name.casefold())
                    var_keys[variable_name.casefold()] = variable_key
                    entity(variable_key, "Variable", name=variable_name, declared=False)
                    relation("HAS_VARIABLE", pou_key, variable_key)
                relation("ASSIGNMENT_TARGET", assignment_key, variable_key)
            if condition_key:
                relation("CONTROLLED_BY", assignment_key, condition_key, branch=branch,
                         condition=branch_condition, path=branch_path)

        def add_condition(condition, label, expression_override=None):
            nonlocal condition_index
            condition_text = expression_override if expression_override is not None else (parser.unparse_expr(condition) if isinstance(condition, dict) else "")
            ckey = (record_key, "pou", i, "condition", condition_index)
            condition_index += 1
            entity(ckey, "LogicCondition", expression=condition_text, label=label)
            relation("HAS_CONDITION", pou_key, ckey)
            for ref in ast_refs(condition):
                if ref is None:
                    continue
                k = ref.casefold()
                if k not in var_keys:
                    var_keys[k] = (record_key, "pou", i, "variable", k)
                    entity(var_keys[k], "Variable", name=ref, declared=False)
                    relation("HAS_VARIABLE", pou_key, var_keys[k])
                relation("USES_IN_CONDITION", ckey, var_keys[k])
            return ckey, condition_text

        def walk_statements(statements, branch="SEQUENTIAL", parent_condition=None,
                            branch_condition=None, branch_path=None, previous_conditions=None):
            nonlocal condition_index
            for statement in statements or []:
                if statement.get("type") == "If":
                    condition = statement.get("cond")
                    ckey, condition_text = add_condition(condition, "IF")
                    prefix = [branch_path] if branch_path and branch_path != "unconditional" else []
                    then_path = " AND ".join([*prefix, condition_text])
                    walk_statements(statement.get("then") or [], "THEN", ckey,
                                    condition_text, then_path, then_path)
                    seen = [condition_text]
                    for elsif_index, elsif in enumerate(statement.get("elsif") or [], 1):
                        elsif_key, elsif_text = add_condition(elsif.get("cond"), f"ELSIF {elsif_index}")
                        path = " AND ".join([*prefix, *(f"NOT ({prior})" for prior in seen), elsif_text])
                        label = f"ELSIF {elsif_index}: {elsif_text}"
                        walk_statements(elsif.get("body") or [], label, elsif_key,
                                        elsif_text, path, list(seen))
                        seen.append(elsif_text)
                    if statement.get("else") is not None:
                        path = " AND ".join([*prefix, *(f"NOT ({prior})" for prior in seen)]) or "ELSE"
                        else_key, else_text = add_condition(None, "ELSE", path)
                        walk_statements(statement.get("else") or [], "ELSE", else_key,
                                        path, path, list(seen))
                elif statement.get("type") == "Assign":
                    add_assignment(statement, branch, parent_condition, branch_condition, branch_path)
                else:
                    # Preserve assignments nested inside constructs the walk does not model yet.
                    children = []
                    for key, value in statement.items():
                        if key in ("target", "value", "cond"):
                            continue
                        if isinstance(value, list):
                            children.extend(item for item in value if isinstance(item, dict))
                        elif isinstance(value, dict):
                            children.append(value)
                    walk_statements(children, branch, parent_condition, branch_condition,
                                    branch_path, previous_conditions)

        walk_statements(body)

        graph = pou.get("graph") or {}
        ladder_nodes = graph.get("nodes") or []
        ladder_keys = {}
        for ladder_node in ladder_nodes:
            node_key = (record_key, "pou", i, "ladder_node", ladder_node.get("id"))
            ladder_keys[ladder_node.get("id")] = node_key
            entity(node_key, "LadderElement", name=ladder_node.get("name"), kind=ladder_node.get("kind"),
                   type_name=ladder_node.get("type_name"), modifier=ladder_node.get("modifier"),
                   negated=ladder_node.get("negated"), comment=ladder_node.get("comment"))
            relation("HAS_LADDER_ELEMENT", pou_key, node_key)
        for edge in graph.get("edges") or []:
            source_key, target_key = ladder_keys.get(edge.get("from")), ladder_keys.get(edge.get("to"))
            if source_key and target_key:
                relation("WIRED_TO", source_key, target_key, from_port=edge.get("from_port"),
                         to_port=edge.get("to_port"), to_index=edge.get("to_index"))
        for equation_index, equation in enumerate(graph.get("equations") or []):
            equation_key = (record_key, "pou", i, "equation", equation_index)
            entity(equation_key, "LogicEquation", target=equation.get("target"),
                   expression=equation.get("expression"), kind=equation.get("kind"), feedback=equation.get("feedback", False))
            relation("HAS_EQUATION", pou_key, equation_key)
            target_key = var_keys.get(str(equation.get("target") or "").casefold())
            if target_key:
                relation("EQUATION_WRITES", equation_key, target_key)

        patterns = pou.get("patterns") or {}
        for timer in patterns.get("timers", []) or []:
            tname = str(timer.get("instance") or "timer")
            tkey = var_keys.get(tname.casefold())
            invocation_key = (record_key, "pou", i, "timer_invocation", tname.casefold())
            entity(invocation_key, "TimerInvocation", instance=tname, type=timer.get("type"),
                   input=timer.get("input"), preset=timer.get("preset"), invocations=timer.get("invocations"))
            relation("INVOKES_TIMER", pou_key, invocation_key)
            fb_invocation_key = function_block_invocation_keys.get(tname.casefold())
            if fb_invocation_key:
                relation("REPRESENTS_INVOCATION", invocation_key, fb_invocation_key)
            if tkey:
                relation("TIMER_INSTANCE", invocation_key, tkey)
            for property_name, rel_type in (("input", "TIMER_INPUT"), ("preset", "TIMER_PRESET")):
                value = timer.get(property_name)
                if not value:
                    continue
                vkey = (record_key, "pou", i, "variable", str(value).casefold())
                if vkey not in entity_ids:
                    entity(vkey, "TimerValue" if property_name == "preset" else "Variable", name=str(value), declared=False)
                relation(rel_type, invocation_key, vkey)

        for assignment in ast_assignments(body):
            target = assignment.get("target") or {}
            value = assignment.get("value") or {}
            if target.get("type") != "Var" or value.get("type") != "Field":
                continue
            field_text = parser.unparse_expr(value)
            fkey = (record_key, "pou", i, "field", field_text.casefold())
            entity(fkey, "FunctionBlockOutput", expression=field_text)
            base = value.get("base") or {}
            base_name = base.get("name") if base.get("type") == "Var" else None
            bkey = var_keys.get((base_name or "").casefold())
            if bkey:
                relation("FIELD_OF", fkey, bkey, field=value.get("field"))
            target_key = var_keys.get(target.get("name", "").casefold())
            if target_key:
                relation("ASSIGNED_FROM", target_key, fkey)

    return {"entities": entities, "relationships": relationships,
            "summary": {"entities": len(entities), "relationships": len(relationships)}}


def render_explanation(unit, is_fragment=False):
    pous = unit.get("pous") or []
    entities, relations = [], []
    declared = {}
    call_names, fb_invocation_names, used_conditions = set(), set(), []
    record_name = "Entered PLC code"
    record_id = "demo:record"
    entities.append({"entity": record_name, "type": "PLCRecord"})

    for index, pou in enumerate(pous):
        pou_name = pou.get("name") or f"POU_{index + 1}"
        pou_id = f"demo:pou:{index}"
        entities.append({"entity": pou_name, "type": pou.get("kind") or "POU"})
        relations.append(f"{record_name} contains {pou_name}.")
        writes = set((pou.get("data_flow") or {}).get("writes", []))
        reads = set((pou.get("data_flow") or {}).get("reads", []))
        variables = flatten_vars(pou)
        declared_names = set()
        for var in variables:
            name = var.get("name")
            if not name:
                continue
            key = name.casefold()
            declared_names.add(key)
            section = (var.get("section") or "").upper()
            role = {"VAR": "Internal variable", "VAR_GLOBAL": "Global variable",
                    "VAR_INPUT": "Input/tag", "VAR_OUTPUT": "Output/tag", "VAR_IN_OUT": "Input/output tag",
                    "INFERRED_READ": "Input/tag (inferred from read)",
                    "INFERRED_WRITE": "Output/tag (inferred from assignment)",
                    "INFERRED_READ_WRITE": "Read/write tag (inferred)"}.get(section, "Variable")
            if var.get("type_class") == "standard_fb":
                role += " (function-block instance)"
            entities.append({"entity": name, "type": role, "data_type": var.get("type"), "declared": True})
            declared[key] = role
        for name in sorted(reads | writes, key=str.casefold):
            if name.casefold() not in declared_names:
                if name in reads and name in writes:
                    role = "Read/write tag (inferred)"
                elif name in writes:
                    role = "Output/tag (inferred from assignment)"
                else:
                    role = "Input/tag (inferred from read)"
                entities.append({"entity": name, "type": role, "declared": False})
                declared[name.casefold()] = role
            if name in reads:
                relations.append(f"{pou_name} reads {name}.")
            if name in writes:
                relations.append(f"{pou_name} writes {name}.")

        body = pou.get("body") or []

        def explain_condition(cond, label):
            condition_text = parser.unparse_expr(cond) if isinstance(cond, dict) else str(cond or "")
            used_conditions.append(condition_text)
            entities.append({"entity": f"{label}: {condition_text}", "type": "Conditional logic"})
            for ref in sorted(ast_refs(cond), key=lambda ref: str(ref or "").casefold()):
                relations.append(f"{ref} is used in {label} condition: {condition_text}.")
            return condition_text

        def explain_statements(statements, path_parts=None, branch_label="SEQUENTIAL"):
            path_parts = list(path_parts or [])
            for statement in statements or []:
                if statement.get("type") == "If":
                    cond_text = explain_condition(statement.get("cond"), "IF")
                    explain_statements(statement.get("then") or [], path_parts + [cond_text], "THEN")
                    seen = [cond_text]
                    for elsif_index, elsif in enumerate(statement.get("elsif") or [], 1):
                        elsif_text = explain_condition(elsif.get("cond"), f"ELSIF {elsif_index}")
                        branch_path = path_parts + [*(f"NOT ({prior})" for prior in seen), elsif_text]
                        explain_statements(elsif.get("body") or [], branch_path,
                                           f"ELSIF {elsif_index}: {elsif_text}")
                        seen.append(elsif_text)
                    if statement.get("else") is not None:
                        branch_path = path_parts + [*(f"NOT ({prior})" for prior in seen)]
                        explain_statements(statement.get("else") or [], branch_path, "ELSE")
                elif statement.get("type") == "Assign":
                    target = parser.unparse_expr(statement.get("target") or {})
                    value = parser.unparse_expr(statement.get("value") or {})
                    path_text = " AND ".join(path_parts) or "unconditional"
                    relations.append(f"{branch_label}: {target} := {value} when {path_text}.")
                elif statement.get("type") == "Call":
                    name = statement.get("name")
                    if name:
                        call_names.add(name)
                        relations.append(f"{pou_name} calls {name}.")
                else:
                    child_statements = []
                    for key, value in statement.items():
                        if key in ("target", "value", "cond"):
                            continue
                        if isinstance(value, list):
                            child_statements.extend(item for item in value if isinstance(item, dict))
                        elif isinstance(value, dict):
                            child_statements.append(value)
                    explain_statements(child_statements, path_parts, branch_label)

        explain_statements(body)
        for node in parser.iter_nodes(body):
            if node.get("type") == "Call":
                name = node.get("name")
                if name:
                    call_names.add(name)
        for call in pou.get("calls", []) or []:
            name = call.get("name")
            if name:
                if call.get("kind") == "fb_instance":
                    fb_invocation_names.add(name)
                    relations.append(f"{pou_name} invokes function-block instance {name} of type {call.get('type')}.")
                else:
                    call_names.add(name)
                    relations.append(f"{pou_name} calls {name}.")
        for timer in (pou.get("patterns") or {}).get("timers", []):
            if str(timer.get("type") or "").upper() == "TON":
                instance = timer.get("instance") or "Timer"
                timer_input, preset = timer.get("input"), timer.get("preset")
                relations.append(f"TON instance {instance} times while IN := {timer_input} remains TRUE, using preset PT := {preset}.")
                relations.append(f"{instance}.Q becomes TRUE after its input remains TRUE for the preset duration; it is the delayed timer output.")
                for assignment in ast_assignments(body):
                    target, value = assignment.get("target") or {}, assignment.get("value") or {}
                    if target.get("type") == "Var" and value.get("type") == "Field" and parser.unparse_expr(value).casefold() == f"{instance}.q".casefold():
                        relations.append(f"{parser.unparse_expr(target)} follows {instance}.Q, so it represents the delayed timer output rather than immediately mirroring {timer_input}.")

        graph = pou.get("graph") or {}
        nodes = graph.get("nodes") or []
        for node in nodes:
            kind = str(node.get("kind") or "logic element").replace("_", " ")
            label = node.get("name") or node.get("type_name") or node.get("id") or kind
            entities.append({"entity": label, "type": f"Ladder {kind}"})
        by_id = {str(n.get("id")): n for n in nodes}
        for edge in graph.get("edges") or []:
            src, dst = by_id.get(str(edge.get("from"))), by_id.get(str(edge.get("to")))
            if src and dst:
                left = src.get("name") or src.get("type_name") or src.get("id")
                right = dst.get("name") or dst.get("type_name") or dst.get("id")
                relations.append(f"Ladder connection: {left} feeds {right}.")
        for equation in graph.get("equations") or []:
            target, expr = equation.get("target"), equation.get("expression")
            if target and expr:
                relations.append(f"Ladder logic assigns {target} from {expr}.")

    # Remove exact duplicate entities and relationships while preserving order.
    entity_keys, unique_entities = set(), []
    for entity in entities:
        key = (entity.get("entity", "").casefold(), entity.get("type"))
        if key not in entity_keys:
            entity_keys.add(key)
            unique_entities.append(entity)
    relationships = list(dict.fromkeys(relations))
    call_names.difference_update(fb_invocation_names)
    statement_stats = [parser.ast_stats(p.get("body") or []) for p in pous if p.get("body") is not None]
    total_statements = sum((p.get("metrics") or {}).get("statements", stats.get("statements", 0)) or 0
                           for p, stats in zip([p for p in pous if p.get("body") is not None], statement_stats))
    assignment_count = sum(stats.get("assignments", 0) for stats in statement_stats)
    control_count = sum(sum(stats.get(key, 0) for key in ("if", "case", "for", "while", "repeat"))
                        for stats in statement_stats)
    fb_invocation_count = sum(1 for p in pous for node in parser.iter_nodes(p.get("body") or [])
                              if node.get("type") == "FunctionBlockInvocation")
    other_statement_count = max(0, total_statements - assignment_count - control_count - fb_invocation_count)
    max_complexity = max(((p.get("metrics") or {}).get("cyclomatic_complexity", 1) or 1 for p in pous), default=1)
    summary = {"program_units": len(pous), "variables": sum(len(flatten_vars(p)) for p in pous),
               "statements": total_statements, "assignments": assignment_count,
               "control_statements": control_count, "function_block_invocations": fb_invocation_count,
               "other_statements": other_statement_count,
               "max_complexity": max_complexity,
               "calls": len(call_names) + len(fb_invocation_names),
               "function_block_invocations": len(fb_invocation_names), "conditions": len(used_conditions)}
    explanations = []
    if is_fragment:
        explanations.append("Parsed as a Structured Text fragment (no PROGRAM/FUNCTION wrapper supplied).")
    elif pous:
        explanations.append(f"Parser V2 recognized {len(pous)} program unit{'s' if len(pous) != 1 else ''}.")
    if used_conditions:
        explanations.append(f"Found {len(used_conditions)} decision condition{'s' if len(used_conditions) != 1 else ''}, including ELSIF conditions.")
    if total_statements:
        explanations.append(f"Statement count: {total_statements} AST statements = {assignment_count} assignments + {control_count} control structure{'s' if control_count != 1 else ''} + {fb_invocation_count} function-block invocation{'s' if fb_invocation_count != 1 else ''} + {other_statement_count} other statements; ELSIF clauses are counted as conditions within their IF, not as separate statements.")
    if call_names:
        explanations.append("Detected calls to " + ", ".join(sorted(call_names)) + ".")
    if fb_invocation_names:
        explanations.append("Detected function-block invocation" + ("s" if len(fb_invocation_names) != 1 else "") + " of " + ", ".join(sorted(fb_invocation_names)) + ".")
    ladder_count = sum(len((p.get("graph") or {}).get("nodes") or []) for p in pous)
    if ladder_count:
        explanations.append(f"Parsed {ladder_count} Ladder/FBD graph elements and reconstructed rung equations from the exported wiring.")
    if not explanations:
        explanations.append("Structured Text parsed successfully.")
    return {"entities": unique_entities, "relationships": relationships, "conditions": used_conditions,
            "explanation": " ".join(explanations), "summary": summary, "pous": pous}


def extract_demo_categories(record):
    variables, conditions, assignments, fb_types, timer_instances, outputs = [], [], [], [], [], []
    timer_inputs, timer_presets = [], []
    contacts, coils, blocks, equations, wire_count = [], [], [], [], 0
    for pou in record.get("pous") or []:
        variables.extend(pou.get("variables") or [])
        ast = pou.get("body") or []
        for node in parser.iter_nodes(ast):
            if node.get("type") in ("If", "Elsif"):
                cond = node.get("cond")
                conditions.append(parser.unparse_expr(cond) if isinstance(cond, dict) else "")
            if node.get("type") == "Assign":
                target, value = node.get("target") or {}, node.get("value") or {}
                assignments.append(f"{parser.unparse_expr(target)} := {parser.unparse_expr(value)}")
                if value.get("type") == "Field":
                    outputs.append(parser.unparse_expr(value))
        for variable in pou.get("variables") or []:
            if variable.get("type_class") == "standard_fb":
                fb_types.append(variable.get("type"))
        for timer in (pou.get("patterns") or {}).get("timers", []):
            timer_instances.append(f"{timer.get('instance')} ({timer.get('type')})")
            if timer.get("input"):
                timer_inputs.append(f"IN := {timer['input']}")
            if timer.get("preset"):
                timer_presets.append(f"PT := {timer['preset']}")
        graph = pou.get("graph") or {}
        wire_count += len(graph.get("edges") or [])
        for node in graph.get("nodes") or []:
            label = node.get("name") or node.get("type_name") or node.get("id") or "unnamed"
            kind = str(node.get("kind") or "").casefold()
            if kind == "contact":
                contacts.append(label + (" (negated)" if node.get("negated") else ""))
            elif kind == "coil":
                coils.append(label + (f" ({node['modifier']})" if node.get("modifier") else ""))
            elif kind in ("block", "function_block"):
                blocks.append(f"{node.get('type_name') or label} ({label})" if node.get("type_name") else label)
        equations.extend(f"{eq.get('target')} := {eq.get('expression')}" for eq in graph.get("equations") or [] if eq.get("target") and eq.get("expression"))
    return [
        {"category": "Variables / tags", "example": ", ".join(dict.fromkeys(v.get("name", "") for v in variables if v.get("name")))},
        {"category": "Condition", "example": "\n".join(dict.fromkeys(c for c in conditions if c))},
        {"category": "Assignment", "example": "\n".join(dict.fromkeys(assignments))},
        {"category": "Function block", "example": ", ".join(dict.fromkeys(x for x in fb_types if x))},
        {"category": "Timer instance", "example": ", ".join(dict.fromkeys(timer_instances))},
        {"category": "Timer input", "example": ", ".join(dict.fromkeys(timer_inputs))},
        {"category": "Timer preset", "example": ", ".join(dict.fromkeys(timer_presets))},
        {"category": "Function-block output", "example": ", ".join(dict.fromkeys(outputs))},
        {"category": "Assignment dependency", "example": "\n".join(a for a in dict.fromkeys(assignments) if any(o in a for o in outputs))},
        {"category": "Ladder contacts", "example": ", ".join(dict.fromkeys(contacts))},
        {"category": "Ladder coils", "example": ", ".join(dict.fromkeys(coils))},
        {"category": "Ladder function blocks", "example": ", ".join(dict.fromkeys(blocks))},
        {"category": "Ladder wiring", "example": f"{wire_count} parsed connections" if wire_count else ""},
        {"category": "Ladder rung equation", "example": "\n".join(dict.fromkeys(equations))},
    ]


def present_parsed_record(parsed_record, is_fragment=False, parsed_path=None, knowledge_path=None):
    status = parsed_record.get("status", "failed")
    unit = {"pous": parsed_record.get("pous", [])}
    output = render_explanation(unit, is_fragment=is_fragment)
    context = project_context()
    parse_summary = context.get("parse") or {}
    graph_summary = context.get("graph") or {}
    parsed_path = parsed_path or artifact_paths((parsed_record.get("origin") or {}).get("file"))[0]
    knowledge_path = knowledge_path or artifact_paths((parsed_record.get("origin") or {}).get("file"))[1]
    knowledge_model = (json.loads(knowledge_path.read_text(encoding="utf-8"))
                       if knowledge_path.is_file() else graph_for_record(parsed_record))
    output.update({"parse_status": status, "parser": "PLC Parser V2",
                   "diagnostics": parsed_record.get("errors", []) + parsed_record.get("warnings", []),
                   "categories": extract_demo_categories(parsed_record),
                   "parsed_json_file": str(parsed_path.relative_to(ROOT)),
                   "knowledge_model_file": str(knowledge_path.relative_to(ROOT)),
                   "parsed_json_url": "/api/parsed/" + quote(parsed_path.name),
                   "knowledge_model_url": "/api/knowledge/" + quote(knowledge_path.name),
                   "parsed_record": parsed_record, "knowledge_model": knowledge_model,
                   "project": {"parsed_records": parse_summary.get("output_records", len(corpus())),
                               "parsed_pous": parse_summary.get("pous"), "variables": parse_summary.get("variables"),
                               "call_edges": parse_summary.get("call_edges"), "graph_entities": graph_summary.get("entities"),
                               "graph_relationships": graph_summary.get("relationships")},
                   "related_examples": related_examples(output["pous"])})
    return output


def parse_new_code(code, source_file="Motor_Control.st"):
    source = parser.strip_fences(code).strip()
    unit = None
    if source.startswith("<"):
        try:
            if "graphmodel" in source[:2000] or "<gnodes" in source[:5000]:
                unit = parser.parse_geb(source)
            elif "plcopen.org" in source[:3000] or re.search(r"<pou\b", source[:5000], re.I):
                unit = parser.parse_plcopen(source)
        except Exception as exc:
            return {"error": f"PLC XML could not be parsed: {exc}", "diagnostics": [],
                    "parser": "PLC Parser V2", "parse_status": "failed"}, 422
    if unit is None:
        unit = parser.build_st_unit(code)
    is_fragment = False
    if unit is None:
        fragment = parser.parse_fragment(code)
        if fragment and fragment.get("kind") == "statements":
            is_fragment = True
            flow = fragment.get("data_flow") or {"reads": [], "writes": []}
            variable_rows = []
            for name in flow.get("reads", []):
                variable_rows.append(("VAR_INPUT", [], name, "", None, None, None))
            for name in flow.get("writes", []):
                section = "VAR_IN_OUT" if name.casefold() in {n.casefold() for n in flow.get("reads", [])} else "VAR_OUTPUT"
                if not any(row[2].casefold() == name.casefold() for row in variable_rows):
                    variable_rows.append((section, [], name, "", None, None, None))
            sections = parser.sections_from_vars(variable_rows)
            fragment_pou = parser.make_pou("PROGRAM", "Entered_ST_fragment", sections,
                                           fragment.get("body") or [], "ok", body_language="ST")
            unit = {"pous": [fragment_pou], "types": [], "configurations": [], "global_variables": [],
                    "errors": fragment.get("errors", []), "warnings": fragment.get("warnings", [])}
    if unit is None:
        raw = parser.parse_st(code, build_ast=True)
        return {"error": "The project parser could not recognize this as Structured Text. Check the PLC syntax or try a supported ST program/fragment.",
                "diagnostics": raw.get("errors", []), "parser": "PLC Parser V2", "parse_status": "failed"}, 422
    file_name = Path(Path(source_file or "Motor_Control.st").name).name
    xml_kind = None
    if source.startswith("<"):
        xml_kind = "geb_graphical" if unit and any(p.get("graph") for p in unit.get("pous", [])) else "plcopen_xml"
    language = (unit.get("pous") or [{}])[0].get("body_language", "ST")
    if xml_kind == "geb_graphical":
        language = (unit.get("pous") or [{}])[0].get("graph", {}).get("language", language)
    content_hash = hashlib.sha256(code.encode("utf-8")).hexdigest()[:16]
    parse_status = parser.split_status(unit.get("errors", []), bool(unit.get("pous") or unit.get("types")))
    parsed_record = parser.new_record({"record_id": content_hash, "source": "PLC demo input",
                                       "original_file": file_name, "file_extension": Path(file_name).suffix or ".st"},
                                      xml_kind or ("st_fragment" if is_fragment else "st_program"), language, parse_status, unit)
    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    parsed_path, knowledge_path = artifact_paths(file_name)
    parsed_path.write_text(json.dumps(parsed_record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    parsed_record = json.loads(parsed_path.read_text(encoding="utf-8"))
    knowledge_model = graph_for_record(parsed_record)
    knowledge_path.write_text(json.dumps(knowledge_model, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return present_parsed_record(parsed_record, is_fragment=is_fragment, parsed_path=parsed_path, knowledge_path=knowledge_path), 200


class Handler(BaseHTTPRequestHandler):
    def respond(self, code, payload, content_type="application/json; charset=utf-8"):
        data = payload if isinstance(payload, bytes) else payload.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        route = urlparse(self.path).path
        if route == "/":
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            page = (APP_DIR / "plc_demo.html").read_bytes()
            self.send_header("Content-Length", str(len(page)))
            self.end_headers()
            self.wfile.write(page)
        elif route == "/api/version":
            self.respond(200, json.dumps({"version": "plc-demo-v7", "parser": "PLC Parser V2"}))
        elif route == "/api/sample":
            self.respond(200, SAMPLE_FILE.read_bytes(), "text/plain; charset=utf-8")
        elif route.startswith("/api/parsed/") or route.startswith("/api/knowledge/"):
            is_parsed = route.startswith("/api/parsed/")
            filename = Path(route.rsplit("/", 1)[-1]).name
            if filename != route.rsplit("/", 1)[-1] or not filename.endswith(".json"):
                self.respond(400, '{"error":"Invalid artifact name."}')
                return
            path = DEMO_DIR / filename
            if not path.is_file():
                self.respond(404, '{"error":"Artifact not found."}')
                return
            self.respond(200, path.read_bytes())
        elif route == "/api/parsed":
            if not DEMO_PARSED_FILE.is_file():
                self.respond(404, '{"error":"Parsed demo JSON is not available yet."}')
                return
            self.respond(200, DEMO_PARSED_FILE.read_bytes())
        elif route == "/api/knowledge":
            if not DEMO_KNOWLEDGE_FILE.is_file():
                self.respond(404, '{"error":"PLC Knowledge Model is not available yet."}')
                return
            self.respond(200, DEMO_KNOWLEDGE_FILE.read_bytes())
        elif route == "/api/demo":
            if not DEMO_PARSED_FILE.is_file():
                self.respond(404, json.dumps({"error": "Sample has not been parsed yet."}))
                return
            record = json.loads(DEMO_PARSED_FILE.read_text(encoding="utf-8"))
            self.respond(200, json.dumps(present_parsed_record(record), ensure_ascii=False))
        else:
            self.respond(404, "Not found", "text/plain; charset=utf-8")

    def do_POST(self):
        if urlparse(self.path).path != "/api/explain":
            self.respond(404, '{"error":"Not found"}')
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length) or b"{}")
            code = str(payload.get("code", ""))
            if not code.strip():
                self.respond(400, json.dumps({"error": "Paste PLC code first."}))
                return
            result, status = parse_new_code(code, str(payload.get("filename") or "Motor_Control.st"))
            self.respond(status, json.dumps(result, ensure_ascii=False))
        except (ValueError, UnicodeDecodeError) as exc:
            self.respond(400, json.dumps({"error": str(exc)}))


if __name__ == "__main__":
    if not PARSED_DATA.is_file():
        raise SystemExit(f"Parsed project corpus not found: {PARSED_DATA}")
    port = int(os.environ.get("PLC_DEMO_PORT", "8001"))
    print(f"PLC Code Explainer running at http://127.0.0.1:{port}")
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
