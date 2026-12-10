"""Unified application shell for the existing PLC Intelligence Copilot."""
from __future__ import annotations

import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "app"))

import plc_parser_core as parser
import plc_ladder_parser
import plc_project_workspace as workspaces
import plc_unified_ir as unified_ir

from plc_ingestion.rag_v1 import graph_retrieval, hybrid_pipeline

PAGE = (ROOT / "app" / "plc_unified.html").read_text(encoding="utf-8")


def parse_source(filename: str, content: str) -> dict:
    source = parser.strip_fences(content).strip()
    if not source:
        raise ValueError("Source content must not be empty")

    if source.startswith("<"):
        ladder = plc_ladder_parser.parse_ladder(source, filename)
        if ladder["status"] == "failed":
            return {
                "source_file": filename,
                "format": ladder["format"],
                "language": ladder["language"],
                "status": ladder["status"],
                "errors": ladder["errors"],
                "warnings": ladder["warnings"],
                "variables": ladder["variables"],
                "rungs": ladder["rungs"],
                "relationships": ladder["relationships"],
                "ladder": ladder["export"],
                "ir": unified_ir.build_ladder_ir(ladder),
            }
        ir = unified_ir.build_ladder_ir(ladder)
        validation = unified_ir.validate_ir(ir)
        result = {
            "source_file": filename,
            "format": ladder["format"],
            "language": ladder["language"],
            "status": ladder["status"],
            "errors": ladder["errors"],
            "warnings": ladder["warnings"],
            "variables": ladder["variables"],
            "rungs": ladder["rungs"],
            "relationships": ladder["relationships"],
            "ladder": ladder["export"],
            "ir": ir,
            "ir_validation": validation,
        }
        return result

    unit = parser.build_st_unit(content)
    if unit is None:
        fragment = parser.parse_fragment(content)
        if fragment and fragment.get("kind") == "statements":
            flow = fragment.get("data_flow") or {"reads": [], "writes": []}
            rows = []
            for name in flow["reads"]:
                rows.append(("VAR_INPUT", [], name, "", None, None, None))
            for name in flow["writes"]:
                rows.append(("VAR_OUTPUT", [], name, "", None, None, None))
            unit = {"pous": [parser.make_pou("PROGRAM", "Entered_ST_fragment", parser.sections_from_vars(rows), fragment.get("body") or [], "ok", body_language="ST")], "types": [], "configurations": [], "global_variables": [], "errors": fragment.get("errors", []), "warnings": fragment.get("warnings", [])}
        else:
            return {"source_file": filename, "format": "st_program", "language": "ST", "status": "failed", "errors": [{"code": "unrecognized_structured_text", "message": "The source could not be recognized as a supported Structured Text program or statement fragment."}], "warnings": [], "variables": [], "rungs": [], "relationships": [], "ir": unified_ir.build_st_ir({"pous": [], "types": [], "configurations": [], "global_variables": [], "errors": [], "warnings": []}, filename), "ir_validation": unified_ir.validate_ir(unified_ir.build_st_ir({"pous": [], "types": [], "configurations": [], "global_variables": [], "errors": [], "warnings": []}, filename))}

    ir = unified_ir.build_st_ir(unit, filename)
    validation = unified_ir.validate_ir(ir)
    variables = []
    for sec in unit.get("global_variables") or []:
        for var in sec.get("variables") or []:
            variables.append({**var, "parent_program": None, "section": sec.get("kind")})
    for pou in unit.get("pous") or []:
        for var in pou.get("variables") or []:
            variables.append({**var, "parent_program": pou.get("name"), "section": var.get("section")})

    assignments = []
    calls = []
    relationships = []
    for pou in unit.get("pous") or []:
        for assignment in unified_ir._iter_assignments(pou.get("ast") or pou.get("body")):
            target_node = assignment.get("target")
            target = target_node.get("name") if isinstance(target_node, dict) and target_node.get("type") == "Var" else str(target_node or "")
            expr = assignment.get("expr") or assignment.get("value")
            assignments.append({"target": target, "expression": parser.unparse_expr(expr) if expr else None, "line": assignment.get("line")})
        for call in pou.get("calls") or []:
            calls.append(call)
        ast = pou.get("ast") or pou.get("body")
        ast_flow = parser.data_flow(ast) if ast else {"reads": [], "writes": []}
        for read in ast_flow["reads"]:
            relationships.append({"type": "READS", "source": pou.get("name"), "target": read})
        for write in ast_flow["writes"]:
            relationships.append({"type": "WRITES", "source": pou.get("name"), "target": write})

    status = parser.split_status(unit.get("errors", []), bool(unit.get("pous") or unit.get("types")))
    return {
        "source_file": filename,
        "format": "st_program",
        "language": "ST",
        "status": status,
        "errors": unit.get("errors", []),
        "warnings": unit.get("warnings", []),
        "variables": variables,
        "assignments": assignments,
        "calls": calls,
        "rungs": [],
        "relationships": relationships,
        "ir": ir,
        "ir_validation": validation,
    }


class Handler(BaseHTTPRequestHandler):
    model = None

    def respond(self, status: int, payload: dict | bytes, content_type="application/json; charset=utf-8"):
        body = payload if isinstance(payload, bytes) else json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def read_json(self) -> dict:
        length = int(self.headers.get("Content-Length", "0"))
        if not length:
            return {}
        return json.loads(self.rfile.read(length) or b"{}")

    def do_GET(self):
        path = urlsplit(self.path).path
        if path in {"/", "/index.html"}:
            body = PAGE.encode("utf-8")
            self.respond(200, body, "text/html; charset=utf-8")
        elif path == "/api/workspaces":
            self.respond(200, workspaces.list_workspaces())
        elif path.startswith("/api/workspaces/"):
            workspace_id = path.rsplit("/", 1)[-1]
            try:
                self.respond(200, workspaces.get_workspace(workspace_id))
            except KeyError:
                self.respond(404, {"error": "Workspace not found"})
        else:
            self.respond(404, {"error": "Not found"})

    def do_POST(self):
        path = urlsplit(self.path).path
        try:
            payload = self.read_json()
            if path == "/api/workspaces":
                created = workspaces.create_workspace(str(payload.get("name") or "PLC Project"))
                self.respond(201, created)
                return
            if path == "/api/parse":
                result = parse_source(str(payload.get("filename") or "source.st"), str(payload.get("content") or ""))
                self.respond(200, result)
                return
            if path.startswith("/api/workspaces/") and path.endswith("/parse"):
                workspace_id = path.split("/")[3]
                filename = str(payload.get("filename") or "source.st")
                content = str(payload.get("content") or "")
                workspaces.save_source(workspace_id, filename, content)
                result = parse_source(filename, content)
                workspaces.save_artifact(workspace_id, Path(filename).stem + ".parsed.json", result)
                self.respond(200, result)
                return
            if path == "/api/graph/query":
                query = str(payload.get("query") or "").strip()
                if not query:
                    raise ValueError("query must not be empty")
                result = graph_retrieval.retrieve_graph(query, top_k=int(payload.get("top_k", 12)))
                self.respond(200, result)
                return
            if path == "/api/rag/ask":
                question = str(payload.get("question") or "").strip()
                if not question:
                    raise ValueError("question must not be empty")
                extra_context = []
                workspace_id = str(payload.get("workspace_id") or "").strip()
                if workspace_id:
                    try:
                        directory = workspaces.workspace_directory(workspace_id)
                        for parsed_file in sorted((directory / "parsed").glob("*.json")):
                            try:
                                parsed = json.loads(parsed_file.read_text(encoding="utf-8"))
                            except json.JSONDecodeError:
                                continue
                            extra_context.append({
                                "chunk_id": f"project:{parsed_file.stem}",
                                "source_file": parsed.get("source_file") or parsed_file.name,
                                "document_title": f"Uploaded PLC source: {parsed.get('source_file') or parsed_file.name}",
                                "source_type": "project_source",
                                "project_id": workspace_id,
                                "content": json.dumps(parsed, ensure_ascii=False),
                            })
                    except KeyError:
                        raise ValueError("Workspace not found")
                result = hybrid_pipeline.answer_hybrid_question(question, top_k=int(payload.get("top_k", 5)), model=self.model, generate=bool(payload.get("generate", True)), extra_context=extra_context)
                self.respond(200, result)
                return
            self.respond(404, {"error": "Not found"})
        except (json.JSONDecodeError, TypeError, ValueError, KeyError) as exc:
            self.respond(400, {"error": str(exc)})
        except Exception as exc:
            self.respond(500, {"error": str(exc)})


def main(host="127.0.0.1", port=8012):
    workspaces.ensure_root()
    graph_retrieval.load_graph()
    from plc_ingestion.rag_v1.pipeline import load_local_env
    load_local_env()
    print(f"AI-Powered PLC Intelligence Copilot running at http://{host}:{port}")
    print("Existing standalone demos remain available at ports 8001, 8002 and 8004.")
    ThreadingHTTPServer((host, port), Handler).serve_forever()


if __name__ == "__main__":
    main(host=os.environ.get("PLC_UNIFIED_HOST", "127.0.0.1"), port=int(os.environ.get("PLC_UNIFIED_PORT", "8012")))
