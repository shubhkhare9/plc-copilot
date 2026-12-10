#!/usr/bin/env python3
"""Browser explorer for the generated PLC Knowledge Graph V1."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs
from collections import defaultdict
from functools import lru_cache
import json

ROOT = Path(__file__).resolve().parents[1]
GRAPH = ROOT / "plc_ingestion" / "knowledge_graph_v1"
PAGE = Path(__file__).with_name("plc_graph_demo.html")

@lru_cache(maxsize=1)
def load_graph():
    def rows(name):
        path = GRAPH / name
        if not path.exists(): return []
        output = []
        with path.open(encoding="utf-8") as f:
            for line in f:
                try: output.append(json.loads(line))
                except (json.JSONDecodeError, TypeError): continue
        return output
    nodes = rows("graph_entities.jsonl")
    rels = rows("graph_relationships.jsonl")
    return nodes, rels

def query_graph(action, term="", limit=100, depth=2):
    nodes, rels = load_graph(); by_id = {n.get("id"): n for n in nodes}
    if action == "programs": selected = [n for n in nodes if n.get("type") == "POU"]
    elif action == "variables": selected = [n for n in nodes if n.get("type") == "Variable"]
    elif action == "function_blocks": selected = [n for n in nodes if n.get("type") in ("FunctionBlockInvocation", "CallTarget") and (n.get("properties") or {}).get("kind") == "fb_instance"]
    else:
        q = term.casefold()
        selected = [n for n in nodes if q and (q in str(n.get("id", "")).casefold() or q in json.dumps(n.get("properties", {}), ensure_ascii=False).casefold())]
        selected.sort(key=lambda n: (0 if str((n.get("properties") or {}).get("name", "")).casefold() == q else 1,
                                     0 if str(n.get("id", "")).casefold() == q else 1, str(n.get("id", ""))))
    if action in ("connected", "paths") and selected:
        selected = selected[:1] if action == "paths" else selected[:10]
        seeds = {n["id"] for n in selected}; frontier = set(seeds); ids = set(seeds); rels_out = []
        for _ in range(1 if action == "connected" else max(1, min(depth, 5))):
            next_frontier = set()
            for r in rels:
                if r.get("source") in frontier or r.get("target") in frontier:
                    if r not in rels_out: rels_out.append(r)
                    next_frontier.update((r.get("source"), r.get("target")))
            frontier = next_frontier - ids; ids.update(next_frontier)
            if len(rels_out) >= limit or not frontier: break
        rels_out = rels_out[:limit]
        selected = [by_id[i] for i in ids if i in by_id]
        return {"nodes": selected[:limit], "relationships": rels_out}
    if action in ("connected", "paths") and not selected: return {"nodes": [], "relationships": []}
    selected = selected[:limit]
    ids = {n.get("id") for n in selected}
    rels_out = [r for r in rels if r.get("source") in ids or r.get("target") in ids][:limit]
    return {"nodes": selected, "relationships": rels_out}

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/":
            body = PAGE.read_bytes(); self.send_response(200); self.send_header("Content-Type", "text/html; charset=utf-8"); self.end_headers(); self.wfile.write(body); return
        params = parse_qs(parsed.query)
        if parsed.path == "/api/query":
            data = query_graph(params.get("action", ["search"])[0], params.get("q", [""])[0], min(int(params.get("limit", ["100"])[0]), 500), int(params.get("depth", ["2"])[0]))
            body = json.dumps(data, ensure_ascii=False).encode()
            self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers(); self.wfile.write(body); return
        self.send_error(404)
    def log_message(self, *_): pass

if __name__ == "__main__":
    print("PLC Graph Query Demo: http://127.0.0.1:8002")
    ThreadingHTTPServer(("127.0.0.1", 8002), Handler).serve_forever()
