#!/usr/bin/env python3
"""Local browser UI for vector + knowledge-graph PLC retrieval."""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit
import json
import os
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from plc_ingestion.rag_v1.hybrid_pipeline import answer_hybrid_question

PAGE = r"""<!doctype html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>PLC Hybrid RAG</title>
<style>
*{box-sizing:border-box}
body{font:15px/1.5 system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;max-width:1240px;margin:34px auto;padding:0 22px;background:#f4f7fa;color:#1b2b3a}
h1{font-size:28px;line-height:1.2;margin:0 0 7px;letter-spacing:-.03em}.intro,.muted{color:#647586}.intro{margin-bottom:22px}
form,.card,.panel{background:#fff;border:1px solid #dce5ec;border-radius:12px;box-shadow:0 2px 8px #18334a08}
form{display:flex;gap:10px;align-items:center;padding:13px;margin:18px 0}
input,select,button{font:inherit;padding:10px 12px;border:1px solid #cbd7e0;border-radius:8px}
input#q{flex:1;min-width:190px}label{white-space:nowrap;color:#45596b;font-size:14px}
label input{vertical-align:middle;margin:0 5px 0 0}
button{background:#14566b;color:white;border:0;font-weight:650;cursor:pointer;padding-inline:18px}
button:hover{background:#0d4658}button:focus-visible,input:focus-visible,select:focus-visible{outline:3px solid #84c5d5;outline-offset:2px}
.metrics{display:flex;flex-wrap:wrap;gap:8px;margin:16px 0;color:#526679;font-size:13px}
.metric{background:#eaf1f5;border:1px solid #dce6ec;border-radius:8px;padding:7px 10px}
.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:18px;margin-top:24px}
.section-title{font-size:19px;letter-spacing:-.02em;margin:0 0 10px}.section-title .count{font-size:13px;font-weight:500;color:#728393;margin-left:5px}
.results{display:grid;gap:10px}.card{padding:14px 15px;margin:0;min-width:0}
.card-head{display:flex;justify-content:space-between;align-items:flex-start;gap:12px;margin-bottom:8px}
.card-title{font-size:15px;font-weight:700;overflow-wrap:anywhere}.source{font-size:12px;color:#65778a;overflow-wrap:anywhere;margin-top:3px}.source-link{display:inline-block;margin:2px 0 8px;color:#14657a;font-size:12px;font-weight:700;text-decoration:none}.source-link:hover{text-decoration:underline}
.chips{display:flex;flex-wrap:wrap;gap:6px;margin:7px 0}.chip{background:#edf4f6;color:#285368;border-radius:999px;padding:3px 8px;font-size:11px;font-weight:650}
.chip.score{background:#eef1fb;color:#404c81}.chunk{font-size:11px;color:#8492a0;font-family:ui-monospace,monospace;overflow-wrap:anywhere}
.passage{font:13px/1.6 ui-monospace,SFMono-Regular,Menlo,monospace;white-space:pre-wrap;overflow-wrap:anywhere;background:#f8fafc;border:1px solid #edf1f4;border-radius:8px;padding:10px 11px;color:#243648}
.entity-name{font-size:17px;font-weight:750;letter-spacing:-.02em}.entity-kind{font-size:12px;color:#708090;font-weight:600}
.entity-description{margin:8px 0 0;color:#34495b;font-size:13px}
.fact-list{display:grid;gap:5px;margin:10px 0 0;padding:0;list-style:none}
.fact-list li{font-size:13px;color:#405568;padding-left:14px;position:relative}
.fact-list li:before{content:"";position:absolute;left:2px;top:.62em;width:5px;height:5px;border-radius:50%;background:#56a4ad}
.relations{display:flex;flex-wrap:wrap;gap:6px;margin-top:11px}.relation{border:1px solid #dce7ec;border-radius:7px;padding:4px 7px;font-size:11px;color:#52697a;background:#fbfcfd}
.answer-card{padding:18px;border-left:4px solid #1590a3}.answer-card.error{border-left-color:#d29537;background:#fffdf8}
.answer{white-space:pre-wrap;color:#21374a}.answer-message{margin:4px 0 0;color:#785b26;font-size:14px}
.empty{padding:14px;border:1px dashed #cbd7e0;border-radius:10px;color:#738394;background:#fbfcfd;font-size:13px}
.context-card{margin-top:24px;padding:16px}.context-summary{display:flex;gap:9px;flex-wrap:wrap;margin-bottom:13px}
details{border-top:1px solid #e6edf1;padding-top:10px}details summary{cursor:pointer;color:#14566b;font-weight:650}
.context-block{margin-top:10px}.context-block h3{font-size:13px;margin:12px 0 5px;color:#53687a}
.context-block pre{font:12px/1.5 ui-monospace,monospace;background:#f7f9fb;padding:10px;border-radius:8px;overflow:auto;max-height:300px}
@media(max-width:760px){body{padding:0 14px;margin:22px auto}.grid{grid-template-columns:1fr}form{flex-wrap:wrap}form input#q{flex-basis:100%}.card-head{display:block}}
</style></head>
<body><h1>PLC Hybrid RAG Prototype</h1>
<div class="intro">Compare semantic search, exact PLC keyword matching, fused results, and related engineering evidence.</div>
<form id="form"><input id="q" placeholder="Ask about Motor_1, Run_Timer, tank level, or a sensor tag" required>
<select id="k"><option>5</option><option>3</option><option>10</option></select>
<label><input id="generate" type="checkbox" checked> Generate answer</label><button>Search</button></form>
<div id="status" class="metrics" aria-live="polite"></div><section id="answer"></section>
<div class="grid">
<section><h2 class="section-title">Dense search <span class="count">Meaning-based</span></h2><main class="results" id="dense"></main></section>
<section><h2 class="section-title">BM25 search <span class="count">Keyword-based</span></h2><main class="results" id="bm25"></main></section>
<section><h2 class="section-title">Combined ranking <span class="count">RRF</span></h2><main class="results" id="hybrid"></main></section>
<section><h2 class="section-title">Knowledge graph <span class="count">Entities and links</span></h2><main class="results" id="graph"></main></section>
</div>
<section><h2 class="section-title" style="margin-top:24px">Answer context</h2><div id="context" class="card context-card muted">Context will appear after a search.</div></section>
<script>
const esc=x=>String(x??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const fmt=(name,value,digits=3)=>value===undefined||value===null?'':`${name} ${Number(value).toFixed(digits)}`;
const sourceName=r=>r.source_file||r.document_title||'Source unavailable';
const sourceHref=r=>{try{const u=new URL(String(r.source_url||''));return u.protocol==='https:'?u.href:''}catch{return ''}};
const textCard=(r,kind)=>`<article class="card">
<div class="card-head"><div><div class="card-title">${esc(r.document_title||r.source_file||'PLC evidence')}</div><div class="source">${esc(sourceName(r))}</div></div>
<span class="chunk">${esc(r.chunk_id||'')}</span></div>
<div class="chips">${kind?`<span class="chip">${esc(kind)}</span>`:''}
${[['Publisher',r.publisher],['Vendor',r.vendor],['Version',r.source_version],['Section',r.section_name],['Page',r.page_number],['Authority',r.source_authority],['Function block',r.function_block]].filter(([,v])=>v!==undefined&&v!==null&&v!=='').map(([k,v])=>`<span class="chip">${esc(k)}: ${esc(v)}</span>`).join('')}
${r.similarity!==undefined?`<span class="chip score">${esc(fmt('Cosine',r.similarity))}</span>`:''}
${r.bm25_score!==undefined?`<span class="chip score">${esc(fmt('BM25',r.bm25_score))}</span>`:''}
${r.rrf_score!==undefined?`<span class="chip score">${esc(fmt('RRF',r.rrf_score,5))}</span>`:''}
${r.channel_rank!==undefined?`<span class="chip">Rank ${esc(r.channel_rank)}</span>`:''}
${r.relevance_score!==undefined?`<span class="chip ${r.relevant?'':'score'}">${r.relevant?'Relevant':'Filtered'} · ${esc((r.relevance_terms||[]).join(', ')||'no topic terms')}</span>`:''}
${r.retrieval_sources?`<span class="chip">${esc(r.retrieval_sources.join(' + '))}</span>`:''}</div>
${sourceHref(r)?`<a class="source-link" href="${esc(sourceHref(r))}" target="_blank" rel="noopener noreferrer">Open official source</a>`:''}
<div class="passage">${esc(r.content||'No passage text available.')}</div></article>`;
const graphCard=(r,nodesById)=>{
const entity=r.entity||{},p=entity.properties||{},name=p.name||p.instance||p.target||p.expression||r.entity_id||'PLC entity';
const descriptions=[...(Array.isArray(p.descriptions)?p.descriptions:[]),...(Array.isArray(p.evidence)?p.evidence.map(x=>typeof x==='string'?x:x.source_unit||x.description||''):[])].filter(Boolean);
const related=(r.relationships||[]).map(edge=>{
const otherId=edge.source===r.entity_id?edge.target:edge.source,other=nodesById.get(otherId),otherProps=(other&&other.properties)||{};
const otherName=otherProps.name||otherProps.instance||otherProps.target||otherProps.expression||otherId||'Related entity';
return `<span class="relation"><b>${esc(edge.type||'RELATED_TO')}</b> · ${esc(otherName)}</span>`;
}).join('');
const useful=[['Category',p.category],['Source ID',p.source_id],['Mentions',p.mention_count]].filter(([,v])=>v!==undefined&&v!==null);
return `<article class="card"><div class="card-head"><div><div class="entity-name">${esc(name)}</div><div class="entity-kind">${esc(r.entity_type||entity.type||'Entity')}</div></div><span class="chunk">${esc(r.entity_id||'')}</span></div>
<div class="source">${esc(p.source_file||r.source_file||'Source file unavailable')}</div>
<div class="chips">${useful.map(([k,v])=>`<span class="chip">${esc(k)}: ${esc(v)}</span>`).join('')}</div>
${descriptions.length?`<ul class="fact-list">${[...new Set(descriptions)].slice(0,5).map(x=>`<li>${esc(x)}</li>`).join('')}</ul>`:`<p class="entity-description">No description was recorded for this graph entity.</p>`}
${related?`<div class="relations">${related}</div>`:''}</article>`;
};
const render=(id,rows,kind='',nodesById=new Map())=>document.querySelector('#'+id).innerHTML=rows.length?rows.map(r=>id==='graph'?graphCard(r,nodesById):textCard(r,kind)).join(''):'<p class="empty">No matching evidence for this search.</p>';
document.querySelector('#form').addEventListener('submit',async e=>{
e.preventDefault();const status=document.querySelector('#status');status.textContent='Retrieving evidence…';
for(const id of ['answer','dense','bm25','hybrid','graph'])document.querySelector('#'+id).innerHTML='';
try{
const res=await fetch('/api/ask',{method:'POST',headers:{'Content-Type':'application/json'},
body:JSON.stringify({question:document.querySelector('#q').value,top_k:Number(document.querySelector('#k').value),generate:document.querySelector('#generate').checked})});
const d=await res.json();if(!res.ok)throw Error(d.error||res.statusText);
const r=d.retrieval,m=r.metrics,g=r.graph,gen=d.generation,dbg=d.debug_report||{},intent=r.query_processing||{};
status.innerHTML=[['Intent',intent.intent||'unknown'],['Answer check',(dbg.answer_validation||{}).status||'not run'],['Dense',`${m.dense_ms} ms`],['BM25',`${m.bm25_ms} ms`],['Graph',`${m.graph_ms} ms`],['Fusion',`${m.rrf_ms} ms`],['Total',`${m.total_retrieval_ms} ms`],['Chunks',`${m.unique_chunks} unique / ${m.retrieved_chunks} retrieved`]].map(([k,v])=>`<span class="metric"><b>${esc(k)}</b> ${esc(v)}</span>`).join('');
document.querySelector('#answer').innerHTML=gen.answer
?`<article class="card answer-card"><div class="card-title">Generated answer</div><div class="answer">${esc(gen.answer)}</div><div class="source">Model: ${esc(gen.model||'not reported')}</div></article>`
:`<article class="card answer-card ${gen.status==='api_error'?'error':''}"><div class="card-title">${gen.status==='api_error'?'Answer generation unavailable':'Generated answer'}</div><p class="answer-message">${esc(gen.message||'Generation skipped. Retrieved evidence is available below.')}</p></article>`;
const nodesById=new Map(g.nodes.map(node=>[node.id,node]));
render('dense',r.dense.results,'Dense search');render('bm25',r.bm25.results,'BM25 search');render('hybrid',r.hybrid.results,'RRF');render('graph',g.evidence,'',nodesById);
const context=d.context;
document.querySelector('#context').innerHTML=`<div class="context-summary"><span class="chip">${context.passages.length} answer passages</span><span class="chip">${context.graph_entities.length} graph entities</span><span class="chip">${context.graph_relationships.length} graph relationships</span><span class="chip">${context.associated_documents.length} linked documents</span><span class="chip">${(context.graph_document_links||[]).length} exact function-block/document links</span></div>
<details><summary>Retrieval debugging report · original query, intent, all channels, evidence and validation</summary>
<div class="context-block"><h3>Original query and classified intent</h3><pre>${esc(JSON.stringify({original_query:dbg.original_query,intent:dbg.classified_intent},null,2))}</pre></div>
<div class="context-block"><h3>Dense results (ranked, relevance annotated)</h3><pre>${esc(JSON.stringify(dbg.dense_results,null,2))}</pre></div>
<div class="context-block"><h3>BM25 results (ranked, relevance annotated)</h3><pre>${esc(JSON.stringify(dbg.bm25_results,null,2))}</pre></div>
<div class="context-block"><h3>RRF results</h3><pre>${esc(JSON.stringify(dbg.rrf_results,null,2))}</pre></div>
<div class="context-block"><h3>Knowledge graph raw evidence</h3><pre>${esc(JSON.stringify(dbg.knowledge_graph_results,null,2))}</pre></div>
<div class="context-block"><h3>Final selected evidence and validation</h3><pre>${esc(JSON.stringify({evidence:dbg.final_selected_evidence,relevance_status:dbg.evidence_relevance_status,answer:dbg.generated_answer,validation:dbg.answer_validation},null,2))}</pre></div>
<div class="context-block"><h3>Structured context sent to the model</h3>
<div class="context-block"><h3>Hybrid passages</h3><pre>${esc(JSON.stringify(context.passages,null,2))}</pre></div>
<div class="context-block"><h3>Graph entities and relationships</h3><pre>${esc(JSON.stringify({entities:context.graph_entities,relationships:context.graph_relationships},null,2))}</pre></div>
<div class="context-block"><h3>Exact function-block/document links</h3><pre>${esc(JSON.stringify(context.graph_document_links||[],null,2))}</pre></div>
<div class="context-block"><h3>Associated documentation</h3><pre>${esc(JSON.stringify(context.associated_documents,null,2))}</pre></div></div></details>`;
}catch(err){status.textContent='Request failed: '+err}
});
</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    model = None

    def do_GET(self) -> None:
        if urlsplit(self.path).path not in ("/", "/index.html"):
            self.send_error(404)
            return
        body = PAGE.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:
        if urlsplit(self.path).path != "/api/ask":
            self.send_error(404)
            return
        try:
            payload = json.loads(
                self.rfile.read(int(self.headers.get("Content-Length", "0")))
            )
            question = str(payload.get("question") or "").strip()
            if not question:
                raise ValueError("question must not be empty")
            result = answer_hybrid_question(
                question,
                top_k=payload.get("top_k", 5),
                model=self.model,
                generate=bool(payload.get("generate", True)),
            )
            body = json.dumps(result, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
        except (json.JSONDecodeError, TypeError, ValueError) as exc:
            body = json.dumps({"error": str(exc)}).encode("utf-8")
            self.send_response(400)
        except Exception as exc:
            body = json.dumps({"error": str(exc)}).encode("utf-8")
            self.send_response(500)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt: str, *args: object) -> None:
        print("[plc-hybrid-rag] " + fmt % args)


def main(host: str = "127.0.0.1", port: int = 8004) -> None:
    from sentence_transformers import SentenceTransformer
    from plc_ingestion.rag_v1.pipeline import load_local_env
    from plc_ingestion.rag_v1.graph_retrieval import load_graph
    from app.plc_semantic_search import load_artifacts

    load_local_env()
    index = ROOT / "plc_ingestion" / "rag_v1" / "index"
    manifest_path = index / "index_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Vector index manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    Handler.model = SentenceTransformer(
        manifest["model_name"], local_files_only=True
    )
    load_artifacts(index)
    graph = load_graph()
    print(
        f"PLC Hybrid RAG running at http://{host}:{port} "
        f"({graph['node_count']} graph nodes, "
        f"{graph['relationship_count']} relationships)"
    )
    llm_provider = os.getenv("LLM_PROVIDER", "ollama").strip().casefold()
    if llm_provider in {"ollama", "local"}:
        print(
            "Answer generation: local Ollama "
            f"({os.getenv('OLLAMA_MODEL', 'qwen2.5:3b')} at "
            f"{os.getenv('OLLAMA_BASE_URL', 'http://127.0.0.1:11434')})"
        )
    else:
        configured = bool(os.getenv("OPENAI_API_KEY"))
        provider = urlsplit(
            os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
        ).hostname or "configured endpoint"
        print(
            f"Answer generation: {'configured' if configured else 'not configured'} "
            f"({llm_provider}: {provider})"
        )
    ThreadingHTTPServer((host, port), Handler).serve_forever()


if __name__ == "__main__":
    main()
