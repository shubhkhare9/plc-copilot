#!/usr/bin/env python3
"""Local RAG V1.1 browser interface; answer generation is optional."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import json
import os
import sys
from urllib.parse import urlsplit

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from plc_ingestion.rag_v1.pipeline import answer_question

PAGE=r"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>PLC RAG V1.1</title>
<style>body{font:16px system-ui,sans-serif;max-width:1050px;margin:32px auto;padding:0 18px;background:#f3f6f8;color:#152534}h1{margin-bottom:4px}.muted{color:#566876}form,.card{background:white;padding:16px;border:1px solid #d8e1e7;border-radius:10px;margin:16px 0}form{display:flex;gap:8px}input{flex:1}input,select,button{font:inherit;padding:10px;border:1px solid #b9c7cf;border-radius:7px}button{background:#14566b;color:white;border:0;cursor:pointer}.card h3{margin:0 0 8px}.meta{font-size:13px;color:#596b77;margin:8px 0}pre{white-space:pre-wrap;overflow-wrap:anywhere;font:14px/1.5 ui-monospace,monospace;margin:0}.answer{border-left:4px solid #16809d;padding-left:14px;white-space:pre-wrap}a{color:#0c647b}.pill{background:#e6f2f4;padding:3px 8px;border-radius:12px;font-size:12px}</style></head>
<body><h1>PLC RAG Pipeline V1.1</h1><div class="muted">Retrieve evidence from PLC code, project documentation and official PLC references. Answers are generated only when an API key is configured.</div>
<form id="form"><input id="q" placeholder="Ask about Motor_1, Run_Timer, TON, or an instrument tag" required><select id="k"><option>5</option><option>3</option><option>10</option></select><select id="source"><option value="">All sources</option><option>plc_code</option><option>parser_v2_summary</option><option>engineering_documentation</option><option>structured_text_comment</option><option>engineering_entity_description</option><option>external_documentation</option></select><button>Retrieve and answer</button></form><div id="status" class="muted"></div><section id="answer"></section><h2>Retrieved evidence</h2><main id="sources"></main>
<script>const esc=x=>String(x??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));document.querySelector('#form').addEventListener('submit',async e=>{e.preventDefault();let q=document.querySelector('#q').value,source=document.querySelector('#source').value;document.querySelector('#status').textContent='Retrieving evidence…';document.querySelector('#answer').innerHTML='';document.querySelector('#sources').innerHTML='';try{let res=await fetch('/api/ask',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({question:q,top_k:Number(document.querySelector('#k').value),source_types:source?[source]:null})});let d=await res.json();if(!res.ok)throw Error(d.error||res.statusText);let g=d.generation;document.querySelector('#status').textContent=`${d.retrieval.results.length} evidence chunks · ${d.retrieval.latency_ms} ms retrieval · ${g.status}`;document.querySelector('#answer').innerHTML=g.answer?`<article class="card"><h2>Grounded answer</h2><div class="answer">${esc(g.answer)}</div><div class="meta">Model: ${esc(g.model||'')}</div></article>`:`<article class="card"><h2>Answer generation</h2><p>${esc(g.message||'Retrieval completed. Start Ollama and pull the configured local model to generate an answer.')}</p></article>`;document.querySelector('#sources').innerHTML=d.retrieval.results.map((r,i)=>`<article class="card"><span class="pill">${esc(r.source_type)}</span> <b>${esc(r.document_title||r.source_file)}</b><div class="meta">${esc(r.source_file)} · ${esc(r.chunk_id)} · cosine ${Number(r.similarity).toFixed(3)}${r.page_number?` · page ${r.page_number}`:''}${r.source_url?` · <a href="${esc(r.source_url)}" target="_blank" rel="noreferrer">source</a>`:''}</div><pre>${esc(r.content)}</pre></article>`).join('')}catch(err){document.querySelector('#status').textContent='Request failed: '+err}})</script></body></html>"""

class Handler(BaseHTTPRequestHandler):
    model=None
    def do_GET(self):
        if self.path not in ('/','/index.html'):
            self.send_error(404); return
        body=PAGE.encode(); self.send_response(200); self.send_header('Content-Type','text/html; charset=utf-8'); self.send_header('Content-Length',str(len(body))); self.end_headers(); self.wfile.write(body)
    def do_POST(self):
        if self.path!='/api/ask': self.send_error(404); return
        try:
            payload=json.loads(self.rfile.read(int(self.headers.get('Content-Length','0'))))
            result=answer_question(payload.get('question',''),payload.get('top_k',5),payload.get('source_types'),model=self.model)
            body=json.dumps(result,ensure_ascii=False).encode(); self.send_response(200)
        except Exception as exc:
            body=json.dumps({'error':str(exc)}).encode(); self.send_response(500)
        self.send_header('Content-Type','application/json; charset=utf-8'); self.send_header('Content-Length',str(len(body))); self.end_headers(); self.wfile.write(body)
    def log_message(self,fmt,*args): print('[plc-rag] '+fmt%args)

def main(host='127.0.0.1',port=8003):
    from sentence_transformers import SentenceTransformer
    from plc_ingestion.rag_v1.pipeline import load_local_env
    load_local_env()
    index=ROOT/'plc_ingestion'/'rag_v1'/'index'
    manifest=json.loads((index/'index_manifest.json').read_text())
    Handler.model=SentenceTransformer(manifest['model_name'],local_files_only=True)
    print(f'PLC RAG V1.1 running at http://{host}:{port}')
    llm_provider=os.getenv('LLM_PROVIDER','ollama').strip().casefold()
    if llm_provider in {'ollama','local'}:
        print(f'Answer generation: local Ollama ({os.getenv("OLLAMA_MODEL","qwen2.5:3b")} at {os.getenv("OLLAMA_BASE_URL","http://127.0.0.1:11434")})')
    else:
        configured=bool(os.getenv('OPENAI_API_KEY'))
        provider=urlsplit(os.getenv('OPENAI_BASE_URL','https://api.openai.com/v1')).hostname or 'configured endpoint'
        print(f'Answer generation: {"configured" if configured else "not configured"} ({llm_provider}: {provider})')
    ThreadingHTTPServer((host,port),Handler).serve_forever()

if __name__=='__main__': main()
