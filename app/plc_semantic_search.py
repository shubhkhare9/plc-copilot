"""Local semantic search over Week 10 PLC chunks.

The index is created by notebooks/PLC_Semantic_Search_Embeddings.ipynb. FAISS is
used when the saved index backend is faiss; an exact NumPy cosine fallback is
supported for environments where FAISS is unavailable.
"""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from functools import lru_cache
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import parse_qs, urlparse
import json
import re
import time

import numpy as np

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent
ARTIFACT_DIR = ROOT / "plc_ingestion" / "semantic_search"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


@lru_cache(maxsize=4)
def load_artifacts(artifact_dir: Path = ARTIFACT_DIR):
    manifest = json.loads((artifact_dir / "index_manifest.json").read_text(encoding="utf-8"))
    metadata = [json.loads(line) for line in (artifact_dir / "embedding_metadata.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    chunks = {row["chunk_id"]: row.get("content", "") for row in
              (json.loads(line) for line in (artifact_dir / manifest["chunk_file"]).read_text(encoding="utf-8").splitlines() if line.strip())}
    for row in metadata:
        row["content"] = chunks.get(row["chunk_id"], "")
    if manifest["backend"] == "faiss":
        try:
            import faiss
            index = faiss.read_index(str(artifact_dir / "plc_chunks.faiss"))
            vectors = None
        except ImportError:
            index = None
            vectors = np.load(artifact_dir / "embedding_vectors.npy", mmap_mode="r")
    else:
        index = None
        vectors = np.load(artifact_dir / "embedding_vectors.npy", mmap_mode="r")
    bm25 = _build_bm25(metadata)
    return manifest, metadata, index, vectors, bm25


def _terms(text):
    terms=[]
    for token in re.findall(r"[a-z0-9_]+", str(text).casefold()):
        terms.append(token)
        terms.extend(part for part in token.split('_') if len(part)>1)
    return terms


def _build_bm25(metadata, k1=1.2, b=0.75):
    postings=defaultdict(list); identifier_postings=defaultdict(list); lengths=[]
    for doc_id,row in enumerate(metadata):
        freqs=Counter(_terms(row.get("content", ""))); length=sum(freqs.values()); lengths.append(length)
        for term,tf in freqs.items(): postings[term].append((doc_id,tf))
        searchable=" ".join((str(row.get("content") or ""),str(row.get("program_name") or ""),
                             str(row.get("document_title") or ""),Path(str(row.get("source_file") or "")).stem))
        for identifier in set(_identifiers(searchable)):
            identifier_postings[identifier].append(doc_id)
    return {"postings":dict(postings),"lengths":np.asarray(lengths,dtype=np.float32),
            "identifier_postings":dict(identifier_postings),
            "avg_length":float(np.mean(lengths)) if lengths else 1.0,"n_docs":len(metadata),"k1":k1,"b":b}


def _identifiers(text):
    """PLC names worth exact matching: underscored names, tags, and acronyms."""
    found=[]
    ignored={"ST","PLC","IEC","TRUE","FALSE","BOOL","REAL","TIME","INT","DINT","DWORD",
             "UDINT","IN","OUT","PT","ET","VAR","END_VAR","PROGRAM","FUNCTION",
             "FUNCTION_BLOCK","AND","OR","NOT"}
    for token in re.findall(r"[A-Za-z][A-Za-z0-9]*(?:_[A-Za-z0-9]+)*",str(text)):
        if token.upper() in ignored: continue
        if "_" in token or re.search(r"[A-Za-z]\d",token) or (len(token)>2 and token.isupper()) or token.upper() in {"TON","TONR","TOF","TP"}:
            found.append(token.casefold())
    return found


def _bm25_rank(query, bm25, limit=200):
    scores = _bm25_scores(query, bm25)
    return sorted(scores,key=lambda doc_id:(-scores[doc_id],doc_id))[:limit]


def retrieve_components(query: str, top_k: int = 5, artifact_dir: Path = ARTIFACT_DIR,
                        model=None, force_numpy: bool = True,
                        source_types: list[str] | None = None):
    """Return independent dense-cosine and BM25 rankings over the same chunks."""
    query = str(query or "").strip()
    if not 1 <= int(top_k) <= 20:
        raise ValueError("top_k must be between 1 and 20")
    if not query:
        empty = {"results": [], "latency_ms": 0.0}
        return {"query": query, "dense": dict(empty), "bm25": dict(empty)}

    manifest, metadata, index, vectors, bm25 = load_artifacts(artifact_dir)
    if force_numpy:
        index = None
        vectors = _read_vectors(artifact_dir, manifest)
    if model is None:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(manifest["model_name"], local_files_only=True)

    candidate_count = min(len(metadata), max(100, int(top_k) * 20))
    allowed = set(source_types or [])
    dense_started = time.perf_counter()
    query_vector = model.encode(
        [query], convert_to_numpy=True, normalize_embeddings=True
    ).astype(np.float32)[0]
    if index is not None:
        dense_scores, dense_ids = index.search(
            query_vector.reshape(1, -1), candidate_count
        )
        dense_order = [
            (int(doc_id), float(score))
            for doc_id, score in zip(dense_ids[0], dense_scores[0])
            if doc_id >= 0
        ]
    else:
        matrix = vectors if vectors is not None else _read_vectors(artifact_dir, manifest)
        similarities = np.asarray(matrix @ query_vector, dtype=np.float32)
        if allowed:
            similarities = np.asarray(
                [
                    score if metadata[doc_id].get("source_type") in allowed else -np.inf
                    for doc_id, score in enumerate(similarities)
                ],
                dtype=np.float32,
            )
        dense_ids = np.argsort(-similarities, kind="stable")[:candidate_count]
        dense_order = [
            (int(doc_id), float(similarities[doc_id]))
            for doc_id in dense_ids
            if np.isfinite(similarities[doc_id])
        ]
    dense_elapsed = (time.perf_counter() - dense_started) * 1000

    bm25_started = time.perf_counter()
    bm25_scores = _bm25_scores(query, bm25)
    bm25_order = sorted(
        bm25_scores,
        key=lambda doc_id: (-bm25_scores[doc_id], doc_id),
    )
    if allowed:
        bm25_order = [
            doc_id for doc_id in bm25_order
            if metadata[doc_id].get("source_type") in allowed
        ]
    bm25_order = bm25_order[:candidate_count]
    bm25_elapsed = (time.perf_counter() - bm25_started) * 1000

    dense_results = [
        {**metadata[doc_id], "similarity": score, "dense_rank": rank}
        for rank, (doc_id, score) in enumerate(dense_order[:top_k], 1)
    ]
    bm25_results = [
        {
            **metadata[doc_id],
            "bm25_score": bm25_scores[doc_id],
            "bm25_rank": rank,
            "exact_identifier_matches": sorted(
                set(_identifiers(query)).intersection(
                    _identifiers(
                        " ".join(
                            str(metadata[doc_id].get(field) or "")
                            for field in ("content", "program_name", "document_title", "source_file")
                        )
                    )
                )
            ),
        }
        for rank, doc_id in enumerate(bm25_order[:top_k], 1)
    ]
    return {
        "query": query,
        "dense": {
            "results": dense_results,
            "latency_ms": round(dense_elapsed, 2),
            "model_name": manifest["model_name"],
        },
        "bm25": {
            "results": bm25_results,
            "latency_ms": round(bm25_elapsed, 2),
        },
    }


def _bm25_scores(query, bm25):
    scores = defaultdict(float)
    terms = set(_terms(query))
    n = bm25["n_docs"]
    lengths = bm25["lengths"]
    avg = max(bm25["avg_length"], 1.0)
    for term in terms:
        docs = bm25["postings"].get(term, ())
        if not docs:
            continue
        df = len(docs)
        idf = np.log(1.0 + (n - df + 0.5) / (df + 0.5))
        for doc_id, tf in docs:
            denom = tf + bm25["k1"] * (
                1 - bm25["b"] + bm25["b"] * lengths[doc_id] / avg
            )
            scores[doc_id] += float(
                idf * tf * (bm25["k1"] + 1) / denom
            )
    return scores


def search(query: str, top_k: int = 5, source_types: list[str] | None = None,
           artifact_dir: Path = ARTIFACT_DIR, model=None, hybrid: bool = True,
           force_numpy: bool = False, program_name: str | None = None,
           min_similarity: float = 0.63):
    """Rank matches and return only results above the cosine confidence cutoff."""
    query = str(query or "").strip()
    min_similarity = min(1.0, max(-1.0, float(min_similarity)))
    if not query:
        return {"query": query, "results": [], "latency_ms": 0.0,
                "min_similarity": min_similarity}
    manifest, metadata, index, vectors, bm25 = load_artifacts(artifact_dir)
    if force_numpy:
        index = None
        vectors = _read_vectors(artifact_dir, manifest)
    if model is None:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(manifest["model_name"], local_files_only=True)
    started = time.perf_counter()
    q = model.encode([query], convert_to_numpy=True, normalize_embeddings=True).astype(np.float32)
    allowed = set(source_types or [])
    program_filter=(program_name or "").strip().casefold()
    n=len(metadata); candidate_count=min(n,max(100,int(top_k)*20))
    if index is not None and not allowed:
        dense_scores, dense_ids = index.search(q,candidate_count)
        dense_rank={int(doc_id):rank for rank,doc_id in enumerate(dense_ids[0],1) if doc_id>=0}
        cosine={int(doc_id):float(score) for doc_id,score in zip(dense_ids[0],dense_scores[0]) if doc_id>=0}
    else:
        mat=vectors if vectors is not None else _read_vectors(artifact_dir,manifest)
        sims=np.asarray(mat@q[0],dtype=np.float32)
        if allowed or program_filter:
            sims=np.array([score if (not allowed or metadata[i].get('source_type') in allowed) and
                           (not program_filter or str(metadata[i].get('program_name') or '').casefold()==program_filter)
                           else -np.inf for i,score in enumerate(sims)],dtype=np.float32)
        keep=min(candidate_count,int(np.isfinite(sims).sum()))
        ids=np.argpartition(-sims,keep-1)[:keep] if keep else []
        ids=sorted((int(i) for i in ids if np.isfinite(sims[i])),key=lambda i:float(sims[i]),reverse=True)
        dense_rank={doc_id:rank for rank,doc_id in enumerate(ids,1)}
        cosine={doc_id:float(sims[doc_id]) for doc_id in ids}
    lexical_ids=_bm25_rank(query,bm25,candidate_count) if hybrid else []
    if allowed or program_filter:
        lexical_ids=[i for i in lexical_ids if (not allowed or metadata[i].get('source_type') in allowed) and
                     (not program_filter or str(metadata[i].get('program_name') or '').casefold()==program_filter)]
    lexical_rank={doc_id:rank for rank,doc_id in enumerate(lexical_ids,1)}
    query_identifiers=set(_identifiers(query))
    exact_hit_counts=Counter()
    for identifier in query_identifiers:
        docs=bm25["identifier_postings"].get(identifier,())
        if len(docs)>2500: continue
        exact_hit_counts.update(docs)
    exact_docs=set(exact_hit_counts)
    if allowed or program_filter:
        exact_docs={i for i in exact_docs if (not allowed or metadata[i].get('source_type') in allowed) and
                    (not program_filter or str(metadata[i].get('program_name') or '').casefold()==program_filter)}
    candidates=((set(dense_rank)|set(lexical_rank)|exact_docs) if hybrid else (set(dense_rank)|exact_docs))
    fused=[]
    dense_score_array=sims if index is None else None
    for doc_id in candidates:
        dense_r=dense_rank.get(doc_id); lexical_r=lexical_rank.get(doc_id)
        rrf=((0.7/(60+dense_r) if dense_r else 0.0)+(0.3/(60+lexical_r) if lexical_r else 0.0)) if hybrid else (1.0/(60+dense_r) if dense_r else 0.0)
        dense_score=cosine.get(doc_id)
        if dense_score is None:
            if index is not None: dense_score=float(np.dot(index.reconstruct(int(doc_id)),q[0]))
            else: dense_score=float(dense_score_array[int(doc_id)])
        row=metadata[doc_id]
        # Entity extraction emits one short vector per mention, often repeating
        # the same source paragraph. Keep those records as provenance, but do
        # not let them crowd out the source documentation/code chunks.
        if row.get('source_type') == 'engineering_entity_description':
            continue
        matched_count=exact_hit_counts.get(doc_id,0)
        program=str(row.get("program_name") or "").casefold()
        exact_boost=0.018*(matched_count/max(1,len(query_identifiers))) if query_identifiers else 0.0
        if program_filter and program==program_filter: exact_boost+=0.02
        elif program and program in query_identifiers: exact_boost+=0.008
        source_type=row.get("source_type")
        query_lc=query.casefold()
        if any(term in query_lc for term in ("function block","manual","vendor","codesys","siemens")) and source_type=="external_documentation":
            exact_boost+=0.003
        if any(term in query_lc for term in ("program","condition","assign","declared","variable","uses")) and source_type in {"plc_code","parser_v2_summary"}:
            exact_boost+=0.002
        rrf+=exact_boost
        fused.append((doc_id,rrf,dense_score))
    fused.sort(key=lambda item:(-item[1],-item[2]))
    # Limit repeated results from the same source file.
    chosen=[]; source_counts=Counter()
    for doc_id,rrf,dense_score in fused:
        row=metadata[doc_id]
        matched_count=exact_hit_counts.get(doc_id,0)
        if dense_score < min_similarity and not matched_count:
            continue
        source_key=str(row.get('source_file') or '').casefold()
        if source_counts[source_key]>=3: continue
        chosen.append((doc_id,rrf,dense_score))
        source_counts[source_key]+=1
        if len(chosen)>=max(1,int(top_k)): break
    elapsed=(time.perf_counter()-started)*1000
    results=[]
    for doc_id,rrf,dense_score in chosen:
        results.append({**metadata[doc_id],"similarity":dense_score,"hybrid_score":rrf})
    return {"query":query,"results":results,"latency_ms":round(elapsed,2),
            "model_name":manifest["model_name"],"index_backend":"faiss" if index is not None else "numpy_exact",
            "retrieval_method":"hybrid_rrf_dense_bm25" if hybrid else "dense_cosine_baseline",
            "min_similarity":min_similarity}


def _read_vectors(artifact_dir, manifest):
    return np.load(artifact_dir / "embedding_vectors.npy", mmap_mode="r")


PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>PLC Semantic Search</title>
<style>body{font:16px system-ui,sans-serif;max-width:1050px;margin:36px auto;padding:0 18px;color:#17212b;background:#f5f7fa}h1{margin-bottom:4px}.muted{color:#596775}form{display:flex;gap:10px;margin:22px 0}input,select,button{font:inherit;padding:10px;border:1px solid #b8c3ce;border-radius:7px}input{flex:1}button{background:#174a7e;color:white;border:0;cursor:pointer}.card{background:white;border:1px solid #dce3ea;border-radius:9px;margin:12px 0;padding:16px}.meta{font-size:13px;color:#526170;margin-bottom:9px}.score{float:right;font-weight:600;color:#174a7e}pre{white-space:pre-wrap;overflow-wrap:anywhere;margin:0;font:14px/1.5 ui-monospace,monospace}.empty{padding:24px;background:white;border-radius:8px}</style></head>
<body><h1>PLC Semantic Search</h1><div class="muted">Search PLC code, comments and engineering documentation. Only high-confidence matches are shown.</div>
<form id="form"><input id="query" placeholder="e.g. What stops the transfer pump on high tank level?" required><select id="topk"><option>5</option><option>3</option><option>10</option><option>20</option></select><button>Search</button></form><div id="status" class="muted"></div><main id="results"></main>
<script>const f=document.querySelector('#form'),s=document.querySelector('#status'),r=document.querySelector('#results');f.addEventListener('submit',async e=>{e.preventDefault();s.textContent='Searching…';r.innerHTML='';try{let a=await fetch('/api/search',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({query:document.querySelector('#query').value,top_k:Number(document.querySelector('#topk').value)})});let d=await a.json();s.textContent=`${d.results.length} high-confidence results · cosine ≥ ${d.min_similarity} · ${d.latency_ms} ms · ${d.index_backend} · ${d.model_name}`;if(!d.results.length){r.innerHTML='<div class="empty">No high-confidence matches. Try a more specific query.</div>';return}r.innerHTML=d.results.map(x=>`<article class="card"><span class="score">cosine ${x.similarity.toFixed(3)} · fused ${Number(x.hybrid_score||0).toFixed(4)}</span><div class="meta">${x.source_type} · ${x.source_file||''} · ${x.chunk_id}${x.source_refs&&x.source_refs.length>1?` · also appears in ${x.source_refs.length} sources`:''}</div><pre>${escapeHtml(x.content||'')}</pre></article>`).join('')}catch(err){s.textContent='Search failed: '+err}});function escapeHtml(x){return String(x).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]))}</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    model = None

    def do_GET(self):
        if urlparse(self.path).path not in ("/", "/index.html"):
            self.send_error(404)
            return
        body = PAGE.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        if urlparse(self.path).path != "/api/search":
            self.send_error(404)
            return
        try:
            payload = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
            result = search(payload.get("query", ""), payload.get("top_k", 5), model=self.model,
                            min_similarity=payload.get("min_similarity", 0.63))
            body = json.dumps(result, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
        except Exception as exc:
            body = json.dumps({"error": str(exc)}).encode("utf-8")
            self.send_response(500)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *args):
        print("[semantic-search] " + fmt % args)


def main(host="127.0.0.1", port=8002):
    from sentence_transformers import SentenceTransformer
    manifest, _, _, _, _ = load_artifacts()
    Handler.model = SentenceTransformer(manifest["model_name"], local_files_only=True)
    server = ThreadingHTTPServer((host, port), Handler)
    print(f"PLC Semantic Search running at http://{host}:{port}")
    print("Stop with Ctrl+C")
    server.serve_forever()


if __name__ == "__main__":
    main()
