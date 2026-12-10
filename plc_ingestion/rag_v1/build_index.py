"""Create/update the Week 13 index while reusing Week 10's saved vectors."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
WEEK10 = ROOT / "plc_ingestion" / "semantic_search"
OUT = ROOT / "plc_ingestion" / "rag_v1" / "index"
DEFAULT_SOURCES = [ROOT / "plc_ingestion" / "parsed_v2" / "plc_parsed_v2.jsonl",
                   ROOT / "plc_ingestion" / "documentation_nlp" / "engineering_relationships.jsonl",
                   ROOT / "plc_ingestion" / "rag_v1" / "data" / "external",
                   ROOT / "plc_ingestion" / "rag_v1" / "data" / "acquired"]
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def read_jsonl(path):
    if not path.exists(): return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as f:
        for row in rows: f.write(json.dumps(row, ensure_ascii=False) + "\n")


def initialize_from_week10():
    chunks = read_jsonl(WEEK10 / "plc_chunks.jsonl")
    metadata = read_jsonl(WEEK10 / "embedding_metadata.jsonl")
    vectors = np.load(WEEK10 / "embedding_vectors.npy").astype(np.float32)
    for row in metadata:
        row.setdefault("document_title", Path(row.get("source_file") or "PLC source").stem.replace("_", " "))
        row.setdefault("program_name", row.get("pou_name"))
        row.setdefault("section_name", None); row.setdefault("page_number", None)
        row.setdefault("source_url", None)
    return chunks, metadata, vectors


def build_index(sources, reset=False):
    OUT.mkdir(parents=True, exist_ok=True)
    manifest_path = OUT / "index_manifest.json"
    if manifest_path.exists() and not reset:
        old_chunks = read_jsonl(OUT / "plc_chunks.jsonl")
        old_metadata = read_jsonl(OUT / "embedding_metadata.jsonl")
        old_vectors = np.load(OUT / "embedding_vectors.npy").astype(np.float32)
    else:
        old_chunks, old_metadata, old_vectors = initialize_from_week10()
    if len(old_chunks) != len(old_metadata) or len(old_metadata) != len(old_vectors):
        raise ValueError("Existing chunk, metadata and vector rows are not aligned")
    old_vector_by_id = {row["chunk_id"]: old_vectors[i] for i,row in enumerate(old_metadata)}
    records = {}
    for meta,chunk in zip(old_metadata,old_chunks):
        records[meta["chunk_id"]] = {**meta, **chunk}
    if __package__:
        from .loaders import load_paths
    else:
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from loaders import load_paths
    candidates = load_paths(sources, root=ROOT)
    # Sources explicitly processed by this run are authoritative: remove stale
    # chunks from those same source/type pairs before adding their current form.
    refreshed_pairs={(row.get("source_type"),row.get("source_file")) for row in candidates}
    records={cid:row for cid,row in records.items()
             if (row.get("source_type"),row.get("source_file")) not in refreshed_pairs
             and row.get("source_file") != "plc_ingestion/rag_v1/data/acquired/acquisition_report.json"}
    for row in candidates:
        existing=records.get(row["chunk_id"],{})
        records[row["chunk_id"]]={**existing,**row}

    # A vector made from truncated text is not reusable. Split only those rows,
    # retain all other saved vectors, and embed only newly created child chunks.
    from sentence_transformers import SentenceTransformer
    if __package__:
        from .loaders import count_tokens, split_to_token_limit
    else:
        from loaders import count_tokens, split_to_token_limit
    model = SentenceTransformer(MODEL_NAME, local_files_only=True)
    # SentenceTransformers configures its fast tokenizer for padded/truncated
    # batches. Use a detached tokenizer for full-length measurement/splitting.
    from tokenizers import Tokenizer
    measuring_tokenizer=Tokenizer.from_str(model.tokenizer.backend_tokenizer.to_str())
    measuring_tokenizer.no_truncation(); measuring_tokenizer.no_padding()
    token_limit=int(model.max_seq_length)-2
    fitted={}; repaired=0
    for row in records.values():
        count=count_tokens(measuring_tokenizer,row.get("content", ""))
        if count > token_limit:
            repaired += 1
            pieces=split_to_token_limit(row,measuring_tokenizer,token_limit)
        else:
            pieces=[{**row,"model_token_count":count,"exceeds_model_token_limit":False}]
        for piece in pieces:
            existing=fitted.get(piece["chunk_id"],{})
            fitted[piece["chunk_id"]]={**existing,**piece}

    new_chunks=[row for cid,row in fitted.items() if cid not in old_vector_by_id]
    new_vectors={}
    if new_chunks:
        encoded=model.encode([row["content"] for row in new_chunks],batch_size=32,
                             show_progress_bar=True,convert_to_numpy=True,
                             normalize_embeddings=True).astype(np.float32)
        new_vectors={row["chunk_id"]:encoded[i] for i,row in enumerate(new_chunks)}
    chunk_by_id={cid:row for cid,row in fitted.items()}
    ordered_chunks=list(chunk_by_id.values())
    metadata=[]; vector_rows=[]
    for i,row in enumerate(ordered_chunks):
        metadata.append({k:v for k,v in row.items() if k != "content"} |
                        {"model_name":MODEL_NAME,"vector_id":i})
        vector_rows.append(old_vector_by_id.get(row["chunk_id"],new_vectors.get(row["chunk_id"])))
    if any(vector is None for vector in vector_rows):
        raise ValueError("A fitted chunk is missing its embedding vector")
    vectors=np.asarray(vector_rows,dtype=np.float32)
    chunks=ordered_chunks
    write_jsonl(OUT / "plc_chunks.jsonl", chunks)
    write_jsonl(OUT / "embedding_metadata.jsonl", metadata)
    np.save(OUT / "embedding_vectors.npy", vectors)
    try:
        import faiss
        index = faiss.IndexFlatIP(vectors.shape[1]); index.add(np.ascontiguousarray(vectors))
        faiss.write_index(index, str(OUT / "plc_chunks.faiss")); backend = "faiss"
    except ImportError:
        backend = "numpy_exact"
    digest = hashlib.sha256("\n".join(m["chunk_id"] for m in metadata).encode()).hexdigest()
    original_base_count=json.loads((WEEK10/"index_manifest.json").read_text())["vector_count"]
    week10_ids={row["chunk_id"] for row in read_jsonl(WEEK10/"embedding_metadata.jsonl")}
    reused_base_vectors=sum(cid in old_vector_by_id and cid in week10_ids for cid in chunk_by_id)
    manifest = {"schema_version":"plc-rag-index/1.0","model_name":MODEL_NAME,
                "embedding_dimension":int(vectors.shape[1]),"vector_count":len(metadata),
                "base_vector_count":original_base_count,"reused_base_vector_count":reused_base_vectors,
                "supplemental_vector_count":len(metadata)-reused_base_vectors,
                "max_model_tokens":int(model.max_seq_length) if model else 256,
                "chunks_over_model_token_limit":sum(bool(m.get("exceeds_model_token_limit")) for m in metadata),
                "source_chunks_split_for_token_limit":repaired,
                "new_split_chunks_embedded_this_run":sum(bool(row.get("split_from_chunk_id")) for row in new_chunks),
                "corpus_fingerprint":digest,"backend":backend,"similarity":"cosine via normalized vectors",
                "base_index":"plc_ingestion/semantic_search (Week 10; reused vectors)",
                "chunk_file":"plc_chunks.jsonl","metadata_file":"embedding_metadata.jsonl",
                "vector_file":"embedding_vectors.npy","index_file":"plc_chunks.faiss" if backend == "faiss" else None,
                "new_chunks_this_run":len(new_chunks),"sources_processed":[str(p) for p in sources]}
    manifest_path.write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"manifest":manifest,"source_types":__import__('collections').Counter(m.get('source_type') for m in metadata)},indent=2,default=dict))
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", nargs="*", type=Path, help="Files/folders to add; defaults to curated official docs")
    parser.add_argument("--reset", action="store_true", help="Reinitialize from Week 10 artifacts before adding sources")
    args = parser.parse_args()
    sources = args.sources or DEFAULT_SOURCES
    build_index(sources, args.reset)


if __name__ == "__main__": main()
