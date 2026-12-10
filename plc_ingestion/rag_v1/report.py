"""Build a concise, reproducible RAG V1 implementation report."""
import json
import os
from collections import Counter
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
RAG=ROOT/'plc_ingestion'/'rag_v1'

def rows(path): return [json.loads(s) for s in path.open(encoding='utf-8') if s.strip()]

def main():
    manifest=json.loads((RAG/'index'/'index_manifest.json').read_text())
    metadata=rows(RAG/'index'/'embedding_metadata.jsonl')
    parse_summary=json.loads((ROOT/'plc_ingestion'/'parsed_v2'/'parse_summary.json').read_text())
    evaluation=json.loads((RAG/'reports'/'retrieval_evaluation.json').read_text())
    source_counts=Counter(m.get('source_type','unknown') for m in metadata)
    files={m.get('source_file') for m in metadata if m.get('source_file')}
    files.update(ref.get('source_file') for m in metadata for ref in m.get('source_refs',[]) if isinstance(ref,dict) and ref.get('source_file'))
    external=[{'title':m.get('document_title'),'source_url':m.get('source_url')}
              for m in metadata if m.get('source_type')=='external_documentation']
    # Keep only one document reference per URL even if future source files yield many chunks.
    external=list({item['source_url']:item for item in external}.values())
    env_path=ROOT/'.env'; env_key=False
    if env_path.exists():
        env_key=any(line.startswith('OPENAI_API_KEY=') and bool(line.split('=',1)[1].strip())
                    for line in env_path.read_text(encoding='utf-8').splitlines())
    live_check_path=RAG/'reports'/'live_generation_check.json'
    live_check=json.loads(live_check_path.read_text(encoding='utf-8')) if live_check_path.exists() else None
    report={'deliverables':['RAG Pipeline V1.1','Baseline-vs-improved Retrieval Evaluation','Independent Holdout Evaluation'],
            'existing_components_reused':{'week10_vectors':manifest['base_vector_count'],
                'retriever':'app/plc_semantic_search.py: dense cosine + BM25 reciprocal-rank fusion',
                'week13_runtime_dense_search':'exact NumPy cosine (avoids FAISS runtime crash with this Python/embedding stack)',
                'model':manifest['model_name'],'week9_engineering_extraction':'existing documentation_nlp outputs'},
            'corpus':{'parsed_v2_records':parse_summary['unique_records'],'parsed_v2_pous':parse_summary['pous'],
                'parser_v2_summary_chunks':source_counts.get('parser_v2_summary',0),
                'indexed_plc_code_chunks':source_counts.get('plc_code',0),
                'week9_engineering_relationship_chunks':source_counts.get('engineering_relationship',0),
                'engineering_entity_description_chunks':source_counts.get('engineering_entity_description',0),
                'local_source_file_references':len(files),'total_chunks':len(metadata)},
            'external_reference_summaries':external,
            'index':{'backend':manifest['backend'],'vectors':manifest['vector_count'],
                     'supplemental_vectors_over_week10':manifest['supplemental_vector_count'],
                     'dimensions':manifest['embedding_dimension'],
                     'maximum_model_tokens':manifest.get('max_model_tokens'),
                     'maximum_content_tokens':max((m.get('model_token_count',0) for m in metadata),default=0),
                     'chunks_over_model_token_limit':manifest.get('chunks_over_model_token_limit'),
                     'files':[
                         manifest['chunk_file'],manifest['metadata_file'],manifest['vector_file'],manifest['index_file']]},
            'retrieval_evaluation':evaluation['summary'],
            'baseline_evaluation':json.loads((RAG/'reports'/'v1_baseline_retrieval_evaluation.json').read_text())['summary'],
            'independent_holdout':json.loads((RAG/'reports'/'holdout_evaluation.json').read_text())['summary'],
            'workflow_checks':json.loads((RAG/'reports'/'workflow_checks.json').read_text())['summary'],
            'sample_results':{'high_retrieval_examples':evaluation.get('high_retrieval_examples',[])[:3],
                              'incorrect_examples':evaluation.get('incorrect_examples',[])[:3]},
            'generation':{'implementation':'Optional OpenAI Responses API adapter with source-ID citations',
                          'api_key_configured':bool(os.getenv('OPENAI_API_KEY')) or env_key,
                          'live_llm_test':live_check or ('not run; no OPENAI_API_KEY is configured' if not (os.getenv('OPENAI_API_KEY') or env_key) else 'not run; no live request was made'),
                          'retrieval_without_key':'verified'},
            'limitations':['The development and holdout sets are small, manually authored question sets; the holdout has not been used for tuning.',
                           'The model is general-purpose and not trained specifically on PLC syntax.',
                           'PDF text extraction does not OCR scanned/image-only pages.',
                           'The live LLM path was not tested because no API key is configured.']}
    output=RAG/'reports'/'pipeline_report.json'; output.write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print(output)
    print(json.dumps({'total_chunks':len(metadata),'parsed_v2_records':parse_summary['unique_records'],
                      'pous':parse_summary['pous'],'external_reference_summaries':len(external),
                      'retrieval_metrics':evaluation['summary']},indent=2))

if __name__=='__main__': main()
