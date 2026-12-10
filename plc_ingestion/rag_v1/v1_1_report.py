"""Assemble the Week 13 V1.1 comparison, holdout and pipeline report."""
from __future__ import annotations
import json
import os
from collections import Counter
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
RAG=ROOT/'plc_ingestion'/'rag_v1'

def load(path): return json.loads(path.read_text(encoding='utf-8'))
def rows(path): return [json.loads(line) for line in path.open(encoding='utf-8') if line.strip()]

def main():
    baseline=load(RAG/'reports'/'v1_baseline_retrieval_evaluation.json')['summary']
    current=load(RAG/'reports'/'retrieval_evaluation.json')['summary']
    holdout=load(RAG/'reports'/'holdout_evaluation.json')['summary']
    workflow=load(RAG/'reports'/'workflow_checks.json')
    manifest=load(RAG/'index'/'index_manifest.json')
    metadata=rows(RAG/'index'/'embedding_metadata.jsonl')
    source_counts=Counter(row.get('source_type','unknown') for row in metadata)
    fields=('precision_at_5','recall_at_5','mrr','hit_rate_at_5','mean_latency_ms')
    comparison={key:{'v1_baseline':baseline.get(key),'v1_1':current.get(key),
                     'absolute_change':round(current.get(key,0)-baseline.get(key,0),6)} for key in fields}
    env=ROOT/'.env'; env_value=bool(os.getenv('OPENAI_API_KEY'))
    if env.exists():
        env_value=env_value or any(line.startswith('OPENAI_API_KEY=') and bool(line.split('=',1)[1].strip())
                                    for line in env.read_text(encoding='utf-8').splitlines())
    live_check_path=RAG/'reports'/'live_generation_check.json'
    live_check=json.loads(live_check_path.read_text(encoding='utf-8')) if live_check_path.exists() else None
    if live_check and live_check.get('successful_answer_previously_verified'):
        generation_limit=(f"A cited live answer was generated previously through OpenRouter ({live_check.get('previous_successful_model')}); "
            f"the latest request returned HTTP {live_check.get('http_status')}, and answer factual quality has not been independently graded.")
    elif live_check and live_check.get('answer_generated'):
        generation_limit='A live cited answer was generated through OpenRouter; answer factual quality has not been independently graded.'
    else:
        generation_limit='Live answer generation needs API access/credits; no successful answer was generated.'
    report={
        'deliverable':'PLC RAG Pipeline V1.1',
        'reused_components':{'week10_embedding_model':manifest['model_name'],
            'week10_vectors_retained':manifest['reused_base_vector_count'],
            'retriever':'app/plc_semantic_search.py dense cosine + BM25 reciprocal-rank fusion',
            'week9_engineering_entity_and_relationship_outputs':True,
            'week8_parser_and_knowledge_graph_outputs_modified':False},
        'index':{'vectors':manifest['vector_count'],'source_type_counts':dict(source_counts),
            'max_model_sequence_tokens':manifest['max_model_tokens'],
            'maximum_content_tokens':max((row.get('model_token_count',0) for row in metadata),default=0),
            'chunks_over_model_token_limit':manifest['chunks_over_model_token_limit'],
            'source_chunks_split_for_token_limit':manifest.get('source_chunks_split_for_token_limit',0),
            'new_chunks_on_last_ingestion':manifest['new_chunks_this_run'],
            'repeat_ingestion_duplicate_prevention':'verified; second ingestion added zero chunks'},
        'baseline_vs_v1_1':{'same_36_question_set':True,'metrics':comparison,
            'baseline_vectors':baseline.get('index_vector_count'),'v1_1_vectors':current.get('index_vector_count')},
        'independent_holdout':holdout,
        'requested_workflow_checks':workflow['summary'],
        'answer_generation':{'provider':'OpenAI Responses API','api_key_configured':env_value,
            'live_api_test':live_check or ('not run; no API key is configured' if not env_value else 'not run; no live API request was made'),
            'offline_tests':'mocked response, invalid citation rejection, insufficient evidence, and missing-key behavior passed'},
        'technical_reference_audit':[
            {'file':'codesys_ton.md','result':'Checked against CODESYS Standard Library 3.5.22.0 online TON page.'},
            {'file':'plcopen_iec61131_3.md','result':'Checked against PLCopen IEC 61131-3 edition 4.0 (2025) overview.'},
            {'file':'siemens_s7_1200_timers.md','result':'Checked against official Siemens indexed text for document 36932465, 04/2012, A5E02486680-06; direct PDF fetch returned 403.'}],
        'limitations':['The 36-question development benchmark is small and authored against this repository.','The independent holdout contains 18 authored questions and is not an external domain benchmark.',generation_limit,'Exact NumPy retrieval latency varies by query and machine; measured holdout mean and development mean are reported separately.','A PDF extraction cannot OCR scanned/image-only manuals.']}
    out=RAG/'reports'/'v1_1_comparison_report.json'
    out.write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print(out)
    print(json.dumps({'index_vectors':manifest['vector_count'],'maximum_content_tokens':report['index']['maximum_content_tokens'],
        'chunks_over_model_token_limit':manifest['chunks_over_model_token_limit'],
        'comparison':comparison,'holdout':holdout,'workflow':workflow['summary']},indent=2))

if __name__=='__main__': main()
