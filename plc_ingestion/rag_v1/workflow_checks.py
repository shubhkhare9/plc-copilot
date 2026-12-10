"""Run the eight Week 13 V1.1 end-to-end questions against current evidence."""
from __future__ import annotations
import json
from pathlib import Path
from sentence_transformers import SentenceTransformer
from .pipeline import answer_question, INDEX
from .evaluate import read_jsonl

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'plc_ingestion'/'rag_v1'/'reports'/'workflow_checks.json'
CASES=[
 ('What is Run_Timer?', [('examples/Motor_Control.st','Run_Timer       : TON')]),
 ('What condition must be satisfied for Motor_1 to start?', [('examples/Motor_Control.st','IF Start_Button AND NOT Emergency_Stop AND NOT Stop_Button THEN')]),
 ('What is the preset time of Run_Timer?', [('examples/Motor_Control.st','Run_Timer(IN := Motor_1, PT := T#10s)')]),
 ('What does the TON function block do?', [('plc_ingestion/rag_v1/data/external/codesys_ton.md','implements a turn-on delay')]),
 ('What is FIT101?', [('examples/week9/docs/instrument_index.md','FIT101: transfer line flow transmitter, engineering range 0-50 L/min')]),
 ('What is the maximum motor current threshold in the conveyor notes?', [('examples/week9/docs/equipment/conveyor_notes.txt','Maximum motor current threshold is 8.0 A')]),
 ('Which PLC program uses Motor_Running?', [('examples/Motor_Control.st','PROGRAM Motor_Control'),('examples/Motor_Control.st','Motor_Running   : BOOL')]),
 ('What is the relationship between Motor_1 and Motor_Running?', [('examples/Motor_Control.st','Run_Timer(IN := Motor_1, PT := T#10s)'),('examples/Motor_Control.st','Motor_Running := Run_Timer.Q')]),
]

def run():
    chunks=read_jsonl(INDEX/'plc_chunks.jsonl')
    model=SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2',local_files_only=True)
    report={'questions':[],'summary':{}}
    for number,(question,evidence_specs) in enumerate(CASES,1):
        expected=[]
        for source,phrase in evidence_specs:
            found=[row for row in chunks if source.casefold() in row.get('source_file','').casefold()
                   and phrase.casefold() in row.get('content','').casefold()]
            if not found: raise ValueError(f'Workflow check {number} has no source evidence: {source} / {phrase}')
            expected.extend(row['chunk_id'] for row in found)
        expected=set(expected)
        result=answer_question(question,top_k=5,model=model,generate=True)
        rows=result['retrieval']['results']
        retrieved={row['chunk_id'] for row in rows}
        hits=expected & retrieved
        report['questions'].append({
            'question_id':f'V11-CHECK-{number:02d}','question':question,
            'expected_evidence':[{'source_file':source,'phrase':phrase} for source,phrase in evidence_specs],
            'expected_relevant_chunk_ids':sorted(expected),'retrieved_relevant_chunk_ids':sorted(hits),
            'evidence_hit':bool(hits),'all_evidence_sources_retrieved':all(
                any(source.casefold() in row.get('source_file','').casefold() and phrase.casefold() in row.get('content','').casefold()
                    for row in rows) for source,phrase in evidence_specs),
            'latency_ms':result['retrieval']['latency_ms'],'generation_status':result['generation']['status'],
            'answer':result['generation'].get('answer'),'citations':result['generation'].get('citations',[]),
            'retrieved':[{'chunk_id':row['chunk_id'],'source_file':row.get('source_file'),
                          'source_type':row.get('source_type'),'program_name':row.get('program_name'),
                          'section_name':row.get('section_name'),'source_url':row.get('source_url'),
                          'similarity':row.get('similarity'),'content':row.get('content')}
                         for row in rows]})
    report['summary']={'question_count':len(report['questions']),
        'evidence_hit_rate':sum(row['evidence_hit'] for row in report['questions'])/len(report['questions']),
        'all_evidence_sources_rate':sum(row['all_evidence_sources_retrieved'] for row in report['questions'])/len(report['questions']),
        'generation_statuses':{status:sum(row['generation_status']==status for row in report['questions'])
                               for status in sorted({row['generation_status'] for row in report['questions']})}}
    OUT.write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print(json.dumps(report['summary'],indent=2)); print('report:',OUT)
    return report

if __name__=='__main__': run()
