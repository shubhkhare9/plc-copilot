"""One-time independent 18-question holdout evaluation for RAG V1.1."""
from __future__ import annotations
import json
from collections import Counter
from pathlib import Path
from statistics import mean
from sentence_transformers import SentenceTransformer
from .evaluate import read_jsonl
from .pipeline import retrieve, INDEX

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'plc_ingestion'/'rag_v1'/'evaluation'
REPORT=ROOT/'plc_ingestion'/'rag_v1'/'reports'/'holdout_evaluation.json'
K=5
# Authored after tuning on evaluation/evaluation_questions.jsonl. These questions
# are not used by the retriever or by its parameter-selection process.
CASES=[
('PLC code understanding','Which function block type is stored in ACTUATOR_UD\'s func_block variable?', [('Source/PLC_Programs/ACTUATOR_UD.ST','func_block : ACTUATOR_UD_Block')]),
('PLC code understanding','Which standard functions does ACOSH call?', [('Source/PLC_Programs/ACOSH.ST','LN (standard_function'),('Source/PLC_Programs/ACOSH.ST','SQRT (standard_function')]),
('PLC code understanding','Which two conversion functions does UDINT_TO_TIME2 apply to its input?', [('Source/PLC_Programs/ACTUATOR_COIL.ST','UDINT_TO_TIME2 := DINT_TO_TIME(UDINT_TO_DINT(IN))')]),
('Variable identification','What type is the T_PLC_MS output of T_PLC_MS_block?', [('Source/PLC_Programs/ACTUATOR_COIL.ST','T_PLC_MS : UDINT [VAR_OUTPUT]')]),
('Variable identification','What is the declared type of ACOSH input X?', [('Source/PLC_Programs/ACOSH.ST','X : REAL [VAR_INPUT]')]),
('Variable identification','What type is SELF_ACT_TIME in ACTUATOR_COIL_Block?', [('Source/PLC_Programs/ACTUATOR_COIL.ST','SELF_ACT_TIME : TIME [VAR_INPUT]')]),
('Timers and function blocks','What preset is assigned to the CSV parser watchdog TON?', [('Source/PLC_Programs/CSV_PARSER_FILE.ST','"instance":"watchdog","type":"TON","preset":"T#1ms"')]),
('Timers and function blocks','In SW_RECONFIG_Block, what input and preset are used by timer T1?', [('Source/PLC_Programs/SW_RECONFIG.ST','"instance":"T1","type":"TON","preset":"TD","input":"IN"')]),
('Timers and function blocks','What timer output information does the CODESYS TON block expose besides Q?', [('plc_ingestion/rag_v1/data/external/codesys_ton.md','ET reports elapsed time since the rising edge')]),
('PLC documentation','Which IEC 61131 part covers program entry, testing, monitoring and operating-system behavior?', [('plc_ingestion/rag_v1/data/external/plcopen_iec61131_3.md','program entry, testing, monitoring, and operating-system topics are specified in Part 1')]),
('PLC documentation','What do IEC 61131-3 configuration elements support installing?', [('plc_ingestion/rag_v1/data/external/plcopen_iec61131_3.md','configuration elements that support installing controller programs')]),
('PLC documentation','What communication capability does the PLCopen IEC overview say the standard facilitates?', [('plc_ingestion/rag_v1/data/external/plcopen_iec61131_3.md','facilitate communication with other automated-system components')]),
('Industrial sensors and instrumentation','Where is the TT301 temperature sensor located?', [('examples/week9/docs/instrument_index.md','TT301: product temperature sensor, pasteurizer inlet')]),
('Industrial sensors and instrumentation','What kind of sensor is PT202 and which equipment is it on?', [('examples/week9/docs/instrument_index.md','PT202: discharge pressure sensor on P101')]),
('Industrial sensors and instrumentation','What condition lets conveyor CV201 keep running?', [('examples/week9/docs/equipment/conveyor_notes.txt','runs while the guard is closed')]),
('Multi-source engineering questions','What does CODESYS TON use PT for, and what preset is used by the CSV parser watchdog?', [('plc_ingestion/rag_v1/data/external/codesys_ton.md','`PT` is TIME'),('Source/PLC_Programs/CSV_PARSER_FILE.ST','"instance":"watchdog","type":"TON","preset":"T#1ms"')]),
('Multi-source engineering questions','How does Siemens calculate timer elapsed time, and what does CODESYS ET report?', [('plc_ingestion/rag_v1/data/external/siemens_s7_1200_timers.md','start value is subtracted from the current internal timer'),('plc_ingestion/rag_v1/data/external/codesys_ton.md','ET reports elapsed time since the rising edge')]),
('Multi-source engineering questions','How does PLCopen classify ST, and which function block type does the CSV parser instantiate?', [('plc_ingestion/rag_v1/data/external/plcopen_iec61131_3.md','Structured Text (ST) as textual languages'),('Source/PLC_Programs/CSV_PARSER_FILE.ST','func_block : CSV_PARSER_FILE [VAR]')]),
]

def resolve_cases(chunks):
    rows=[]
    for i,(category,question,evidence) in enumerate(CASES,1):
        ids=set()
        for source,phrase in evidence:
            matches=[row for row in chunks if source.casefold() in row.get('source_file','').casefold()
                     and phrase.casefold() in row.get('content','').casefold()]
            if not matches: raise ValueError(f'Holdout evidence missing for Q{i}: {source} / {phrase}')
            ids.update(row['chunk_id'] for row in matches)
        rows.append({'question_id':f'RAGV1-HO-{i:02d}','question':question,'category':category,
                     'evidence':[{'source_file':source,'phrase':phrase} for source,phrase in evidence],
                     'relevant_chunk_ids':sorted(ids)})
    (OUT/'holdout_questions.jsonl').write_text(''.join(json.dumps(row,ensure_ascii=False)+'\n' for row in rows),encoding='utf-8')
    return rows

def evaluate():
    chunks=read_jsonl(INDEX/'plc_chunks.jsonl'); cases=resolve_cases(chunks)
    model=SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2',local_files_only=True)
    results=[]
    for case in cases:
        result=retrieve(case['question'],top_k=K,model=model)
        found=result['results']; retrieved=[row['chunk_id'] for row in found]
        relevant=set(case['relevant_chunk_ids']); ranks=[i for i,cid in enumerate(retrieved,1) if cid in relevant]
        results.append({'question_id':case['question_id'],'question':case['question'],'category':case['category'],
            'relevant_chunk_ids':sorted(relevant),'retrieved_chunk_ids':retrieved,
            'precision_at_5':len(ranks)/K,'recall_at_5':len(ranks)/len(relevant) if relevant else 0.0,
            'reciprocal_rank':1/ranks[0] if ranks else 0.0,'hit_rate_at_5':int(bool(ranks)),
            'latency_ms':result['latency_ms'],'top_results':[{'chunk_id':r['chunk_id'],
                'source_file':r.get('source_file'),'source_type':r.get('source_type'),
                'program_name':r.get('program_name'),'section_name':r.get('section_name'),
                'source_url':r.get('source_url'),'similarity':r.get('similarity'),
                'relevant':r['chunk_id'] in relevant} for r in found]})
    summary={'dataset_size':len(cases),'evaluated_questions':len(results),'k':K,
        'precision_at_5':mean(r['precision_at_5'] for r in results),
        'recall_at_5':mean(r['recall_at_5'] for r in results),
        'mrr':mean(r['reciprocal_rank'] for r in results),
        'hit_rate_at_5':mean(r['hit_rate_at_5'] for r in results),
        'mean_latency_ms':mean(r['latency_ms'] for r in results),
        'categories':dict(Counter(r['category'] for r in results)),
        'index_vector_count':json.loads((INDEX/'index_manifest.json').read_text())['vector_count'],
        'method':'Independent question set authored after tuning; all expected evidence phrases were checked against current indexed source text before retrieval. Results were not used to tune ranking.'}
    output={'summary':summary,'results':results}
    (OUT/'holdout_results.jsonl').write_text(''.join(json.dumps(row,ensure_ascii=False)+'\n' for row in results),encoding='utf-8')
    REPORT.write_text(json.dumps(output,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print(json.dumps(summary,indent=2)); print('report:',REPORT)
    return output

if __name__=='__main__': evaluate()
