"""Build a 36-question manually specified benchmark and measure retrieval quality."""
from __future__ import annotations
import json
from collections import Counter
from pathlib import Path
from statistics import mean

ROOT=Path(__file__).resolve().parents[2]
INDEX=ROOT/'plc_ingestion'/'rag_v1'/'index'
OUT=ROOT/'plc_ingestion'/'rag_v1'/'evaluation'
REPORT=ROOT/'plc_ingestion'/'rag_v1'/'reports'/'retrieval_evaluation.json'
K=5

# Human-written question/evidence expectations. Evidence matches are resolved once
# against the actual corpus and persisted as chunk IDs in the benchmark JSONL.
CASES=[
('PLC code understanding','When does Motor_Control assign TRUE to Motor_1?', [('examples/Motor_Control.st','IF Start_Button AND NOT Emergency_Stop')]),
('PLC code understanding','Which branch assigns FALSE to the motor command?', [('examples/Motor_Control.st','Motor_1 := FALSE')]),
('PLC code understanding','What input and preset are passed to Run_Timer?', [('examples/Motor_Control.st','Run_Timer(IN := Motor_1, PT := T#10s)')]),
('PLC code understanding','Which timer output is copied to Motor_Running?', [('examples/Motor_Control.st','Motor_Running := Run_Timer.Q')]),
('PLC code understanding','What conditions must hold for the start branch to set Motor_1?', [('examples/Motor_Control.st','Start_Button AND NOT Emergency_Stop AND NOT Stop_Button')]),
('PLC code understanding','Which variables are declared in the Motor_Control program?', [('examples/Motor_Control.st','Start_Button    : BOOL')]),
('Variable identification','What is the declared type of Run_Timer?', [('examples/Motor_Control.st','Run_Timer       : TON')]),
('Variable identification','What does FIT101 measure and what engineering range is listed?', [('examples/week9/docs/instrument_index.md','FIT101: transfer line flow transmitter, engineering range 0-50 L/min')]),
('Variable identification','What equipment does LIT101 measure?', [('examples/week9/docs/process/tank_level_control.md','LIT101 measures TK101')]),
('Variable identification','What is the high pressure alarm setting for PT202?', [('examples/week9/docs/instrument_index.md','high pressure alarm setpoint 6.5 bar')]),
('Variable identification','What is TT301 normal operating temperature range?', [('examples/week9/docs/instrument_index.md','normal operating range 72-75 degC')]),
('Variable identification','What type is Motor_Running declared as?', [('examples/Motor_Control.st','Motor_Running   : BOOL')]),
('Timer and function block retrieval','What does a rising edge at CODESYS TON IN do?', [('plc_ingestion/rag_v1/data/external/codesys_ton.md','A rising edge at IN starts the delay counter')]),
('Timer and function block retrieval','When does the CODESYS TON block set Q to TRUE?', [('plc_ingestion/rag_v1/data/external/codesys_ton.md','Q becomes TRUE when IN is TRUE and the preset delay has elapsed')]),
('Timer and function block retrieval','What does ET represent on the CODESYS TON block?', [('plc_ingestion/rag_v1/data/external/codesys_ton.md','ET reports elapsed time from that rising edge')]),
('Timer and function block retrieval','Which timer instruction produces a pulse with preset width in the Siemens manual?', [('plc_ingestion/rag_v1/data/external/siemens_s7_1200_timers.md','TP as a pulse timer')]),
('Timer and function block retrieval','How does Siemens describe TONR elapsed-time behavior?', [('plc_ingestion/rag_v1/data/external/siemens_s7_1200_timers.md','accumulating elapsed time over multiple timing periods until its R input resets it')]),
('Timer and function block retrieval','Which timer inputs and outputs appear in the Siemens SCL interface?', [('plc_ingestion/rag_v1/data/external/siemens_s7_1200_timers.md','IN and PT inputs and Q and ET outputs')]),
('PLC documentation','Which textual languages are listed for IEC 61131-3?', [('plc_ingestion/rag_v1/data/external/plcopen_iec61131_3.md','Instruction List (IL) and Structured Text (ST) as textual languages')]),
('PLC documentation','Which graphical IEC 61131-3 languages are listed by PLCopen?', [('plc_ingestion/rag_v1/data/external/plcopen_iec61131_3.md','Ladder Diagram (LD) and Function Block Diagram (FBD) as graphical languages')]),
('PLC documentation','What is SFC used for in the PLCopen overview?', [('plc_ingestion/rag_v1/data/external/plcopen_iec61131_3.md','Sequential Function Chart (SFC) as an additional graphical and equivalent textual structuring notation')]),
('PLC documentation','Which IEC edition does the PLCopen overview identify?', [('plc_ingestion/rag_v1/data/external/plcopen_iec61131_3.md','edition 4.0 (2025)')]),
('PLC documentation','How does the Siemens manual distinguish TOF from a simple on-delay?', [('plc_ingestion/rag_v1/data/external/siemens_s7_1200_timers.md','TOF as an off-delay timer')]),
('PLC documentation','What does the Siemens manual say about timer data storage?', [('plc_ingestion/rag_v1/data/external/siemens_s7_1200_timers.md','timer data as stored in a timer structure')]),
('Industrial instrumentation and tags','What happens when Jam_Sensor is active on conveyor CV201?', [('examples/week9/docs/equipment/conveyor_notes.txt','If Jam_Sensor is active, CV201 enters Fault')]),
('Industrial instrumentation and tags','What must an operator do after a conveyor jam before restart?', [('examples/week9/docs/equipment/conveyor_notes.txt','operator must Reset before restart')]),
('Industrial instrumentation and tags','What belt speed setpoint is given for CV201?', [('examples/week9/docs/equipment/conveyor_notes.txt','belt speed setpoint is 1.2 m/s')]),
('Industrial instrumentation and tags','Which valve does P101 control?', [('examples/week9/docs/process/tank_level_control.md','P101 controls XV101')]),
('Industrial instrumentation and tags','At what tank level does the PLC open and close XV101?', [('examples/week9/docs/process/tank_level_control.md','opens XV101 when level is below 25 percent and closes XV101 at or above 80 percent')]),
('Industrial instrumentation and tags','What is the high-high threshold response for tank TK101?', [('examples/week9/docs/process/tank_level_control.md','high-high level threshold is 92 percent')]),
('Questions requiring multiple sources','In Motor_Control, what signal and preset feed the timer, and what does CODESYS say makes its Q output true?', [('examples/Motor_Control.st','Run_Timer(IN := Motor_1, PT := T#10s)'),('plc_ingestion/rag_v1/data/external/codesys_ton.md','Q becomes TRUE when IN is TRUE and the preset delay has elapsed')]),
('Questions requiring multiple sources','How is Motor_Running connected to the timer output, and what does CODESYS call that output?', [('examples/Motor_Control.st','Motor_Running := Run_Timer.Q'),('plc_ingestion/rag_v1/data/external/codesys_ton.md','`Q` and `ET` are outputs')]),
('Questions requiring multiple sources','What does FIT101 measure in the comment and what range is in the instrument index?', [('examples/week9/Motor_Control.st','FIT101 measures transfer flow'),('examples/week9/docs/instrument_index.md','FIT101: transfer line flow transmitter, engineering range 0-50 L/min')]),
('Questions requiring multiple sources','Which tank does LIT101 measure and what is the transmitter range?', [('examples/week9/docs/process/tank_level_control.md','LIT101 measures TK101'),('examples/week9/docs/instrument_index.md','LIT101: TK101 level transmitter, engineering range 0-100 percent')]),
('Questions requiring multiple sources','Which language is Motor_Control written in, and where does PLCopen classify ST?', [('examples/Motor_Control.st','PROGRAM Motor_Control'),('plc_ingestion/rag_v1/data/external/plcopen_iec61131_3.md','Structured Text (ST) as textual languages')]),
('Questions requiring multiple sources','What pressure tag and alarm limit are listed, and which valve is controlled by P101?', [('examples/week9/docs/instrument_index.md','PT202: discharge pressure sensor on P101'),('examples/week9/docs/instrument_index.md','high pressure alarm setpoint 6.5 bar'),('examples/week9/docs/process/tank_level_control.md','P101 controls XV101')]),
]

def read_jsonl(path):
    return [json.loads(s) for s in path.open(encoding='utf-8') if s.strip()]

def file_refs(row):
    return [row.get('source_file','')]+[ref.get('source_file','') for ref in row.get('source_refs',[]) if isinstance(ref,dict)]

def build_dataset():
    chunks=read_jsonl(INDEX/'plc_chunks.jsonl'); cases=[]
    for number,(category,question,evidence_specs) in enumerate(CASES,1):
        ids=set(); matched_sources=[]
        for source,phrase in evidence_specs:
            matches=[r for r in chunks if any(source.casefold() in f.casefold() for f in file_refs(r)) and phrase.casefold() in r.get('content','').casefold()]
            if not matches: raise ValueError(f'No labeled evidence for Q{number}: {source} / {phrase}')
            ids.update(r['chunk_id'] for r in matches); matched_sources.extend(source for _ in matches)
        cases.append({'question_id':f'RAGV1-{number:02d}','question':question,'category':category,
                      'expected_relevant_source':sorted(set(matched_sources)),
                      'expected_relevant_chunk_ids':sorted(ids),
                      'relevance_evidence':[{'source_file':f,'phrase':p} for f,p in evidence_specs]})
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'evaluation_questions.jsonl').open('w',encoding='utf-8') as f:
        for row in cases:f.write(json.dumps(row,ensure_ascii=False)+'\n')
    return cases

def evaluate():
    from sentence_transformers import SentenceTransformer
    from .pipeline import retrieve
    cases=build_dataset(); model=SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2',local_files_only=True)
    rows=[]
    for case in cases:
        result=retrieve(case['question'],top_k=K,model=model)
        retrieved=[r['chunk_id'] for r in result['results']]; relevant=set(case['expected_relevant_chunk_ids'])
        ranks=[i for i,cid in enumerate(retrieved,1) if cid in relevant]
        hits=len(ranks)
        rows.append({'question_id':case['question_id'],'question':case['question'],'category':case['category'],
                     'relevant_chunk_ids':sorted(relevant),'retrieved_chunk_ids':retrieved,
                     'precision_at_5':hits/K,'recall_at_5':hits/len(relevant) if relevant else 0.0,
                     'reciprocal_rank':1/ranks[0] if ranks else 0.0,'hit_rate_at_5':int(bool(ranks)),
                     'latency_ms':result['latency_ms'],
                     'top_results':[{'chunk_id':r['chunk_id'],'source_file':r.get('source_file'),
                                     'source_url':r.get('source_url'),'similarity':r['similarity'],
                                     'relevant':r['chunk_id'] in relevant} for r in result['results']]})
    summary={'dataset_size':len(cases),'evaluated_questions':len(rows),'k':K,
             'precision_at_5':mean(r['precision_at_5'] for r in rows),
             'recall_at_5':mean(r['recall_at_5'] for r in rows),
             'mrr':mean(r['reciprocal_rank'] for r in rows),
             'hit_rate_at_5':mean(r['hit_rate_at_5'] for r in rows),
             'mean_latency_ms':mean(r['latency_ms'] for r in rows),
             'categories':dict(Counter(c['category'] for c in cases)),
             'index_vector_count':json.loads((INDEX/'index_manifest.json').read_text())['vector_count'],
             'model':'sentence-transformers/all-MiniLM-L6-v2','retrieval':'dense cosine + BM25 reciprocal-rank fusion',
             'judgment_method':'Manually specified source/phrase evidence for each question; chunk IDs resolved from the actual corpus and stored in evaluation_questions.jsonl. Multi-source cases require all listed evidence sources; Recall denominator is the number of relevant unique chunk IDs.',
             'limitations':['Small single-project benchmark; labels reflect authored questions, not a blind reviewer study.','Retrieved chunks may contain evidence in duplicated source_refs; metrics count unique indexed chunk IDs.','No LLM answer quality metrics are claimed; answer generation is a separate optional layer.']}
    OUT.mkdir(parents=True,exist_ok=True); REPORT.parent.mkdir(parents=True,exist_ok=True)
    with (OUT/'evaluation_results.jsonl').open('w',encoding='utf-8') as f:
        for row in rows:f.write(json.dumps(row,ensure_ascii=False)+'\n')
    report={'summary':summary,'sample_queries':rows[:6],
            'incorrect_examples':[r for r in rows if not r['hit_rate_at_5']][:5],
            'high_retrieval_examples':[r for r in rows if r['hit_rate_at_5']][:5]}
    REPORT.write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print(json.dumps(summary,indent=2)); print('report:',REPORT)
    return report

if __name__=='__main__': evaluate()
