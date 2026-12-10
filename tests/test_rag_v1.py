import json
import os
import re
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError
import numpy as np

from plc_ingestion.rag_v1 import loaders, pipeline


class LoaderTests(unittest.TestCase):
    def test_markdown_frontmatter_and_heading_metadata(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'doc.md'
            p.write_text('---\ntitle: Manual\nsource_url: https://example.org/a\nsource_type: external_documentation\n---\n# Timer\n\nTON delays output.\n',encoding='utf-8')
            row=loaders.load_document(p,Path(td))[0]
            self.assertEqual(row['document_title'],'Manual'); self.assertEqual(row['source_url'],'https://example.org/a')
            self.assertEqual(row['section_name'],'Timer'); self.assertEqual(row['source_type'],'external_documentation')

    def test_st_keeps_if_block_together_and_tags_program(self):
        code='PROGRAM Pump\nVAR\n  Start : BOOL;\n  Run : BOOL;\nEND_VAR\nIF Start THEN\n Run := TRUE;\nELSE\n Run := FALSE;\nEND_IF;\nEND_PROGRAM\n'
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'pump.st'; p.write_text(code)
            rows=loaders.load_document(p,Path(td))
        self.assertTrue(any('IF Start THEN' in r['content'] and 'END_IF;' in r['content'] for r in rows))
        self.assertTrue(all(r['program_name']=='Pump' for r in rows))

    def test_csv_retains_header_and_quoted_values(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'tags.csv'; p.write_text('tag,description\nP1,"Pump, transfer"\n')
            rows=loaders.load_document(p,Path(td))
        self.assertIn('"Pump, transfer"',rows[0]['content']); self.assertIn('tag,description',rows[0]['content'])

    def test_jsonl_parser_projects_pou_summary(self):
        record={'schema_version':'plc-parsed/2.0','record_id':'r1','source':'unit','format':'st_program','language':'ST','status':'ok','origin':{'file':'code/pump.st'},'pous':[{'name':'Pump','kind':'PROGRAM','signature':'PROGRAM Pump','variables':[{'name':'Run','type':'BOOL','section':'VAR'}],'calls':[],'data_flow':{'writes':['Run']},'patterns':{},'lines':{'start':1,'end':3}}]}
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'plc_parsed_v2.jsonl'; p.write_text(json.dumps(record)+'\n')
            rows=loaders.load_document(p,Path(td))
        self.assertEqual(rows[0]['source_type'],'parser_v2_summary'); self.assertEqual(rows[0]['source_file'],'code/pump.st')
        self.assertEqual(rows[0]['program_name'],'Pump')
        flow=next(row for row in rows if 'writes: Run' in row['content'])
        self.assertIn('Data flow:',flow['content'])

    def test_json_keeps_nested_record_whole(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'record.json'; payload={'root':{'values':list(range(1000))}}; p.write_text(json.dumps(payload))
            rows=loaders.load_document(p,Path(td))
        self.assertEqual(len(rows),1); self.assertTrue(rows[0]['oversized'])
        self.assertEqual(json.loads(rows[0]['content']),payload)

    def test_load_paths_skips_acquisition_report(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / 'acquisition_report.json').write_text(json.dumps({'results': []}))
            self.assertEqual(loaders.load_paths([root], root), [])

    def test_pdf_loader_extracts_page_number(self):
        class FakePage:
            def extract_text(self): return '# Timer\nTON output Q is set after preset.\n'
        class FakeReader:
            def __init__(self,path): self.pages=[FakePage()]
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'manual.pdf'; p.touch()
            with patch.dict('sys.modules',{'pypdf':type('mod',(),{'PdfReader':FakeReader})}):
                rows=loaders.load_document(p,Path(td))
        self.assertEqual(rows[0]['page_number'],1); self.assertEqual(rows[0]['section_name'],'Timer')

    def test_pdf_loader_extracts_numbered_section_heading(self):
        class FakePage:
            def extract_text(self):
                return '3 Context\nMODBUS is a messaging protocol.\n4.1 Protocol description\nThe protocol defines a PDU.\n'
        class FakeReader:
            def __init__(self, path): self.pages = [FakePage()]
        with tempfile.TemporaryDirectory() as td:
            source = Path(td) / 'manual.pdf'
            source.touch()
            with patch.dict('sys.modules', {'pypdf': type('mod', (), {'PdfReader': FakeReader})}):
                rows = loaders.load_document(source, Path(td))
        self.assertEqual([row['section_name'] for row in rows], ['3 Context', '4.1 Protocol description'])
        self.assertTrue(all(row['page_number'] == 1 for row in rows))

    def test_pdf_page_cleaner_drops_repeated_header_and_page_footer(self):
        source = (
            "MODBUS Application Protocol Specification V1.1b3\n"
            "April 26, 2012 http://www.modbus.org 3/50\n"
            "8.3.3 Order of network evaluation ........................ 240\n"
            "This is a preview - click here to buy the full publication\n"
            "– 2 – IEC 61131 -3:2025 © IEC 2025\n"
            "3 Context\nThe MODBUS protocol supports communication.\n"
        )
        cleaned = loaders._clean_pdf_page(source, "MODBUS Application Protocol Specification")
        self.assertNotIn("April 26, 2012", cleaned)
        self.assertNotIn("http://www.modbus.org", cleaned)
        self.assertNotIn("network evaluation", cleaned)
        self.assertNotIn("click here to buy", cleaned)
        self.assertNotIn("© IEC 2025", cleaned)
        self.assertIn("3 Context", cleaned)
        self.assertIn("The MODBUS protocol supports communication.", cleaned)

    def test_pdf_loader_carries_section_heading_across_pages(self):
        class FakePage:
            def __init__(self, text): self.text = text
            def extract_text(self): return self.text
        class FakeReader:
            def __init__(self, path):
                self.pages = [FakePage("4.1 Protocol description\nFirst page text."),
                              FakePage("Continuation of the same section.")]
        with tempfile.TemporaryDirectory() as td:
            source = Path(td) / 'manual.pdf'
            source.touch()
            with patch.dict('sys.modules', {'pypdf': type('mod', (), {'PdfReader': FakeReader})}):
                rows = loaders.load_document(source, Path(td))
        self.assertEqual([row['section_name'] for row in rows],
                         ['4.1 Protocol description', '4.1 Protocol description'])
        self.assertEqual([row['page_number'] for row in rows], [1, 2])

    def test_html_loader_preserves_sections_code_tables_and_catalog_metadata(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            source = root / 'codesys-ton.html'
            source.write_text(
                '<html><body><nav class="navigation"><div>Skip this nested navigation</div></nav>'
                '<main><h1>TON Function Block</h1><p>TON delays the output.</p>'
                '<pre>Timer(IN := Start, PT := T#5s);</pre>'
                '<table><tr><th>Input</th><th>Type</th></tr>'
                '<tr><td>IN</td><td>BOOL</td></tr></table></main></body></html>',
                encoding='utf-8',
            )
            (root / 'codesys-ton.metadata.json').write_text(json.dumps({
                'document_name': 'CODESYS TON Reference',
                'publisher': 'CODESYS Development GmbH',
                'vendor': 'CODESYS',
                'source_version': '3.5.22.0',
                'source_url': 'https://content.helpme-codesys.com/en/libs/Standard/3.5.22.0/Timer/TON.html',
                'function_block': 'TON',
                'source_authority': 'official_vendor_documentation',
            }), encoding='utf-8')
            rows = loaders.load_document(source, root)
            loaded_directory = loaders.load_paths([root], root)

        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row['document_title'], 'CODESYS TON Reference')
        self.assertEqual(row['section_name'], 'TON Function Block')
        self.assertEqual(row['vendor'], 'CODESYS')
        self.assertEqual(row['function_block'], 'TON')
        self.assertEqual(row['source_version'], '3.5.22.0')
        self.assertIn('Timer(IN := Start, PT := T#5s);', row['content'])
        self.assertIn('| Input | Type |', row['content'])
        self.assertNotIn('Skip this nested navigation', row['content'])
        self.assertEqual(len(loaded_directory), 1)

    def test_token_chunking_preserves_every_character_and_respects_limit(self):
        class WordTokenizer:
            def __call__(self,text,add_special_tokens=False,return_offsets_mapping=False,truncation=False):
                offsets=[(m.start(),m.end()) for m in re.finditer(r'\S+',text)]
                return {'offset_mapping':offsets}
            def tokenize(self,text): return re.findall(r'\S+',text)
        source='PROGRAM Pump\nVAR\n'+''.join(f'  Motor_{i} : BOOL;\n' for i in range(40))+'END_VAR\n'
        row={'chunk_id':'chunk:parent','content':source,'source_file':'pump.st','program_name':'Pump','source_refs':[{'source_file':'pump.st'}]}
        chunks=loaders.split_to_token_limit(row,WordTokenizer(),12)
        self.assertGreater(len(chunks),1)
        self.assertEqual(''.join(chunk['content'] for chunk in chunks),source)
        self.assertTrue(all(len(chunk['content'].split())<=12 for chunk in chunks))
        self.assertTrue(all(chunk['source_refs']==row['source_refs'] for chunk in chunks))
        self.assertIn('Motor_39', ''.join(chunk['content'] for chunk in chunks))

    def test_plc_identifier_extraction(self):
        from app import plc_semantic_search
        self.assertEqual(set(plc_semantic_search._identifiers('Run_Timer Motor_1 TON FIT101')),
                         {'run_timer','motor_1','ton','fit101'})

    def test_token_count_ignores_backend_padding(self):
        class Encoding:
            ids=[1,2,3,0,0]; attention_mask=[1,1,1,0,0]; offsets=[(0,1),(2,3),(4,5),(0,0),(0,0)]
        class Backend:
            def encode(self,text,add_special_tokens=False): return Encoding()
        class Tokenizer: backend_tokenizer=Backend()
        self.assertEqual(loaders.count_tokens(Tokenizer(),'a b c'),3)

    def test_exact_identifier_and_program_metadata_ranking(self):
        from app import plc_semantic_search
        class QueryModel:
            def encode(self,*args,**kwargs): return np.asarray([[0.0,1.0]],dtype=np.float32)
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            metadata=[
                {'chunk_id':'chunk:generic','source_file':'Other.st','source_type':'plc_code','program_name':'Other'},
                {'chunk_id':'chunk:exact','source_file':'Motor_Control.st','source_type':'plc_code','program_name':'Motor_Control'}]
            chunks=[{'chunk_id':'chunk:generic','content':'General motor state description.'},
                    {'chunk_id':'chunk:exact','content':'PROGRAM Motor_Control\nRun_Timer : TON;'}]
            (root/'index_manifest.json').write_text(json.dumps({'backend':'numpy_exact','model_name':'test',
                'chunk_file':'chunks.jsonl','vector_count':2}))
            (root/'embedding_metadata.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in metadata))
            (root/'chunks.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in chunks))
            np.save(root/'embedding_vectors.npy',np.asarray([[0,1],[1,0]],dtype=np.float32))
            result=plc_semantic_search.search('What is Run_Timer?',top_k=1,artifact_dir=root,
                model=QueryModel(),force_numpy=True,program_name='Motor_Control')
        self.assertEqual(result['results'][0]['chunk_id'],'chunk:exact')

    def test_independent_dense_and_bm25_retrieval_share_chunk_ids(self):
        from app import plc_semantic_search
        class QueryModel:
            def encode(self,*args,**kwargs): return np.asarray([[1.0,0.0]],dtype=np.float32)
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            metadata=[
                {'chunk_id':'chunk:timer','source_file':'Pump.st','source_type':'plc_code'},
                {'chunk_id':'chunk:other','source_file':'Other.st','source_type':'plc_code'}]
            chunks=[
                {'chunk_id':'chunk:timer','content':'Run_Timer TON controls P101.'},
                {'chunk_id':'chunk:other','content':'Motor_2 is controlled by a selector.'}]
            (root/'index_manifest.json').write_text(json.dumps({'backend':'numpy_exact','model_name':'test',
                'chunk_file':'chunks.jsonl','vector_count':2}))
            (root/'embedding_metadata.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in metadata))
            (root/'chunks.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in chunks))
            np.save(root/'embedding_vectors.npy',np.asarray([[1,0],[0,1]],dtype=np.float32))
            result=plc_semantic_search.retrieve_components('Run_Timer P101',top_k=2,
                artifact_dir=root,model=QueryModel())
        self.assertEqual(result['dense']['results'][0]['chunk_id'],'chunk:timer')
        self.assertEqual(result['bm25']['results'][0]['chunk_id'],'chunk:timer')
        self.assertEqual(result['bm25']['results'][0]['exact_identifier_matches'],['p101','run_timer'])
        self.assertIn('bm25_score',result['bm25']['results'][0])


class PipelineTests(unittest.TestCase):
    def test_local_env_last_duplicate_value_wins(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            (root/'.env').write_text('OPENAI_API_KEY=first-key\nOPENAI_API_KEY=last-key\n')
            with patch.object(pipeline,'ROOT',root), patch.dict(os.environ,{},clear=True):
                pipeline.load_local_env()
                self.assertEqual(os.environ['OPENAI_API_KEY'],'last-key')

    def test_local_provider_config_overrides_stale_shell_key(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            (root/'.env').write_text('OPENAI_API_KEY=fresh-router-key\nOPENAI_BASE_URL=https://openrouter.ai/api/v1\n')
            with patch.object(pipeline,'ROOT',root), patch.dict(os.environ,{'OPENAI_API_KEY':'stale-openai-key'},clear=True):
                pipeline.load_local_env()
                self.assertEqual(os.environ['OPENAI_API_KEY'],'fresh-router-key')
                self.assertEqual(os.environ['OPENAI_BASE_URL'],'https://openrouter.ai/api/v1')

    def test_no_key_keeps_retrieval_available(self):
        with patch.dict(os.environ,{'LLM_PROVIDER':'openai','OPENAI_API_KEY':''}), patch.object(pipeline,'load_local_env'):
            result=pipeline.generate_answer('question',[{'content':'evidence','chunk_id':'c1'}])
        self.assertEqual(result['status'],'not_configured'); self.assertIsNone(result['answer'])

    def test_ollama_citation_fallback_only_attaches_matching_sources(self):
        citations=[{'id':'S1'},{'id':'S2'}]
        answer=pipeline._attach_missing_citations(
            'TON delays output after preset time. Unrelated claim about packaging.',
            ['TON timer output delay after preset time.', 'Motor contactor feedback.'], citations)
        self.assertIn('[S1]',answer)
        self.assertNotIn('[S2]',answer)
        self.assertNotIn('packaging. [S1]',answer)

    def test_generation_sends_grounded_context_and_returns_citations(self):
        class Response:
            def __enter__(self): return self
            def __exit__(self,*args): return False
            def read(self): return json.dumps({'id':'resp-test','output':[{'type':'message','content':[{'type':'output_text','text':'TON delays Q. [S1]'}]}]}).encode()
        captured={}
        def fake_urlopen(request,timeout,context=None):
            captured['request']=request; captured['body']=json.loads(request.data); captured['timeout']=timeout; return Response()
        with patch.object(pipeline,'urlopen',fake_urlopen):
            result=pipeline.generate_answer(
                "How does a TON timer’s IN input affect Q and ET when the input goes high and then low?",
                [{'content':'source passage','chunk_id':'c1','source_file':'timer.md'}],
                api_key='test-key',model_name='test-model')
        self.assertEqual(result['status'],'generated'); self.assertIn('[S1]',result['answer'])
        self.assertIn('Sources:',result['answer']); self.assertIn('timer.md',result['answer'])
        self.assertEqual(result['citations'][0]['chunk_id'],'c1'); self.assertIn('source passage',captured['body']['input'])
        self.assertIn("Q remains FALSE (it never becomes TRUE) and ET resets to T#0s", captured['body']['instructions'])
        self.assertIn("Q becomes FALSE and ET resets to T#0s", captured['body']['instructions'])
        self.assertIn("TONR", captured['body']['instructions'])
        self.assertEqual(captured['body']['max_output_tokens'],4096)
        self.assertEqual(captured['timeout'],120)

    def test_generation_extracts_router_top_level_output_text(self):
        class Response:
            def __enter__(self): return self
            def __exit__(self,*args): return False
            def read(self): return json.dumps({'id':'resp-router','model':'router/model',
                'status':'completed','output_text':'The condition sets the motor. [S1]'}).encode()
        with patch.object(pipeline,'urlopen',lambda request,timeout,context=None:Response()):
            result=pipeline.generate_answer('When does it run?',[{'content':'condition evidence','chunk_id':'c1'}],
                                            api_key='test-key',model_name='openrouter/free')
        self.assertEqual(result['status'],'generated')
        self.assertEqual(result['model'],'router/model')
        self.assertIn('[S1]',result['answer'])

    def test_tonr_prompt_requires_accumulation_until_r_reset(self):
        class Response:
            def __enter__(self): return self
            def __exit__(self,*args): return False
            def read(self): return json.dumps({
                'id':'resp-tonr',
                'output':[{'type':'message','content':[{'type':'output_text',
                    'text':'TONR accumulates elapsed time until R resets it. [S1]'}]}],
            }).encode()
        captured={}
        def fake_urlopen(request,timeout,context=None):
            captured['body']=json.loads(request.data)
            return Response()
        with patch.object(pipeline,'urlopen',fake_urlopen):
            result=pipeline.generate_answer(
                "How does the TONR timer retain elapsed time across periods?",
                [{'content':'TONR accumulates elapsed time across multiple timing periods until its R input resets it.',
                  'chunk_id':'tonr-1','source_file':'siemens_timers.md'}],
                api_key='test-key',model_name='test-model')
        self.assertEqual(result['status'],'generated')
        self.assertIn("multiple timing periods",captured['body']['instructions'])
        self.assertIn("Do not say that IN going FALSE clears TONR",captured['body']['instructions'])

    def test_source_reference_footer_groups_same_document_chunks(self):
        lines=pipeline._source_reference_lines([
            {'id':'S1','source_file':'timer.md','source_url':'https://example.test/timer'},
            {'id':'S2','source_file':'timer.md','source_url':'https://example.test/timer'},
            {'id':'S3','source_file':'motor.md','source_url':'https://example.test/motor'},
        ],{'S1','S2','S3'})
        self.assertEqual(len(lines),2)
        self.assertTrue(lines[0].startswith('[S1, S2] timer.md'))

    def test_openrouter_request_can_disable_reasoning(self):
        class Response:
            def __enter__(self): return self
            def __exit__(self,*args): return False
            def read(self): return json.dumps({'id':'resp-router','model':'google/gemma-4-31b-it:free',
                'status':'completed','output':[{'type':'message','content':[{'type':'output_text',
                'text':'Evidence supports this. [S1]'}]}]}).encode()
        captured={}
        def fake_urlopen(request,timeout,context=None):
            captured['body']=json.loads(request.data)
            return Response()
        with patch.object(pipeline,'load_local_env'), patch.object(pipeline,'urlopen',fake_urlopen), \
             patch.dict(os.environ,{'OPENAI_BASE_URL':'https://openrouter.ai/api/v1',
                                    'OPENAI_REASONING_EFFORT':'none'},clear=True):
            result=pipeline.generate_answer('Question?',[{'content':'evidence','chunk_id':'c1'}],
                                            api_key='test-key',model_name='google/gemma-4-31b-it:free')
        self.assertEqual(result['status'],'generated')
        self.assertEqual(captured['body']['reasoning'],{'effort':'none'})

    def test_generation_extracts_chat_completion_fallback(self):
        class Response:
            def __enter__(self): return self
            def __exit__(self,*args): return False
            def read(self): return json.dumps({'id':'resp-chat','choices':[{'message':{
                'content':'Evidence supports this answer. [S1]'}}]}).encode()
        with patch.object(pipeline,'urlopen',lambda request,timeout,context=None:Response()):
            result=pipeline.generate_answer('Question?',[{'content':'evidence','chunk_id':'c1'}],api_key='test-key')
        self.assertEqual(result['status'],'generated')
        self.assertIn('[S1]',result['answer'])

    def test_incomplete_reasoning_response_explains_missing_final_answer(self):
        class Response:
            def __enter__(self): return self
            def __exit__(self,*args): return False
            def read(self): return json.dumps({'id':'resp-incomplete','status':'incomplete',
                'incomplete_details':{'reason':'max_output_tokens'},'output':[{'type':'reasoning'}]}).encode()
        with patch.object(pipeline,'urlopen',lambda request,timeout,context=None:Response()):
            result=pipeline.generate_answer('Question?',[{'content':'evidence','chunk_id':'c1'}],api_key='test-key')
        self.assertEqual(result['status'],'empty_response')
        self.assertIn('max_output_tokens',result['message'])

    def test_generation_withholds_uncited_factual_response(self):
        class Response:
            def __enter__(self): return self
            def __exit__(self,*args): return False
            def read(self): return json.dumps({'id':'resp-test','output':[{'type':'message','content':[{'type':'output_text','text':'TON is a timer.'}]}]}).encode()
        with patch.object(pipeline,'urlopen',lambda request,timeout,context=None:Response()):
            result=pipeline.generate_answer('What is TON?',[{'content':'source passage','chunk_id':'c1','source_file':'timer.md'}],api_key='test-key')
        self.assertEqual(result['status'],'citation_validation_failed')
        self.assertIsNone(result['answer'])

    def test_generation_accepts_explicit_insufficient_evidence(self):
        class Response:
            def __enter__(self): return self
            def __exit__(self,*args): return False
            def read(self): return json.dumps({'id':'resp-test','output':[{'type':'message','content':[{'type':'output_text','text':'The retrieved evidence is insufficient to determine this. [S1]'}]}]}).encode()
        with patch.object(pipeline,'urlopen',lambda request,timeout,context=None:Response()):
            result=pipeline.generate_answer('What is TON?',[{'content':'partial source','chunk_id':'c1','source_file':'timer.md'}],api_key='test-key')
        self.assertEqual(result['status'],'insufficient_evidence')

    def test_http_429_exposes_safe_provider_diagnostics(self):
        body=json.dumps({'error':{'message':'You exceeded your current quota.','type':'insufficient_quota',
                                  'code':'insufficient_quota'}}).encode()
        error=HTTPError('https://api.openai.com/v1/responses',429,'Too Many Requests',
                        {'x-request-id':'req-test'},BytesIO(body))
        with patch.object(pipeline,'urlopen',side_effect=error), patch.object(pipeline.time,'sleep'):
            result=pipeline.generate_answer('Question?',[{'content':'private evidence','chunk_id':'c1'}],
                                            api_key='test-key')
        self.assertEqual(result['status'],'api_error')
        self.assertEqual(result['http_status'],429)
        self.assertEqual(result['error_code'],'insufficient_quota')
        self.assertEqual(result['request_id'],'req-test')
        self.assertIn('OpenRouter API returned HTTP 429',result['message'])
        self.assertIn('current quota',result['message'])
        self.assertNotIn('test-key',json.dumps(result))

    def test_transient_429_retries_then_returns_answer(self):
        error_body=json.dumps({'error':{'message':'Rate limit exceeded.','type':'rate_limit_error',
                                        'code':'rate_limit_exceeded'}}).encode()
        error=HTTPError('https://openrouter.ai/api/v1/responses',429,'Too Many Requests',
                        {'Retry-After':'0'},BytesIO(error_body))
        class Response:
            def __enter__(self): return self
            def __exit__(self,*args): return False
            def read(self):
                return json.dumps({'id':'resp-after-retry','output_text':'Evidence supports it. [S1]'}).encode()
        with patch.object(pipeline,'load_local_env'), \
             patch.object(pipeline,'urlopen',side_effect=[error,Response()]) as request, \
             patch.object(pipeline.time,'sleep') as sleep, \
             patch.dict(os.environ,{'OPENAI_RETRY_ATTEMPTS':'2'},clear=True):
            result=pipeline.generate_answer('Question?',[{'content':'evidence','chunk_id':'c1'}],
                                            api_key='test-key')
        self.assertEqual(result['status'],'generated')
        self.assertEqual(request.call_count,2)
        sleep.assert_called_once_with(0.0)

    def test_generation_timeout_returns_retryable_diagnostic(self):
        with patch.object(pipeline,'load_local_env'), patch.object(pipeline,'urlopen',side_effect=TimeoutError('read timed out')), \
             patch.object(pipeline.time,'sleep'):
            result=pipeline.generate_answer('Question?',[{'content':'evidence','chunk_id':'c1'}],
                api_key='test-key',timeout=9)
        self.assertEqual(result['status'],'api_error')
        self.assertTrue(result['timed_out'])
        self.assertEqual(result['timeout_seconds'],9)
        self.assertIn('within 9 seconds',result['message'])


if __name__=='__main__': unittest.main()
