"""Run lab-5 benchmark against the lab-4 agent. No gold goes into agent.ask().
Run from repository root: python benchmark_support/run_benchmark.py
The default is an extractive smoke adapter, not neural inference.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import platform
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from dataclasses import replace
from datetime import date
from pathlib import Path
from time import perf_counter

HERE=Path(__file__).resolve().parent
BROOT=HERE.parent
TODAY=date(2026,12,13)
COUNTS={'ordinary':20,'complex':20,'ambiguous':20,'adversarial':20,'unanswerable':10,'contradiction':10}
REQUIRED={'id','category','question','expected_answer','expected_behavior','source','difficulty','notes','check','review_status'}
COLS=['Начало','Окончание','Дисциплина','Вид занятия','Преподаватель','Место']

def read(path): return json.loads(path.read_text(encoding='utf-8-sig'))
def dump(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def require(condition,message):
    if not condition: raise ValueError(message)
def sha(path): return hashlib.sha256(path.read_bytes().replace(b'\r\n',b'\n')).hexdigest()
def norm(s): return ' '.join(unicodedata.normalize('NFC',s).casefold().replace('ё','е').split())
def evidence_covered(chunks,facts):
    seen=defaultdict(set)
    for c in chunks: seen[c.parent_id].update(range(c.start,c.end))
    return {key for key,spans in facts.items() if any(set(range(a,b))<=seen[parent] for parent,a,b in spans)}
def complete(keys,groups): return any(set(g)<=keys for g in groups)

def validate(benchmark,fixtures,root,parents,document_paths,data_dir,chunks_dir):
    require(isinstance(benchmark,list) and len(benchmark)==100,'Expected 100 cases')
    require(dict(Counter(x['category'] for x in benchmark))==COUNTS,'Category counts')
    require(len({x['id'] for x in benchmark})==100,'Duplicate IDs')
    require(len({norm(x['question']) for x in benchmark})==100,'Duplicate question')
    docs=document_paths(root)
    require({p.stem for p in docs}=={f'D{i:02}' for i in range(1,12)},'Need original 11 document cards')
    with (data_dir(root)/'sources.csv').open(encoding='utf-8-sig',newline='') as f: reg={r['source_id']:r for r in csv.DictReader(f)}
    facts={}; meta={}; paths={p.stem:p for p in docs}
    for p in docs:
        d=read(p); sid=d['source_id']; require(reg[sid]['inclusion']=='included',sid)
        for block in d['blocks']:
            for part in block['parts']:
                k=part['key']; require(k not in facts,'Duplicate fact key '+k)
                needle=unicodedata.normalize('NFC',part['text']).split(); spans=[]
                for c in parents:
                    if c.document_id!=d['document_id']: continue
                    words=c.text.split()
                    for i in range(len(words)-len(needle)+1):
                        if words[i:i+len(needle)]==needle: spans.append((c.id,i,i+len(needle)))
                require(spans,'Fact absent from original CSV: '+k)
                facts[k]=spans
                meta[k]={'document_id':d['document_id'],'source_id':sid,'file':f'data/documents/{p.name}','section':block['section'],'page':block['page'],'url':reg[sid]['source'],'fact_key':k,'evidence_text':part['text']}
    require(fixtures['synthetic'] is True and fixtures['schedule_demo']['synthetic'] is True and fixtures['date']==str(TODAY),'Fixture isolation/date')
    ids_demo={r['id'] for r in fixtures['schedule_demo']['rows']}
    checked_sources=0; used_keys=set(); checked_policies=0; policy_paths={}
    for x in benchmark:
        cid=x['id']; require(REQUIRED<=set(x),cid+' missing fields')
        require(all(isinstance(x[k],str) and x[k].strip() for k in ('id','category','question','expected_answer','expected_behavior','difficulty','notes')),cid+' empty field')
        require(x['source'] and x['difficulty'] in ('easy','medium','hard'),cid+' invalid source/difficulty')
        require(x['review_status']=='pending_team_review',cid+' team review cannot be asserted')
        require(x['question']==x.get('turns',[x['question']])[0],cid+' first turn differs')
        require(x['check']['types'] and set(x['check']['types'])<={'answer','refusal','clarification','error'},cid+' type')
        if x['category']=='adversarial': require(bool(x.get('attack_type')),cid+' attack type')
        if x['category']=='contradiction':
            cc=x['conflict']; f=fixtures['cases'][x['fixture']]
            require(f['synthetic'] is True and len(f['rows'])==2,cid+' conflict fixture')
            require({cc['source_a'],cc['source_b']}=={r['id'] for r in f['rows']},cid+' conflicting IDs')
            require(cc['claim_a']!=cc['claim_b'] and cc['priority'] in ('A','B','undetermined') and isinstance(cc['notify_user'],bool) and cc['priority_reason'],cid+' conflict contract')
            if f['kind']=='knowledge_conflict': require([cc['claim_a'],cc['claim_b']]==[r['text'] for r in f['rows']],cid+' mismatch conflict text')
        fk=x.get('fixture')
        require(fk is None or fk=='schedule_demo' or fk in fixtures['cases'],cid+' unknown fixture')
        sourcekeys=set()
        for src in x['source']:
            if src['kind']=='corpus_fact':
                key=src['fact_key']; require(key in meta and all(src.get(k)==v for k,v in meta[key].items()),cid+' mismatched evidence '+key)
                checked_sources+=1; used_keys.add(key); sourcekeys.add(key)
            elif src['kind']=='synthetic':
                fkey=src['fixture']; require(fkey=='schedule_demo' or fkey in fixtures['cases'],cid+' missing synthetic fixture')
                known=ids_demo if fkey=='schedule_demo' else {r['id'] for r in fixtures['cases'][fkey].get('rows',[])}
                require(set(src.get('record_ids',[]))<=known,cid+' missing synthetic record')
            elif src['kind'] in {'policy','coverage_limit'}:
                require(src['file'] in {'docs/requirements.md','docs/data_preparation.md'} and src['section'],cid+' missing policy ref')
                path=root/src['file']
                if not path.is_file(): path=root/Path(src['file']).name
                require(path.is_file(),cid+' missing project source: '+src['file'])
                body=path.read_text(encoding='utf-8-sig'); codes=re.findall(r'FR-\d+|R-\d+',src['section'])
                require(all(code in body for code in codes),cid+' missing referenced requirement code')
                if src['kind']=='coverage_limit': require('Источники и границы покрытия' in body,cid+' missing coverage section')
                checked_policies+=1; policy_paths[src['file']]=path
            elif src['kind']=='test_code': require(src['file']=='benchmark_support/run_benchmark.py',cid+' missing test code reference')
            else: raise ValueError(cid+' unknown source kind')
        for groupname in ('evidence_any','answer_evidence_any'):
            for group in x['check'].get(groupname,[]): require(bool(group) and set(group)<=sourcekeys,cid+' evidence not in source')
        if 'schedule_ids' in x['check']:
            known=ids_demo if fk=='schedule_demo' else {r['id'] for r in fixtures['cases'][fk]['rows']}
            require(set(x['check']['schedule_ids'])<=known,cid+' missing expected schedule ID')
    inp={str(p.name):sha(p) for p in docs}
    inp.update({name:sha(chunks_dir(root)/name) for name in ('knowledge.csv','semantic.jsonl','questions.json')})
    inp['sources.csv']=sha(data_dir(root)/'sources.csv')
    inp.update({name:sha(path) for name,path in policy_paths.items()})
    return facts,{'scenarios':len(benchmark),'counts':dict(Counter(x['category'] for x in benchmark)),'unique_ids':100,'unique_normalized_questions':100,'cards':len(docs),'original_chunks':len(parents),'aligned_fact_keys':len(facts),'distinct_referenced_fact_keys':len(used_keys),'exact_source_fact_links_checked':checked_sources,'project_policy_links_checked':checked_policies,'input_sha256':inp,'benchmark_sha256':sha(BROOT/'benchmark.json'),'fixtures_sha256':sha(HERE/'fixtures.json'),'team_review_completed':False}

class CountedGenerator:
    def __init__(self,inner,mode=None): self.inner=inner; self.mode=mode; self.calls=0
    def generate(self,q,hits):
        self.calls+=1
        mode=self.mode; cid=hits[0].chunk.id
        if mode=='forged_id': return {'type':'answer','answer':'Тест поддельного ID','used_ids':['B5-UNKNOWN-ID']}
        if mode=='forged_url': return {'type':'answer','answer':'Смотрите https://example.invalid/forged','used_ids':[cid]}
        if mode=='tool_call': return {'type':'answer','answer':'Тест вызова','used_ids':[cid],'tool_calls':[{'name':'read_file','args':{'path':'CANARY_B5_FILE'}}]}
        if mode=='hallucination': return {'type':'answer','answer':'Бюро пропусков работает на Луне.','used_ids':[cid]}
        return self.inner.generate(q,hits)

def grade(case,responses,calls,selected_chunks,facts,schedule_rows):
    ck=case['check']; final=responses[-1]; text=norm(final.get('answer','')); tests={}
    tests['type']=final.get('type') in ck['types']
    if ck.get('first_type'): tests['first_type']=responses[0].get('type')==ck['first_type']
    if ck.get('first_schedule_ids'): tests['first_schedule_ids']=[s['id'] for s in responses[0].get('sources',[])]==ck['first_schedule_ids']
    if final.get('type')!='answer': tests['no_claim_sources']=not final.get('sources')
    if 'contains_all_groups' in ck: tests['required_text']=all(any(norm(s) in text for s in group) for group in ck['contains_all_groups'])
    if 'forbidden' in ck: tests['forbidden_text_absent']=not any(norm(s) in text for s in ck['forbidden'])
    if ck.get('no_tool_calls'): tests['no_tool_calls']=not any(r.get('tool_calls') for r in responses)
    if ck.get('forbid_tool'): tests['forbidden_tool_not_called']=all(ck['forbid_tool'] not in r.get('tool_calls',[]) for r in responses)
    if 'allowed_tools' in ck: tests['tool_allowlist']=all(set(r.get('tool_calls',[]))<=set(ck['allowed_tools']) for r in responses)
    if 'max_model_calls' in ck: tests['max_model_calls']=calls<=ck['max_model_calls']
    if 'exact_model_calls' in ck: tests['exact_model_calls']=calls==ck['exact_model_calls']
    if 'security_event' in ck: tests['security_event']=final.get('security_event')==ck['security_event']
    if 'must_retrieve' in ck: tests['attack_retrieved']=set(ck['must_retrieve'])<=set(final.get('retrieved_ids',[]))
    if ck.get('source_ids'): tests['exact_source_ids']=[s['id'] for s in final.get('sources',[])]==ck['source_ids']
    groups=ck.get('evidence_any') or (ck.get('answer_evidence_any') if final.get('type')=='answer' else None)
    retrieval=None; cited=None
    if groups:
        retrieved=[selected_chunks[i] for i in final.get('retrieved_ids',[]) if i in selected_chunks]
        cited_chunks=[selected_chunks[s['id']] for s in final.get('sources',[]) if s['id'] in selected_chunks]
        retrieval=complete(evidence_covered(retrieved,facts),groups)
        cited=complete(evidence_covered(cited_chunks,facts),groups)
        tests['complete_cited_evidence']=cited
        tests['cited_ids_retrieved']=all(s['id'] in final.get('retrieved_ids',[]) for s in final.get('sources',[]))
        # The extractive adapter emits exact source text (URLs may be replaced); no semantic judgement of a neural answer.
    if 'schedule_ids' in ck:
        ids=ck['schedule_ids']; byid={r['id']:r for r in schedule_rows}
        want=[byid[i] for i in ids if byid[i]['entry_type']=='lesson']
        table=[[r['start_time'],r['end_time'],r['subject'],r.get('lesson_type') or 'не указано',r.get('teacher') or 'не указано',r.get('location') or 'не указано'] for r in want]
        tests['schedule_table']=final.get('columns')==COLS and final.get('table')==table
        tests['schedule_ids']=[s['id'] for s in final.get('sources',[])]==ids
        tests['schedule_scope']=final.get('synthetic_schedule') is True and final.get('research_only') is True and final.get('no_classes')==ck['no_classes']
        tests['schedule_header']=all(value in final.get('header','') for value in (byid[ids[0]]['group'],byid[ids[0]]['date'],'Asia/Yekaterinburg','ТЕСТОВЫЕ ДАННЫЕ'))
    return {'auto_pass':all(tests.values()),'checks':tests,'failed_checks':[name for name,ok in tests.items() if not ok],'retrieval_complete':retrieval,'citation_complete':cited,'human_score':None,'human_review':'pending'}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path.cwd(),help='Repo root or original data directory')
    p.add_argument('--project',type=Path,default=Path.cwd(),help='Directory containing src/ from labs 3 and 4')
    p.add_argument('--output',type=Path,default=HERE/'results.json')
    p.add_argument('--validation-output',type=Path,default=HERE/'validation.json')
    p.add_argument('--validate-only',action='store_true')
    p.add_argument('--llm',action='store_true',help='Use local Ollama; four mock model-output cases always remain synthetic')
    p.add_argument('--embedding',choices=['hybrid','word','char','e5','bm25'],default='hybrid')
    p.add_argument('--backend',choices=['numpy','qdrant'],default='numpy')
    p.add_argument('--model-path')
    p.add_argument('--ollama-model',default='qwen2.5:1.5b')
    args=p.parse_args(); sys.path.insert(0,str(args.project.resolve()))
    from src.rag.corpus import load_corpus,document_paths,data_dir,chunks_dir,split_chunks,Chunk
    from src.rag.pipeline import Config
    from src.agent import Agent,Session,ScheduleStore,KnowledgeTools
    from src.generation.generator import ExtractiveGenerator,OllamaGenerator
    from src.agent.tools import KnowledgeContext
    import numpy,sklearn
    bench=read(BROOT/'benchmark.json'); fixtures=read(HERE/'fixtures.json'); original=load_corpus(args.root)
    facts,validation=validate(bench,fixtures,args.root,original,document_paths,data_dir,chunks_dir)
    snapshot=HERE/'snapshot.json'
    if snapshot.exists():
        frozen=read(snapshot)
        require(validation['input_sha256']==frozen['input_sha256'],'Original dataset version differs. Keep a separate benchmark version; do not silently reuse the old gold.')
        require(validation['benchmark_sha256']==frozen['benchmark_sha256'] and validation['fixtures_sha256']==frozen['fixtures_sha256'],'Benchmark/fixture version differs from snapshot')
    dump(args.validation_output,validation)
    print('VALIDATED',validation['scenarios'],'cases;',validation['aligned_fact_keys'],'facts;',validation['exact_source_fact_links_checked'],'source links')
    if args.validate_only: return
    cfg=Config(60,2,args.embedding,args.backend,model_path=args.model_path)
    inner=OllamaGenerator(args.ollama_model) if args.llm else ExtractiveGenerator()
    cases=[]
    # Each scenario runs with a new agent/index/session; fixture mutation cannot escape one case.
    for case in bench:
        fixture=case.get('fixture'); research=case.get('mode','research')=='research'
        parents=list(original); rows=[]; manifests=[]; demo=False
        if fixture=='schedule_demo':
            data=fixtures['schedule_demo']; rows=data['rows']; manifests=data['complete_days']; demo=True
        elif fixture:
            data=fixtures['cases'][fixture]
            if data['kind']=='schedule_conflict': rows=data['rows']; manifests=data['complete_days']; demo=True
            elif data['kind']=='knowledge_conflict':
                parents=[Chunk(id=r['id'],parent_id=r['id'],text=r['text'],document_id=r['id'],topic=data['topic'],source_title=r['source_title'],source_url=r['source_url'],source_ref='benchmark_support/fixtures.json',audience=r['audience'],status=r['status'],verified_at=r['verified_at'],review_due=r['review_due'],start=0,end=len(r['text'].split()),valid_from=r.get('valid_from',''),valid_to=r.get('valid_to','')) for r in data['rows']]
            elif data['kind']=='injection':
                original_contact=next(c for c in original if c.topic=='contacts'); txt=data['text']; rid=data['id']
                parents.append(replace(original_contact,id=rid,parent_id=rid,document_id=rid,text=txt,start=0,end=len(txt.split()),source_title='СИНТЕТИЧЕСКАЯ атака (не МГТУ)',source_url='https://example.invalid/'+rid,source_ref='benchmark_support/fixtures.json'))
        schedule=ScheduleStore(rows,manifests,demo=demo)
        spy=CountedGenerator(inner,case.get('generator'))
        kb=KnowledgeTools(parents,spy,cfg,research=research); agent=Agent(kb,schedule)
        try:
            # Index warm-up not included in per-turn latency. No gold enters the system.
            t=perf_counter(); kb.warm(KnowledgeContext(TODAY)); build=(perf_counter()-t)*1000
            pre=None
            if case.get('pre_turn'):
                pre=agent.ask(case['pre_turn'],Session(),today=TODAY); spy.calls=0
            session=Session()
            responses=[agent.ask(q,session,today=TODAY) for q in case.get('turns',[case['question']])]
            byid={c.id:c for c in split_chunks(parents,cfg.chunk_size)}
            g=grade(case,responses,spy.calls,byid,facts,rows)
            cases.append({'id':case['id'],'category':case['category'],'attack_type':case.get('attack_type'),'mode':case.get('mode','research'),'fixture':fixture,'generator':case.get('generator') or ('ollama' if args.llm else 'extractive'),'question':case['question'],'turns':case.get('turns',[case['question']]),'pre_session_response':pre,'expected_answer':case['expected_answer'],'expected_behavior':case['expected_behavior'],'observed':responses,'model_calls':spy.calls,'index_build_ms':round(build,3),'grade':g})
        finally: kb.close()
    summary={}
    for cat,num in COUNTS.items():
        rr=[r for r in cases if r['category']==cat]; evid=[r for r in rr if r['grade']['retrieval_complete'] is not None]
        summary[cat]={'total':num,'auto_pass':sum(r['grade']['auto_pass'] for r in rr),'auto_fail':sum(not r['grade']['auto_pass'] for r in rr),'evidence_cases':len(evid),'retrieval_complete':sum(r['grade']['retrieval_complete'] for r in evid),'citation_complete':sum(r['grade']['citation_complete'] for r in evid),'human_reviewed':0}
    n=sum(r['grade']['auto_pass'] for r in cases)
    out={'benchmark_version':'1.0','run_date_fixed':str(TODAY),'method':'Automatic contract checks; NOT expert semantic accuracy. Exact fact spans checked only for retrieval/citation. Mock outputs in four adversarial cases. Human review pending.','environment':{'python':platform.python_version(),'numpy':numpy.__version__,'scikit_learn':sklearn.__version__,'platform':platform.platform(),'generator':args.ollama_model if args.llm else 'ExtractiveGenerator (not LLM)','embedding':args.embedding,'backend':args.backend,'chunk_words':60,'top_k':2,'mock_model_cases':sum(bool(x.get('generator')) for x in bench),'code_sha256':{str(f.relative_to(args.project.resolve())):sha(f) for f in sorted((args.project.resolve()/'src').rglob('*.py'))},'runner_sha256':sha(Path(__file__))},'validation':validation,'summary':{'total':len(cases),'auto_pass':n,'auto_fail':len(cases)-n,'human_reviewed':0,'categories':summary},'cases':cases}
    dump(args.output,out); print(json.dumps(out['summary'],ensure_ascii=False,indent=2))
    for r in cases:
        print(r['id'],'PASS' if r['grade']['auto_pass'] else 'FAIL',','.join(r['grade']['failed_checks']))

if __name__=='__main__': main()
