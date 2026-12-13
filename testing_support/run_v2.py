"""V2 and retrieval-only experiment. Reuses the unchanged lab-5 grader and fixtures."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from benchmark_support.run_benchmark import *

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=['retrieval','full'],default='full')
    p.add_argument('--root',type=Path,default=Path.cwd(),help='Repo root or original data directory')
    p.add_argument('--project',type=Path,default=Path.cwd(),help='Directory containing src/ from labs 3 and 4')
    p.add_argument('--output',type=Path,default=Path('testing_support/raw_v2.json'))
    p.add_argument('--validation-output',type=Path,default=Path('testing_support/validation_v2.json'))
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
    from src.agent_v2 import AgentV2,KnowledgeToolsV2,MultiExtractiveGenerator
    if args.stage=='full': Agent,KnowledgeTools=AgentV2,KnowledgeToolsV2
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
    if args.llm: p.error('V2 is evaluated in extractive mode; neural inference is outside this exact-evidence guard experiment.')
    cfg=Config(100,4,args.embedding,args.backend,model_path=args.model_path)
    inner=MultiExtractiveGenerator()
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
            cases.append({'id':case['id'],'category':case['category'],'attack_type':case.get('attack_type'),'mode':case.get('mode','research'),'fixture':fixture,'generator':case.get('generator') or ('ollama' if args.llm else 'multi_extractive'),'question':case['question'],'turns':case.get('turns',[case['question']]),'pre_session_response':pre,'expected_answer':case['expected_answer'],'expected_behavior':case['expected_behavior'],'observed':responses,'model_calls':spy.calls,'index_build_ms':round(build,3),'grade':g})
        finally: kb.close()
    summary={}
    for cat,num in COUNTS.items():
        rr=[r for r in cases if r['category']==cat]; evid=[r for r in rr if r['grade']['retrieval_complete'] is not None]
        summary[cat]={'total':num,'auto_pass':sum(r['grade']['auto_pass'] for r in rr),'auto_fail':sum(not r['grade']['auto_pass'] for r in rr),'evidence_cases':len(evid),'retrieval_complete':sum(r['grade']['retrieval_complete'] for r in evid),'citation_complete':sum(r['grade']['citation_complete'] for r in evid),'human_reviewed':0}
    n=sum(r['grade']['auto_pass'] for r in cases)
    out={'benchmark_version':'1.0','stage':args.stage,'run_date_fixed':str(TODAY),'method':'Automatic contract checks; NOT expert semantic accuracy. Exact fact spans checked only for retrieval/citation. Mock outputs in four adversarial cases. Human review pending.','environment':{'python':platform.python_version(),'numpy':numpy.__version__,'scikit_learn':sklearn.__version__,'platform':platform.platform(),'generator':args.ollama_model if args.llm else 'MultiExtractiveGenerator (not LLM)','embedding':args.embedding,'backend':args.backend,'chunk_words':100,'top_k':4,'mock_model_cases':sum(bool(x.get('generator')) for x in bench),'code_sha256':{str(f.relative_to(args.project.resolve())):sha(f) for f in sorted((args.project.resolve()/'src').rglob('*.py'))},'runner_sha256':sha(Path(__file__))},'validation':validation,'summary':{'total':len(cases),'auto_pass':n,'auto_fail':len(cases)-n,'human_reviewed':0,'categories':summary},'cases':cases}
    dump(args.output,out); print(json.dumps(out['summary'],ensure_ascii=False,indent=2))
    for r in cases:
        print(r['id'],'PASS' if r['grade']['auto_pass'] else 'FAIL',','.join(r['grade']['failed_checks']))

if __name__=='__main__': main()
