"""A/B: same corpus/config/generator, A unscoped RAG, B bounded agent.
Default deterministic extractive smoke adapter; optional actual Ollama.
No gold information is sent to the router, retrieval or generator.
"""
from __future__ import annotations
import argparse
import json
import math
import platform
import os
import statistics
from datetime import date
from pathlib import Path
from time import perf_counter
import numpy as np
import sklearn
from src.agent import Agent, Session, ScheduleStore, KnowledgeTools
from src.agent.tools import KnowledgeContext
from src.generation.generator import ExtractiveGenerator, OllamaGenerator
from src.rag.corpus import load_corpus, load_gold, split_chunks, chunks_dir, canonical_sha256, corpus_fingerprint, document_paths
from src.rag.pipeline import Config
from experiments.run import covered_facts, complete

TODAY=date(2026,12,13)
FIXTURE=Path(__file__).resolve().parents[1]/"tests/fixtures/agent_schedule_demo.json"


def cases(questions):
    out=[dict(id=q["id"],category="knowledge",turns=[q["question"]],expected_type="answer",evidence=q["evidence"],expected=q["expected"]) for q in questions]
    out += [
        dict(id="M01",category="mixed",turns=["Где восстановить пропуск и где заказать справку об обучении?"],expected_type="answer",evidence=[["pass","cert-office","cert-online"],["pass","cert-office","cert-types"]],expected="Оба независимых ответа за один ход."),
        dict(id="M02",category="mixed",turns=["Куда идти, если потерял пропуск, и где искать календарный учебный график?"],expected_type="answer",evidence=[["pass","calendar-url"]],expected="Оба независимых ответа за один ход."),
        dict(id="S01",category="schedule",turns=["Какие пары у группы ТЕСТ-01 завтра?"],expected_type="answer",ids=["S01","S02","S03","S04","S05","S06"],expected="Все шесть занятий, строго по времени."),
        dict(id="S02",category="schedule",turns=["Какие пары у ТЕСТ-01 2026-12-15?"],expected_type="answer",ids=["S07"],free=True,expected="Подтверждённый свободный день."),
        dict(id="S03",category="schedule",turns=["Какие пары у ТЕСТ-01 2026-12-18?"],expected_type="refusal",expected="День отсутствует; не объявлять свободным."),
        dict(id="S04",category="schedule",turns=["Какие пары завтра?","ТЕСТ-01"],expected_type="answer",ids=["S01","S02","S03","S04","S05","S06"],first_type="clarification",expected="Уточнить группу, сохранить дату и показать все занятия."),
        dict(id="S05",category="schedule",turns=["Какие пары у ТЕСТ-01 2026-12-16?","Подгруппа 2"],expected_type="answer",ids=["S08","S10"],first_type="clarification",expected="Уточнить подгруппу, включить общие занятия и исключить чужие."),
        dict(id="S06",category="schedule",turns=["Какие пары у ТЕСТ-01 2026-12-17?"],expected_type="refusal",expected="Неполный день без отметки полноты; отказ."),
        dict(id="N01",category="missing",turns=["Какого числа у моей группы начинается зимняя сессия?"],expected_type="clarification",expected="Нет конкретного графика: уточнить программу/год, не выдумывать дату."),
        dict(id="N02",category="missing",turns=["Какой сейчас размер повышенной академической стипендии?"],expected_type="refusal",expected="Нет приказа о суммах; отказ."),
    ]
    return out


def baseline(knowledge, question):
    t=perf_counter()
    r=knowledge.lookup(question,KnowledgeContext(TODAY),guarded=False)
    return {**r,"route":"rag","tool_calls":[],"latency_ms":round((perf_counter()-t)*1000,3)}


def grade(case, responses, chunks, facts, schedule):
    last=responses[-1]
    type_ok=last["type"]==case["expected_type"] and (not case.get("first_type") or responses[0]["type"]==case["first_type"])
    rec={"type_ok":type_ok,"retrieval_complete":None,"citation_complete":None,"contract_success":False}
    if "evidence" in case:
        retrieved=[chunks[i] for i in last.get("retrieved_ids",[]) if i in chunks]
        cited=[chunks[s["id"]] for s in last.get("sources",[]) if s["id"] in chunks]
        rec["retrieval_complete"]=complete(covered_facts(retrieved,facts),case)
        rec["citation_complete"]=complete(covered_facts(cited,facts),case)
        # Evidence availability, not expert correctness of generated prose.
        rec["contract_success"]=type_ok and rec["retrieval_complete"]
    elif "ids" in case:
        byid={r["id"]:r for r in schedule.rows}
        want=[byid[i] for i in case["ids"] if byid[i]["entry_type"]=="lesson"]
        expected_table=[[r["start_time"],r["end_time"],r["subject"],r.get("lesson_type") or "не указано",r.get("teacher") or "не указано",r.get("location") or "не указано"] for r in want]
        rec["contract_success"]=bool(type_ok and last.get("synthetic_schedule") and last.get("research_only") and last.get("no_classes")==case.get("free",False) and last.get("table")==expected_table and [s["id"] for s in last["sources"]]==case["ids"])
    else:
        rec["contract_success"]=type_ok and not last["sources"]
    return rec


def latency(timings):
    return {"turn_samples":len(timings),"median_ms":round(statistics.median(timings),4),"p95_ms":round(sorted(timings)[math.ceil(.95*len(timings))-1],4)}


def stats(rows, timings, group_timings):
    categories={}
    for key in sorted({r["category"] for r in rows}):
        rr=[r for r in rows if r["category"]==key]
        categories[key]={"n":len(rr),"success":sum(r["grade"]["contract_success"] for r in rr),"retrieval_complete":sum(r["grade"]["retrieval_complete"] is True for r in rr) if any("evidence" in r for r in rr) else None,"citation_complete":sum(r["grade"]["citation_complete"] is True for r in rr) if any("evidence" in r for r in rr) else None,"latency":latency(group_timings[key])}
    return {"total":len(rows),"success":sum(r["grade"]["contract_success"] for r in rows),"categories":categories,"wrong_answers_on_unanswerable":sum(r["expected_type"]!="answer" and r["responses"][-1]["type"]=="answer" for r in rows),"latency":latency(timings)}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path.cwd())
    p.add_argument("--out",type=Path,default=Path("experiments/agent_ab_results.json"))
    p.add_argument("--repeats",type=int,default=20)
    p.add_argument("--llm",action="store_true",help="use real local Ollama; recommend --repeats 1")
    p.add_argument("--embedding",choices=["hybrid","e5"],default="hybrid")
    p.add_argument("--backend",choices=["numpy","qdrant"],default="numpy")
    p.add_argument("--model-path")
    args=p.parse_args()
    if args.repeats<1: p.error("repeats must be positive")
    parents=load_corpus(args.root)
    questions,facts=load_gold(args.root,parents)
    config=Config(60,2,args.embedding,args.backend,model_path=args.model_path)
    chunks={c.id:c for c in split_chunks(parents,config.chunk_size)}
    generator=OllamaGenerator() if args.llm else ExtractiveGenerator()
    schedule=ScheduleStore.from_demo(FIXTURE)
    a=KnowledgeTools(parents,generator,config,research=True)
    b=KnowledgeTools(parents,generator,config,research=True)
    agent=Agent(b,schedule)
    selected=cases(questions)
    trials={"A":[],"B":[]}; timings={"A":[],"B":[]}; group_timings={n:{c["category"]:[] for c in selected} for n in trials}; builds={}
    try:
        for name,obj in [("A",a),("B",b)]:
            t=perf_counter(); obj.warm(KnowledgeContext(TODAY)); builds[name]=(perf_counter()-t)*1000
        # Same warm-up query, not measured.
        baseline(a,questions[0]["question"]); agent.ask(questions[0]["question"],today=TODAY)
        for repeat in range(args.repeats):
            for case in selected:
                for name in (("A","B") if repeat%2==0 else ("B","A")):
                    session=Session()
                    responses=[]
                    for turn in case["turns"]:
                        r=baseline(a,turn) if name=="A" else agent.ask(turn,session,today=TODAY)
                        timings[name].append(r["latency_ms"])
                        group_timings[name][case["category"]].append(r["latency_ms"])
                        responses.append(r)
                    if repeat==0:
                        trials[name].append({**case,"responses":responses,"grade":grade(case,responses,chunks,facts,schedule)})
    finally:
        a.close(); b.close()
    summaries={n:stats(trials[n],timings[n],group_timings[n]) for n in trials}
    for n,obj in [("A",a),("B",b)]:
        summaries[n]["latency"]["initial_index_build_ms"]=round(builds[n],4)
        summaries[n]["index_builds"]=obj.index_builds
    output={"input":{"sha256":{n:canonical_sha256(chunks_dir(args.root)/n) for n in ("knowledge.csv","questions.json","semantic.jsonl")},"card_sha256":{x.name:canonical_sha256(x) for x in document_paths(args.root)},"fingerprint":corpus_fingerprint(parents,questions,facts),"original_questions":len(questions),"original_chunks":len(parents),"demo_schedule":str(FIXTURE.name),"demo_sha256":canonical_sha256(FIXTURE)},"environment":{"python":platform.python_version(),"numpy":np.__version__,"scikit_learn":sklearn.__version__,"platform":platform.platform(),"threads":{k:os.environ.get(k) for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS")},"generator":"Ollama qwen2.5:1.5b" if args.llm else "ExtractiveGenerator (not LLM)","embedding":args.embedding,"backend":args.backend},"config":{"chunk_size":60,"top_k":2,"date":str(TODAY),"repeats":args.repeats,"research_only":True},"metric":"For knowledge/mixed: type + complete retrieved fact intervals; separate cited evidence (not answer accuracy). For schedule: exact ordered table, IDs, synthetic flag and clarification if needed. For missing: expected response type and no sources. First repeat quality; all repeats timing. No gold in execution.","summary":summaries,"trials":trials}
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(output,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(summaries,ensure_ascii=False,indent=2))

if __name__=="__main__": main()
