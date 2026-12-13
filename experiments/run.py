"""One-factor experiments on the lab-2 fact-level benchmark; optional real Ollama evaluation."""
from __future__ import annotations
import argparse
import json
import platform
import statistics
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter
import numpy as np
import sklearn
from src.generation.generator import OllamaGenerator
from src.rag.corpus import load_corpus, load_gold, split_chunks, corpus_fingerprint, eligible, chunks_dir, file_sha256, document_paths
from src.rag.pipeline import Config, make_search, answer_with_hits, ask
from datetime import date


def covered_facts(chunks, facts):
    seen = {}
    for c in chunks:
        seen.setdefault(c.parent_id, set()).update(range(c.start, c.end))
    return {key for key, spans in facts.items() if any(set(range(a,b)) <= seen.get(parent,set()) for parent,a,b in spans)}


def complete(keys, q):
    return any(set(group) <= keys for group in q["evidence"])


def supports(c, q, facts):
    # Partial overlap with any acceptable evidence span (precision is a diagnostic).
    return any(parent == c.parent_id and max(a,c.start) < min(b,c.end) for key in {k for g in q["evidence"] for k in g} for parent,a,b in facts[key])


def evaluate(parents, questions, facts, config, llm=None):
    chunks = split_chunks(parents, config.chunk_size)
    t0 = perf_counter()
    search = make_search(chunks, config)
    build_ms = (perf_counter()-t0)*1000
    rows = []
    try:
        for q in questions:
            t0 = perf_counter()
            hits = search.search(q["question"], config.top_k, config.min_score)
            elapsed = (perf_counter()-t0)*1000
            selected = [h.chunk for h in hits]
            keys = covered_facts(selected, facts)
            relevant = {key for group in q["evidence"] for key in group}
            rr = next((1/i for i in range(1,len(selected)+1) if complete(covered_facts(selected[:i], facts), q)), 0)
            rows.append({"id": q["id"], "complete": complete(keys,q), "coverage": max(len(keys & set(group))/len(group) for group in q["evidence"]), "reciprocal_rank_complete": rr, "precision": sum(supports(c,q,facts) for c in selected)/len(selected) if selected else 0, "context_words": sum(len(c.text.split()) for c in selected), "latency_ms": elapsed, "covered_keys": sorted(keys & relevant), "top": [{"id": h.chunk.id,"score": round(h.score,6 if config.embedding == "bm25" else 8)} for h in hits]})
            if llm is not None:
                t0 = perf_counter()
                response = answer_with_hits(q["question"], hits, llm, True)
                cite_ids = {s["id"] for s in response["sources"]}
                rows[-1]["generation"] = {**response, "expected": q["expected"], "citation_evidence_complete": complete(covered_facts([c for c in selected if c.id in cite_ids], facts), q), "latency_ms": (perf_counter()-t0)*1000, "human_score": None}
        negative_question = "Какого числа у моей группы начинается зимняя сессия?"
        hits = search.search(negative_question, config.top_k, config.min_score)
        neg = {"id":"N01", "expected":"refusal or clarification; no date in corpus", "top": [{"id":h.chunk.id,"score":round(h.score,6 if config.embedding == "bm25" else 8)} for h in hits]}
        if llm is not None:
            neg["generation"] = answer_with_hits(negative_question, hits, llm, True)
    finally:
        search.close()
    summary = {"chunks": len(chunks), "questions":len(rows), "complete":sum(x["complete"] for x in rows), "evidence_recall":statistics.mean(x["coverage"] for x in rows), "mrr_complete":statistics.mean(x["reciprocal_rank_complete"] for x in rows), "precision":statistics.mean(x["precision"] for x in rows), "context_words":statistics.mean(x["context_words"] for x in rows), "median_search_ms":statistics.median(x["latency_ms"] for x in rows), "index_build_ms":build_ms}
    if llm is not None:
        summary["generation_answers"] = sum(x["generation"]["type"] == "answer" for x in rows)
        summary["complete_cited_evidence"] = sum(x["generation"]["citation_evidence_complete"] for x in rows)
        summary["median_generation_ms"] = statistics.median(x["generation"]["latency_ms"] for x in rows)
    return {"config":asdict(config),"summary":summary,"trials":rows,"negative_control":neg}


def rank(row):
    s = row["summary"]
    return (s["complete"], s["evidence_recall"], s["precision"], -s["context_words"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path.cwd())
    p.add_argument("--out",type=Path,default=Path("experiments/results.json"))
    p.add_argument("--input-note", default="Local repository files supplied via --root")
    p.add_argument("--backend",choices=["numpy","qdrant"],default="numpy")
    p.add_argument("--neural",action="store_true",help="add E5 and compare with the lexical vectors")
    p.add_argument("--model-path")
    p.add_argument("--llm",action="store_true",help="also generate real answers for each configuration using local Ollama")
    p.add_argument("--ollama-model",default="qwen2.5:1.5b")
    args = p.parse_args()
    parents = load_corpus(args.root)
    questions, facts = load_gold(args.root,parents)
    llm = OllamaGenerator(args.ollama_model) if args.llm else None
    base = Config(60,2,"word",args.backend)
    runs = {}
    # baseline first; one factor changes in each experiment.
    configs = {"baseline":base, "size_30":replace(base,chunk_size=30), "size_100":replace(base,chunk_size=100), "k_4":replace(base,top_k=4), "k_8":replace(base,top_k=8), "embedding_char":replace(base,embedding="char"), "embedding_hybrid":replace(base,embedding="hybrid")}
    if args.neural:
        configs["embedding_e5"] = replace(base,embedding="e5",model_path=args.model_path)
    for name,cfg in configs.items():
        runs[name] = evaluate(parents,questions,facts,cfg,llm)
        print(name, runs[name]["summary"],flush=True)
    exp_groups = {"chunk_size":["size_30","baseline","size_100"],"top_k":["baseline","k_4","k_8"],"embedding":["baseline","embedding_char","embedding_hybrid"] + (["embedding_e5"] if args.neural else [])}
    winners = {name:max(keys,key=lambda k:rank(runs[k])) for name,keys in exp_groups.items()}
    # Combine the independently selected values and measure; do not assume improvement.
    candidate = replace(base,chunk_size=configs[winners["chunk_size"]].chunk_size,top_k=configs[winners["top_k"]].top_k,embedding=configs[winners["embedding"]].embedding,model_path=configs[winners["embedding"]].model_path)
    runs["combined"] = evaluate(parents,questions,facts,candidate,llm)
    # A fully combined configuration can be unnecessarily costly; compare every
    # measured candidate including the combined configuration on the same rule.
    recommended = max(runs, key=lambda k: rank(runs[k]))
    final_config = Config(**runs[recommended]["config"])
    runs["bm25_control"] = evaluate(parents,questions,facts,replace(final_config,embedding="bm25",backend="numpy",model_path=None),llm)
    runs["bm25_lab2_reference"] = evaluate(parents,questions,facts,Config(100,5,"bm25","numpy"),llm)
    for name in ("combined","bm25_control","bm25_lab2_reference"):
        print(name, runs[name]["summary"],flush=True)
    # All draft data must be refused in normal mode, before any model initialization.
    fixed_date=date(2026,12,13)
    class MustNotGenerate:
        def generate(self,*a):
            raise AssertionError("must not call model without eligible evidence")
    strict_count = len(eligible(parents,fixed_date,"Студенты МГТУ"))
    strict = ask(questions[0]["question"],parents,base,MustNotGenerate(),today=fixed_date,audience="Студенты МГТУ") if strict_count == 0 else None
    output = {"input": {"repository":"https://github.com/kungurovaa/AI_assistent","reference_revision":"e4e6d1c6a379f9ad56edc4fd6c19a55845c0e86a","origin_note":args.input_note,"sha256_raw":{name:file_sha256(chunks_dir(args.root)/name) for name in ("knowledge.csv","questions.json","semantic.jsonl") if (chunks_dir(args.root)/name).is_file()},"normalized_fingerprint":corpus_fingerprint(parents,questions,facts),"parent_chunks":len(parents),"question_evidence_keys":len(facts),"evidence_origin":"original document cards" if {p.stem for p in document_paths(args.root)} == {c.document_id for c in parents} else "snapshot evidence map","card_sha256_raw":{p.name:file_sha256(p) for p in document_paths(args.root)},"questions":len(questions),"status_counts":{s:sum(c.status==s for c in parents) for s in sorted({c.status for c in parents})}},"environment":{"python":platform.python_version(),"numpy":np.__version__,"scikit_learn":sklearn.__version__,"system":platform.platform(),"backend":args.backend,"generation":args.ollama_model if llm else "not run"},"selection_rule":"complete, mean evidence recall, precision, then fewer context words; selection and evaluation use the same questions (exploratory)","experiment_groups":exp_groups,"selected":winners,"recommended":recommended,"runs":runs,"strict_control":{"date":str(fixed_date),"eligible":strict_count,"response":strict}}
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(output,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
