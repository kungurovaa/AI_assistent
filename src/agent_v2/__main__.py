"""CLI: python -m src.agent_v2 'question' or --interactive."""
from __future__ import annotations
import argparse
import json
from datetime import date
from pathlib import Path
from src.rag.corpus import load_corpus
from src.rag.pipeline import Config
from .generation import MultiExtractiveGenerator, OllamaExtractiveGenerator
from . import AgentV2 as Agent, Session, KnowledgeToolsV2 as KnowledgeTools
from src.agent import ScheduleStore


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("question",nargs="?")
    p.add_argument("--interactive",action="store_true")
    p.add_argument("--root",type=Path,default=Path.cwd())
    p.add_argument("--research",action="store_true")
    p.add_argument("--demo-schedule",action="store_true")
    p.add_argument("--schedule-csv",type=Path)
    p.add_argument("--schedule-manifest",type=Path)
    p.add_argument("--today",type=date.fromisoformat,help="research only: fixed benchmark date")
    p.add_argument("--audience")
    p.add_argument("--generator",choices=["extractive","ollama"],default="extractive")
    p.add_argument("--embedding",choices=["word","char","hybrid","e5","bm25"],default="hybrid")
    p.add_argument("--backend",choices=["numpy","qdrant"],default="numpy")
    p.add_argument("--model-path")
    args=p.parse_args()
    if not args.question and not args.interactive: p.error("question or --interactive required")
    if (args.demo_schedule or args.today) and not args.research: p.error("demo data and fixed date require --research")
    if bool(args.schedule_csv)!=bool(args.schedule_manifest) or (args.demo_schedule and args.schedule_csv): p.error("choose demo or both schedule files")
    schedule=ScheduleStore.from_demo(Path(__file__).resolve().parents[2]/"tests/fixtures/agent_schedule_demo.json") if args.demo_schedule else ScheduleStore.from_csv(args.schedule_csv,args.schedule_manifest) if args.schedule_csv else ScheduleStore()
    generator=MultiExtractiveGenerator() if args.generator=="extractive" else OllamaExtractiveGenerator()
    knowledge=KnowledgeTools(load_corpus(args.root),generator,Config(100,4,args.embedding,args.backend,model_path=args.model_path),research=args.research)
    agent=Agent(knowledge,schedule)
    session=Session()
    try:
        if args.question:
            print(json.dumps(agent.ask(args.question,session,today=args.today,audience=args.audience),ensure_ascii=False,indent=2))
        if args.interactive:
            while True:
                try: question=input("Вопрос (выход: /exit): ")
                except EOFError: break
                if question.strip()=="/exit": break
                print(json.dumps(agent.ask(question,session,today=args.today,audience=args.audience),ensure_ascii=False,indent=2))
    finally: knowledge.close()

if __name__=="__main__": main()
