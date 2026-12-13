from __future__ import annotations
import argparse
import json
from datetime import date
from pathlib import Path
from src.generation.generator import ExtractiveGenerator, OllamaGenerator
from src.rag.corpus import load_corpus
from src.rag.pipeline import Config, ask


def main():
    parser = argparse.ArgumentParser(description="MG TU student RAG (lab 3)")
    parser.add_argument("question")
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="existing GitHub project root or data directory")
    parser.add_argument("--embedding", choices=["word", "char", "hybrid", "e5", "bm25"], default="e5")
    parser.add_argument("--backend", choices=["numpy", "qdrant"], default="qdrant")
    parser.add_argument("--chunk-size", type=int, default=100, help="max words per existing semantic fragment")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--min-score", type=float, default=0.0)
    parser.add_argument("--model-path", help="local multilingual-e5-small directory")
    parser.add_argument("--ollama-model", default="qwen2.5:1.5b")
    parser.add_argument("--generator", choices=["ollama", "extractive"], default="ollama")
    parser.add_argument("--research", action="store_true", help="allow draft sources; never use for student-facing answers")
    parser.add_argument("--audience", help="exact confirmed audience from the data contract")
    parser.add_argument("--period", type=date.fromisoformat, help="requested period as YYYY-MM-DD")
    args = parser.parse_args()
    if args.chunk_size < 1 or args.top_k < 1 or not 0 <= args.min_score <= 1:
        parser.error("chunk-size and top-k > 0; min-score in [0,1]")
    if args.generator == "extractive" and not args.research:
        parser.error("extractive is a smoke-test adapter; use --research")
    generator = OllamaGenerator(args.ollama_model) if args.generator == "ollama" else ExtractiveGenerator()
    config = Config(args.chunk_size, args.top_k, args.embedding, args.backend, args.min_score, args.model_path)
    try:
        parents = load_corpus(args.root)
        out = ask(args.question, parents, config, generator, research=args.research, audience=args.audience, period=args.period)
    except Exception as exc:
        out = {"type": "error", "answer": f"Ошибка входных данных: {type(exc).__name__}: {exc}", "sources": [], "research_only": args.research}
    out["generator"] = args.ollama_model if args.generator == "ollama" else "extractive-smoke-test (not LLM)"
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 1 if out["type"] == "error" else 0


if __name__ == "__main__":
    raise SystemExit(main())
