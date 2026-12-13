import json
import os
import tempfile
import unittest
from dataclasses import replace
from datetime import date
from pathlib import Path
from unittest.mock import patch

from src.generation.generator import OllamaGenerator, ExtractiveGenerator
from src.rag.corpus import Chunk, eligible, load_corpus, load_gold, split_chunks, corpus_fingerprint
from src.rag.pipeline import Config, ask, answer_with_hits
from src.retrieval.search import VectorSearch, BM25Search, Hit
from experiments.run import covered_facts, complete, evaluate

NOW = date(2026, 12, 13)
DRAFT = Chunk("p1", "p1", "альфа бета гамма дельта", "D00", "test", "Тестовый источник", "https://example.org", "documents/D00.json", "all", "draft", start=0, end=4)
VERIFIED = replace(DRAFT, status="verified", verified_at="2026-12-01", review_due="2026-12-31")


class Stub:
    def __init__(self, value):
        self.value = value
        self.calls = 0

    def generate(self, question, hits):
        self.calls += 1
        return self.value


class TestPipeline(unittest.TestCase):
    def test_split_offsets_and_metadata(self):
        a, b = split_chunks([DRAFT], 2)
        self.assertEqual((a.start,a.end,b.start,b.end),(0,2,2,4))
        self.assertEqual(a.parent_id,b.parent_id)
        self.assertEqual(a.source_url,b.source_url)
        self.assertNotEqual(a.id,b.id)
        self.assertEqual(covered_facts([a],{"f":[("p1",1,3)]}),set())
        self.assertEqual(covered_facts([a,b],{"f":[("p1",1,3)]}),{"f"})

    def test_alternative_fact_groups(self):
        q = {"evidence":[["a","b"],["c"]]}
        self.assertTrue(complete({"c"},q))
        self.assertFalse(complete({"a"},q))

    def test_expired_future_revoked_conflict_audience(self):
        self.assertEqual(eligible([VERIFIED],NOW,None),[VERIFIED])
        for c in [DRAFT, replace(VERIFIED,status="revoked"), replace(VERIFIED,review_due="2026-12-12"), replace(VERIFIED,verified_at="2026-12-14"), replace(VERIFIED,valid_to="2026-12-12"), replace(VERIFIED,audience="special")]:
            self.assertEqual(eligible([c],NOW,None),[])
        self.assertEqual(eligible([VERIFIED,replace(DRAFT,id="conflict",status="conflict")],NOW,None),[])
        special = replace(VERIFIED,audience="special")
        self.assertEqual(eligible([special],NOW,"special"),[special])

    def test_draft_refusal_does_not_call_model(self):
        stub = Stub(None)
        r = ask("альфа", [DRAFT],Config(),stub,today=NOW)
        self.assertEqual(r["type"],"refusal")
        self.assertEqual(stub.calls,0)
        self.assertEqual(r["retrieved_ids"],[])

    def test_requires_audience(self):
        stub = Stub(None)
        r = ask("альфа",[replace(VERIFIED,audience="special")],Config(),stub,today=NOW)
        self.assertEqual(r["type"],"clarification")
        self.assertEqual(stub.calls,0)

    def test_response_sources_from_metadata(self):
        stub = Stub({"type":"answer","answer":"альфа","used_ids":["p1"]})
        r = ask("альфа",[VERIFIED],Config(),stub,today=NOW)
        self.assertEqual(r["type"],"answer")
        self.assertEqual(r["sources"][0]["url"],VERIFIED.source_url)
        self.assertEqual(r["sources"][0]["verified_at"],VERIFIED.verified_at)

    def test_research_marked_and_draft_unchanged(self):
        r = ask("альфа",[DRAFT],Config(),ExtractiveGenerator(),research=True)
        self.assertEqual(r["type"],"answer")
        self.assertTrue(r["research_only"])
        self.assertEqual(r["sources"][0]["status"],"draft")

    def test_invalid_ids_and_urls_are_blocked(self):
        hit = Hit(VERIFIED,1)
        for value in [None, {"type":[],"answer":"ok","used_ids":[]}, {"type":"answer","answer":"ok","used_ids":[]}, {"type":"answer","answer":"ok","used_ids":["fake"]}, {"type":"answer","answer":"https://invalid.org","used_ids":["p1"]}, {"type":"answer","answer":"ok","used_ids":["p1","p1"]}]:
            self.assertEqual(answer_with_hits("x",[hit],Stub(value))["type"],"refusal")

    def test_empty_and_generation_error(self):
        stub = Stub(None)
        self.assertEqual(answer_with_hits("x",[],stub)["type"],"refusal")
        self.assertEqual(stub.calls,0)
        class Broken:
            def generate(self,*a):
                raise TimeoutError()
        self.assertEqual(answer_with_hits("x",[Hit(VERIFIED,1)],Broken())["type"],"error")

    def test_vector_and_bm25_retrieval(self):
        unrelated = replace(DRAFT,id="p2",parent_id="p2",text="кошка собака птица")
        for mode in ["word","char","hybrid","bm25"]:
            with self.subTest(mode=mode):
                search = BM25Search([DRAFT,unrelated]) if mode=="bm25" else VectorSearch([DRAFT,unrelated],mode)
                self.assertEqual(search.search("альфа бета",1)[0].chunk.id,"p1")
                search.close()

    @patch("src.generation.generator.urlopen")
    def test_ollama_adapter_mocked_http(self,mock):
        payload = {"type":"answer","answer":"альфа","used_ids":["p1"]}
        import io
        mock.return_value.__enter__.return_value = io.BytesIO(json.dumps({"message":{"content":json.dumps(payload)}}).encode())
        result = OllamaGenerator().generate("альфа",[Hit(DRAFT,1)])
        self.assertEqual(result,payload)
        request = mock.call_args.args[0]
        self.assertEqual(request.full_url,"http://127.0.0.1:11434/api/chat")
        body = json.loads(request.data)
        self.assertEqual(body["model"],"qwen2.5:1.5b")
        self.assertEqual(json.loads(body["messages"][1]["content"])["fragments"][0]["id"],"p1")

    @unittest.skipUnless(os.environ.get("RAG_PROJECT_ROOT"),"Set RAG_PROJECT_ROOT to run with actual lab-2 input")
    def test_github_snapshot_benchmark(self):
        root = Path(os.environ["RAG_PROJECT_ROOT"])
        parents = load_corpus(root)
        questions, facts = load_gold(root,parents)
        fingerprint = corpus_fingerprint(parents,questions,facts)
        self.assertEqual(fingerprint,"3c76a4d689b09aa7506a0ebb8037ab2daffad1ee35301498cee6440a692306e3")
        self.assertEqual(len(parents),15)
        self.assertEqual(len(questions),12)
        self.assertEqual(len(facts),18)
        self.assertEqual(evaluate(parents,questions,facts,Config(60,2,"word"))["summary"]["complete"],10)
        self.assertEqual(evaluate(parents,questions,facts,Config(60,2,"hybrid"))["summary"]["complete"],12)

    @unittest.skipUnless(os.environ.get("RAG_PROJECT_ROOT"), "Set RAG_PROJECT_ROOT to verify actual lab-2 export")
    def test_original_lab2_export(self):
        from experiments.verify_inputs import verify
        result = verify(Path(os.environ["RAG_PROJECT_ROOT"]))
        self.assertTrue(result["original_prepare_bm25_reproduced_exactly"])
        self.assertTrue(result["csv_matches_original_semantic_export"])
        self.assertEqual(result["statuses"], {"draft": 15})
        self.assertEqual(result["original_comparison"]["fixed"]["broken_blocks"], 2)
        self.assertEqual(result["original_comparison"]["semantic"]["broken_blocks"], 0)

    @unittest.skipUnless(os.environ.get("RAG_PROJECT_ROOT"), "Set RAG_PROJECT_ROOT to verify actual lab-2 export")
    def test_full_original_cards_rebuild(self):
        from experiments.verify_inputs import verify
        from src.rag.corpus import document_paths
        root = Path(os.environ["RAG_PROJECT_ROOT"])
        if {p.stem for p in document_paths(root)} != {c.document_id for c in load_corpus(root)}:
            self.skipTest("Full original document cards required")
        result = verify(root)
        self.assertTrue(result["full_original_prepare_build_verified"])
        self.assertTrue(result["benchmark_fact_offsets_match_original_cards"])
        self.assertEqual(result["document_cards_available"], 11)
        self.assertEqual(len(result["rebuild_sha256_lf"]), 4)
        self.assertEqual(result["rebuild_sha256_lf"]["knowledge.csv"], "455f68406b567d2f8afc7ff9fcc673db3b18ae3d0c3b8f4498886cd9b067029b")

    @unittest.skipUnless(os.environ.get("RAG_PROJECT_ROOT"), "Set RAG_PROJECT_ROOT to verify actual lab-2 export")
    def test_reference_bm25_matches_lab2(self):
        from src.rag.corpus import chunks_dir
        root = Path(os.environ["RAG_PROJECT_ROOT"])
        parents = load_corpus(root)
        questions, facts = load_gold(root, parents)
        run = evaluate(parents, questions, facts, Config(100, 5, "bm25"))
        saved = json.loads((chunks_dir(root)/"comparison.json").read_text(encoding="utf-8-sig"))["semantic"]
        self.assertEqual(run["summary"]["complete"], 12)
        for new, old in zip(run["trials"], saved["trials"]):
            self.assertEqual(new["id"], old["id"])
            self.assertEqual(new["covered_keys"], old["covered"])
            self.assertEqual([x["id"] for x in new["top"]], [x["chunk"] for x in old["top"]])
            self.assertEqual([round(x["score"],6) for x in new["top"]], [x["score"] for x in old["top"]])


if __name__ == "__main__":
    unittest.main()
