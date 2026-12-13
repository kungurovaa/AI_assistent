"""Verify lab-2 originals; rebuild from full cards when available, without changing source files."""
from __future__ import annotations
import argparse
import csv
import importlib.util
import json
import shutil
import tempfile
from collections import Counter
from pathlib import Path
from src.rag.corpus import chunks_dir, data_dir, file_sha256, canonical_sha256, load_corpus, load_gold, document_paths


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify(root: Path):
    path = chunks_dir(root)
    mapping = json.loads(Path(__file__).with_name('evidence_spans.json').read_text(encoding='utf-8'))
    hashes = {name: file_sha256(path / name) for name in mapping['sha256']}
    for name, expected in mapping['sha256'].items():
        require(canonical_sha256(path / name) == expected, f'{name}: snapshot changed')
    # Use the original, hash-checked lab-2 implementation, not a rewritten BM25 formula.
    spec = importlib.util.spec_from_file_location('original_prepare', path / 'prepare.py')
    prepare = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prepare)
    semantic = [json.loads(line) for line in (path/'semantic.jsonl').read_text(encoding='utf-8-sig').splitlines()]
    fixed = [json.loads(line) for line in (path/'fixed.jsonl').read_text(encoding='utf-8-sig').splitlines()]
    questions, facts = load_gold(root, load_corpus(root))
    by_id = {c['chunk_id']:c for c in semantic}
    global_facts = {}
    blocks = {}
    for c in semantic:
        ranges = c['word_ranges']
        require(sum(b-a for a,b in ranges)==len(c['text'].split()), c['chunk_id'])
        require(all(a==prev_b for (_,prev_b),(a,_) in zip(ranges,ranges[1:])), 'Noncontiguous original semantic block')
        blocks.setdefault(c['document_id'], []).append({'start':ranges[0][0], 'end':ranges[-1][1], 'section':c['section'][0]})
    for key, fact in mapping['facts'].items():
        a,b = fact['document_range']; x,y = fact['local_range']; c = by_id[fact['chunk_id']]
        require((a,b) in [tuple(r) for r in c['word_ranges']], key)
        require((c['word_ranges'][0][0]+x,c['word_ranges'][0][0]+y)==(a,b), key)
        require(' '.join(c['text'].split()[x:y])==fact['text'], key)
        require((c['chunk_id'],x,y) in facts[key], key)
        global_facts[key] = (fact['document_id'],a,b)
    require(prepare.export_csv(semantic).encode('utf-8') == (path/'knowledge.csv').read_bytes().replace(b'\r\n',b'\n'), 'CSV differs from semantic JSONL export')
    require(prepare.positions(fixed)==prepare.positions(semantic), 'Different document word coverage')
    saved=json.loads((path/'comparison.json').read_text(encoding='utf-8-sig'))
    actual={name:prepare.score_run(chunks,questions,global_facts,blocks) for name,chunks in [('fixed',fixed),('semantic',semantic)]}
    for name in actual:
        require(actual[name]==saved[name], f'{name}: previous experiment differs')
    require(saved['selected']=='semantic', 'Unexpected selected corpus')
    sources_path = data_dir(root)/'sources.csv'
    with sources_path.open(encoding='utf-8-sig',newline='') as f:
        sources=list(csv.DictReader(f))
    source_ids={r['source_id']:r for r in sources}
    require(len(source_ids)==len(sources),'Duplicate source ID')
    require({c['source_id'] for c in semantic}=={r['source_id'] for r in sources if r['inclusion']=='included'},'Source registry mismatch')
    for c in semantic:
        require(c['source']==source_ids[c['source_id']]['source'],f"Source URL mismatch: {c['chunk_id']}")
    cards = document_paths(root)
    expected_cards = {c['document_id'] for c in semantic}
    full_cards = {p.stem for p in cards} == expected_cards
    rebuilt_hashes = {}
    exact_card_facts = None
    if full_cards:
        # Stage a temporary copy so the unmodified lab-2 builder can use its
        # expected structure, even when downloads are in a flat directory.
        with tempfile.TemporaryDirectory() as temp:
            staged = Path(temp)
            (staged / 'documents').mkdir()
            (staged / 'chunks').mkdir()
            shutil.copyfile(sources_path, staged / 'sources.csv')
            shutil.copyfile(path / 'questions.json', staged / 'chunks/questions.json')
            for card in cards:
                shutil.copyfile(card, staged / 'documents' / card.name)
            previous_root = prepare.ROOT
            try:
                prepare.ROOT = staged
                _, docs, original_questions = prepare.read_inputs()
                require(original_questions == questions, 'Original questions differ')
                original_facts = {}
                for doc in docs:
                    _, _, doc_facts = prepare.layout(doc)
                    original_facts.update(doc_facts)
                require(all(original_facts[key] == span for key, span in global_facts.items()), 'Card evidence offsets differ from snapshot map')
                exact_card_facts = len(original_facts)
                outputs, rebuilt_results = prepare.build()
                require(rebuilt_results == saved, 'Rebuilt comparison differs')
                for rel, content in outputs.items():
                    original = path / Path(rel).name
                    require(content.encode('utf-8') == original.read_bytes().replace(b'\r\n', b'\n'), f'Rebuilt output differs: {rel}')
                    import hashlib
                    rebuilt_hashes[Path(rel).name] = hashlib.sha256(content.encode('utf-8')).hexdigest()
            finally:
                prepare.ROOT = previous_root
    counts=Counter(c['status'] for c in semantic)
    return {
        'verification': 'passed',
        'sha256_raw': {**hashes, 'sources.csv': file_sha256(sources_path)},
        'all_chunk_input_bytes_match_snapshot': hashes == mapping['sha256'],
        'csv_matches_original_semantic_export': True,
        'document_count': len(blocks), 'semantic_chunks': len(semantic), 'fixed_chunks': len(fixed),
        'source_registry_counts': dict(Counter(r['inclusion'] for r in sources)),
        'questions': len(questions), 'question_evidence_keys': len(facts), 'statuses': dict(counts),
        'original_prepare_bm25_reproduced_exactly': True,
        'original_comparison': {name: actual[name]['summary'] for name in actual},
        'negative_control': {name: actual[name]['negative_control'] for name in actual},
        'document_cards_available': len(cards),
        'document_cards_sha256_raw': {p.name: file_sha256(p) for p in cards},
        'full_original_prepare_build_verified': full_cards,
        'rebuild_sha256_lf': rebuilt_hashes,
        'all_card_fact_keys': exact_card_facts,
        'benchmark_fact_offsets_match_original_cards': full_cards,
        'limitation': ('Full rebuild verified; this is a consistency check, not fresh human verification of official sources.' if full_cards else 'Incomplete original cards; verification uses existing semantic/fixed exports and their word ranges, not a full rebuild or fresh source verification.')
    }



def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path.cwd())
    p.add_argument('--out',type=Path)
    args=p.parse_args()
    result=verify(args.root)
    encoded=json.dumps(result,ensure_ascii=False,indent=2)+'\n'
    if args.out:
        args.out.parent.mkdir(parents=True,exist_ok=True)
        args.out.write_text(encoded,encoding='utf-8')
    print(encoded)

if __name__=='__main__':
    main()
