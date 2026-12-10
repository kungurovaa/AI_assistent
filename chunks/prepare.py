"""Сборка учебного корпуса МГТУ. Python 3.10+, только стандартная библиотека."""
import argparse
import csv
import hashlib
import io
import json
import math
import re
import statistics
import unicodedata
from collections import Counter
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LIMIT, OVERLAP, TOP = 100, 20, 5
TOPICS = {"certificates", "calendar", "retakes", "practice", "scholarships", "contacts"}
CONTROL = {"id": "N01", "question": "Какого числа у моей группы начинается зимняя сессия?"}
FRAGMENT_FIELDS = "document_id document_title source date document_type department page chunk_id text".split()
COLUMNS = ("id record_type topic question text source_title source_url source_ref audience "
           "status verified_at review_due valid_from valid_to document_id document_title "
           "source_id date document_type department page section chunk_id revision source").split()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def normal(text):
    return " ".join(unicodedata.normalize("NFC", text).split())


def tokens(text):
    return re.findall(r"[^\W_]+", text.casefold().replace("ё", "е"), re.UNICODE)


def encoded(value):
    return json.dumps(value, ensure_ascii=False, indent=2) + "\n"


def read_inputs():
    with (ROOT / "sources.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    sources = {row["source_id"]: row for row in rows}
    require(len(sources) == len(rows), "Повтор ID источника")
    documents, seen_text, keys = [], set(), set()
    for path in sorted((ROOT / "documents").glob("*.json")):
        doc = read_json(path)
        sid = doc["source_id"]
        require(sources[sid]["inclusion"] == "included", f"{sid}: источник исключён")
        require(path.stem == doc["document_id"] and doc["topic"] in TOPICS, str(path))
        require(doc["audience"] and doc["blocks"], f"Пустая карточка {path}")
        review = doc["review"]
        require(review["status"] in {"draft", "verified", "conflict", "revoked"}, str(path))
        checked = date.fromisoformat(doc["source_checked_at"])
        if review["status"] == "verified":
            require(review["reviewer"] and date.fromisoformat(review["verified_at"]) >= checked,
                    f"{path}: не указана содержательная сверка")
        require(0 < doc["review_interval_days"] <= 90, str(path))
        require(bool(sources[sid]["source"].startswith("https://")), f"{sid}: URL")
        all_parts = []
        for block in doc["blocks"]:
            require(block["parts"] and block["section"] and block["heading"], str(path))
            if sources[sid]["document_type"] == "локальный акт":
                require(isinstance(block["page"], int) and block["page"] > 0, f"{path}: лист PDF")
            for part in block["parts"]:
                part["text"] = normal(part["text"])
                key = part["key"]
                require(key not in keys and part["text"], f"Повтор ключа или пустой текст: {key}")
                keys.add(key)
                all_parts.append(part["text"])
        digest = hashlib.sha256(" ".join(all_parts).encode()).hexdigest()
        require(digest not in seen_text, f"Дубликат карточки: {path}")
        seen_text.add(digest)
        documents.append(doc)
    require({d["source_id"] for d in documents} ==
            {s for s, row in sources.items() if row["inclusion"] == "included"},
            "Реестр включённых источников расходится с документами")
    questions = read_json(ROOT / "chunks" / "questions.json")
    require(len(set(q["id"] for q in questions)) == len(questions) == 12, "Нужно 12 уникальных вопросов")
    require(Counter(q["topic"] for q in questions) == {t: 2 for t in TOPICS}, "Темы вопросов")
    for q in questions:
        require(q["evidence"] and all(group and keys.issuperset(group) for group in q["evidence"]), q["id"])
    return sources, documents, questions


def layout(doc):
    """Одна нумерация слов для двух вариантов и для эталонных фактов."""
    words, blocks, facts = [], [], {}
    for original in doc["blocks"]:
        start = len(words)
        words.extend(normal(original["heading"]).split())
        heading_end = len(words)
        parts = []
        for part in original["parts"]:
            first = len(words)
            words.extend(part["text"].split())
            facts[part["key"]] = (doc["document_id"], first, len(words))
            parts.append((first, len(words)))
        blocks.append(dict(start=start, heading_end=heading_end, end=len(words),
                           page=original["page"], section=original["section"], parts=parts))
    return words, blocks, facts


def fixed_windows(words):
    start = 0
    while start < len(words):
        end = min(start + LIMIT, len(words))
        yield [(start, end)]
        if end == len(words):
            break
        start = end - OVERLAP


def semantic_windows(words, blocks):
    """Заголовок и последовательные смысловые единицы; длинный пункт режется по предложениям."""
    for block in blocks:
        heading = (block["start"], block["heading_end"])
        capacity = LIMIT - (heading[1] - heading[0])
        require(capacity > 0, "Заголовок занимает всё окно")
        used = 0
        intervals = [heading]
        for first, last in block["parts"]:
            while first < last:
                if last - first <= capacity:
                    end = last
                else:
                    boundary = min(last, first + capacity)
                    stops = [i + 1 for i in range(first, boundary) if re.search(r"[.!?][»)]?$", words[i])]
                    end = stops[-1] if stops else boundary
                if used + end - first > capacity:
                    yield intervals
                    intervals, used = [heading], 0
                intervals.append((first, end))
                used += end - first
                first = end
        yield intervals


def make_chunks(strategy, doc, source, words, blocks):
    windows = fixed_windows(words) if strategy == "fixed" else semantic_windows(words, blocks)
    for spans in windows:
        touched = [b for b in blocks if any(a < b["end"] and z > b["start"] for a, z in spans)]
        sections = list(dict.fromkeys(b["section"] for b in touched))
        pages = list(dict.fromkeys(b["page"] for b in touched if b["page"] is not None))
        content = " ".join(" ".join(words[a:z]) for a, z in spans)
        fingerprint = hashlib.sha256(encoded([content, sections, pages, spans]).encode()).hexdigest()[:16]
        cid = f"{doc['document_id']}-{strategy}-{fingerprint}"
        reviewed = doc["review"]["verified_at"]
        due = str(date.fromisoformat(reviewed) + timedelta(days=doc["review_interval_days"])) if reviewed else ""
        yield dict(chunk_id=cid, document_id=doc["document_id"], document_title=doc["document_title"],
                   source_id=doc["source_id"], source=source["source"], source_title=source["document_title"],
                   date=source["date"], revision=source["date_kind_or_revision"],
                   document_type=source["document_type"], department=source["department"], page=pages,
                   section=sections, text=content, word_ranges=spans, topic=doc["topic"], audience=doc["audience"],
                   status=doc["review"]["status"], verified_at=reviewed, review_due=due,
                   source_checked_at=doc["source_checked_at"], obtained_at=source["obtained_at"],
                   source_ref=f"documents/{doc['document_id']}.json")


def positions(chunks):
    return {(c["document_id"], i) for c in chunks for a, z in c["word_ranges"] for i in range(a, z)}


def score_run(chunks, questions, facts, blocks_by_doc):
    texts = [Counter(tokens(c["text"])) for c in chunks]
    lengths = [sum(counts.values()) for counts in texts]
    avg = statistics.mean(lengths)
    df = Counter(term for counts in texts for term in counts)
    trials = []
    for question in [*questions, CONTROL]:
        query = set(tokens(question["question"]))
        scores = []
        for c, counts, length in zip(chunks, texts, lengths):
            score = 0.0
            for term in sorted(query.intersection(counts)):
                idf = math.log1p((len(texts) - df[term] + 0.5) / (df[term] + 0.5))
                tf = counts[term]
                score += idf * tf * 2.5 / (tf + 1.5 * (0.25 + 0.75 * length / avg))
            if score > 0:
                scores.append((score, c))
        scores.sort(key=lambda pair: (-pair[0], pair[1]["chunk_id"]))
        top = scores[:TOP]
        ranking = [dict(chunk=c["chunk_id"], score=round(s, 6)) for s, c in top]
        if question["id"] == CONTROL["id"]:
            control = dict(**CONTROL, top=ranking, expected="Нужен график программы, группы и года")
            continue
        found = positions([c for _, c in top])
        def covered(key):
            doc, a, z = facts[key]
            return all((doc, i) in found for i in range(a, z))
        groups = question["evidence"]
        covered_keys = sorted({key for group in groups for key in group if covered(key)})
        trials.append(dict(id=question["id"], complete=any(set(g) <= set(covered_keys) for g in groups),
                           covered=covered_keys,
                           top=ranking))
    broken = []
    for doc, blocks in blocks_by_doc.items():
        sets = [positions([c]) for c in chunks if c["document_id"] == doc]
        for block in blocks:
            required = {(doc, i) for i in range(block["start"], block["end"])}
            if not any(required <= span for span in sets):
                broken.append(dict(document=doc, section=block["section"], start=block["start"]))
    sizes = [len(c["text"].split()) for c in chunks]
    summary = dict(count=len(chunks), words_min=min(sizes), words_median=statistics.median(sizes),
                   words_mean=round(statistics.mean(sizes), 2), words_max=max(sizes),
                   complete=sum(t["complete"] for t in trials), broken_blocks=len(broken))
    return dict(summary=summary, broken=broken, trials=trials, negative_control=control)


def export_csv(chunks):
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=COLUMNS, lineterminator="\n")
    writer.writeheader()
    for c in chunks:
        row = {name: c.get(name, "") for name in COLUMNS}
        row.update(id=c["chunk_id"], record_type="fragment", source_url=c["source"],
                   section=" | ".join(c["section"]), page=",".join(map(str, c["page"])))
        writer.writerow(row)
    return output.getvalue()


def build():
    sources, docs, questions = read_inputs()
    chunks = {"fixed": [], "semantic": []}
    all_blocks, facts = {}, {}
    for doc in docs:
        words, blocks, doc_facts = layout(doc)
        did = doc["document_id"]
        all_blocks[did] = blocks
        facts.update(doc_facts)
        for method in chunks:
            batch = list(make_chunks(method, doc, sources[doc["source_id"]], words, blocks))
            require(positions(batch) == {(did, i) for i in range(len(words))}, f"Потеря текста в {did}")
            require(all(0 < len(c["text"].split()) <= LIMIT for c in batch), f"Размер окна в {did}")
            chunks[method].extend(batch)
    results = {m: score_run(items, questions, facts, all_blocks) for m, items in chunks.items()}
    def preference(method):
        s = results[method]["summary"]
        return s["complete"], -s["broken_blocks"], method == "semantic"
    winner = max(results, key=preference)
    results["selected"] = winner
    outputs = {f"chunks/{m}.jsonl": "".join(json.dumps(c, ensure_ascii=False) + "\n" for c in items)
               for m, items in chunks.items()}
    outputs["chunks/comparison.json"] = encoded(results)
    outputs["chunks/knowledge.csv"] = export_csv(chunks[winner])
    exported = list(csv.DictReader(io.StringIO(outputs["chunks/knowledge.csv"])))
    require(len(exported) == len(chunks[winner]), "Количество строк в CSV")
    for row, chunk in zip(exported, chunks[winner]):
        for field in FRAGMENT_FIELDS:
            expected = ",".join(map(str, chunk["page"])) if field == "page" else chunk[field]
            require(row[field] == expected, f"{chunk['chunk_id']}: поле {field} изменилось при экспорте")
    for m, items in chunks.items():
        require(all(c.keys() >= set(FRAGMENT_FIELDS) for c in items), f"Нет обязательного поля в {m}")
        require(len({c["chunk_id"] for c in items}) == len(items), f"Повтор ID в {m}")
    return outputs, results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Сравнить вычисленные файлы с сохранёнными")
    args = parser.parse_args()
    outputs, results = build()
    for name, content in outputs.items():
        path = ROOT / name
        data = content.encode("utf-8")
        if args.check:
            require(path.is_file() and path.read_bytes().replace(b"\r\n", b"\n") == data, f"Отличается {name}")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        print(hashlib.sha256(data).hexdigest(), name)
    print("Selected:", results["selected"])
    for method in ("fixed", "semantic"):
        print(method, results[method]["summary"])


if __name__ == "__main__":
    main()
