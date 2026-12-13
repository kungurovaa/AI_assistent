"""Read the existing lab-2 export without modifying it."""
from __future__ import annotations
import csv
import hashlib
import json
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path


@dataclass(frozen=True)
class Chunk:
    id: str
    parent_id: str
    text: str
    document_id: str
    topic: str
    source_title: str
    source_url: str
    source_ref: str
    audience: str
    status: str
    verified_at: str = ""
    review_due: str = ""
    valid_from: str = ""
    valid_to: str = ""
    start: int = 0
    end: int = 0
    section: str = ""
    page: str = ""


def chunks_dir(root: Path) -> Path:
    """Accept repository root, data directory, or the uploaded flat export."""
    for path in (root / "chunks", root / "data/chunks", root):
        if (path / "knowledge.csv").is_file():
            return path
    raise FileNotFoundError("Expected chunks/knowledge.csv, data/chunks/knowledge.csv or knowledge.csv")


def data_dir(root: Path) -> Path:
    path = chunks_dir(root)
    return path.parent if path.name == "chunks" else path


def document_paths(root: Path) -> list[Path]:
    """Find original cards in a repository or a flat downloaded export."""
    base = data_dir(root)
    structured = sorted((base / "documents").glob("D*.json"))
    return structured or sorted(base.glob("D[0-9][0-9].json"))


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical_sha256(path: Path) -> str:
    # Git on Windows can convert LF to CRLF on checkout.
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def load_corpus(root: Path) -> list[Chunk]:
    path = chunks_dir(root) / "knowledge.csv"
    chunks = []
    seen = set()
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        required = {"id", "text", "document_id", "topic", "source_title", "source_url", "source_ref", "audience", "status", "verified_at", "review_due"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Missing CSV columns: {required - set(reader.fieldnames or [])}")
        for row in reader:
            rid = row["id"].strip()
            body = " ".join(row["text"].split())
            if not rid or rid in seen or not body:
                raise ValueError(f"Empty or duplicate ID/text at line {reader.line_num}")
            seen.add(rid)
            if row["status"] not in {"draft", "verified", "conflict", "revoked"}:
                raise ValueError(f"Unknown status: {rid}")
            if not row["source_title"].strip() or not row["source_url"].startswith("https://"):
                raise ValueError(f"Invalid source for {rid}")
            chunks.append(Chunk(rid, rid, body, row["document_id"], row["topic"], row["source_title"], row["source_url"], row["source_ref"], row["audience"], row["status"], row["verified_at"], row["review_due"], row.get("valid_from", ""), row.get("valid_to", ""), 0, len(body.split()), row.get("section", ""), row.get("page", "")))
    if not chunks:
        raise ValueError("Empty corpus")
    return chunks


def split_chunks(parents: list[Chunk], size: int) -> list[Chunk]:
    """Fixed non-overlapping windows *within* existing semantic chunks, in words."""
    if size < 1:
        raise ValueError("Chunk size must be positive")
    result = []
    for parent in parents:
        words = parent.text.split()
        for start in range(0, len(words), size):
            end = min(start + size, len(words))
            identifier = parent.id if len(words) <= size else f"{parent.id}:w{start}-{end}"
            result.append(replace(parent, id=identifier, text=" ".join(words[start:end]), start=start, end=end))
    return result


def eligible(chunks: list[Chunk], today: date, audience: str | None, period: date | None = None) -> list[Chunk]:
    """Conservative v1 policy: known conflicting topic blocks that topic; no inferred audience."""
    blocked_topics = {c.topic for c in chunks if c.status == "conflict"}
    target = period or today
    result = []
    for c in chunks:
        if c.status != "verified" or c.topic in blocked_topics:
            continue
        if c.audience != "all" and c.audience != audience:
            continue
        try:
            if not (date.fromisoformat(c.verified_at) <= today <= date.fromisoformat(c.review_due)):
                continue
            if c.valid_from and target < date.fromisoformat(c.valid_from):
                continue
            if c.valid_to and target > date.fromisoformat(c.valid_to):
                continue
        except ValueError:
            continue
        result.append(c)
    return result


def load_gold(root: Path, parents: list[Chunk]):
    """Use full original cards if present; otherwise the checked snapshot map.

    Gold evidence is used only after retrieval, not to build vectors or rank.
    The fallback is bound to the exact uploaded lab-2 data (LF/CRLF accepted).
    """
    import unicodedata
    chunk_path = chunks_dir(root)
    questions = json.loads((chunk_path / "questions.json").read_text(encoding="utf-8-sig"))
    wanted = {k for q in questions for group in q["evidence"] for k in group}
    facts = {}
    doc_paths = document_paths(root)
    expected_docs = {p.document_id for p in parents}
    if {p.stem for p in doc_paths} == expected_docs:
        for path in doc_paths:
            doc = json.loads(path.read_text(encoding="utf-8-sig"))
            for block in doc["blocks"]:
                for part in block["parts"]:
                    key = part["key"]
                    if key not in wanted:
                        continue
                    if key in facts:
                        raise ValueError(f"Duplicate fact key {key}")
                    needle = unicodedata.normalize("NFC", part["text"]).split()
                    hits = []
                    for p in parents:
                        if p.document_id != doc["document_id"]:
                            continue
                        words = p.text.split()
                        for i in range(len(words) - len(needle) + 1):
                            if words[i:i+len(needle)] == needle:
                                hits.append((p.id, i, i+len(needle)))
                    if not hits:
                        raise ValueError(f"Fact {key} cannot be aligned to original semantic CSV; check input version")
                    facts[key] = hits
    else:
        map_path = Path(__file__).resolve().parents[2] / "experiments/evidence_spans.json"
        mapping = json.loads(map_path.read_text(encoding="utf-8"))
        for name in ("knowledge.csv", "questions.json", "semantic.jsonl"):
            if canonical_sha256(chunk_path / name) != mapping["sha256"][name]:
                raise ValueError(f"{name} does not match the verified snapshot; provide original document cards to evaluate a different corpus")
        by_id = {p.id:p for p in parents}
        for key, fact in mapping["facts"].items():
            parent = by_id[fact["chunk_id"]]
            a,b = fact["local_range"]
            if parent.document_id != fact["document_id"] or " ".join(parent.text.split()[a:b]) != fact["text"]:
                raise ValueError(f"Evidence alignment failed: {key}")
            facts[key] = [(parent.id,a,b)]
    if wanted != set(facts) or any(not q["evidence"] for q in questions):
        raise ValueError("Invalid or incomplete evidence map")
    return questions, facts


def corpus_fingerprint(parents: list[Chunk], questions: list[dict], facts: dict) -> str:
    """Hash normalized retrieval text, original IDs, questions, and fact offsets (not file bytes)."""
    data = {"chunks": [(c.id, c.document_id, c.text) for c in parents], "questions": questions, "facts": facts}
    return hashlib.sha256(json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
