"""Exact schedule lookup: verified complete day, never a vector top-k."""
from __future__ import annotations
import csv
import json
import re
from dataclasses import dataclass
from datetime import date, timedelta, time
from pathlib import Path
from src.rag.pipeline import result

COLUMNS = ["Начало", "Окончание", "Дисциплина", "Вид занятия", "Преподаватель", "Место"]
GROUP = re.compile(r"\b[А-ЯA-Z][А-ЯA-Z0-9]{1,14}-\d{2,4}\b", re.I)
SUBGROUP = re.compile(r"\bподгрупп\w*\s*(?:№\s*)?([1-9]\d?)\b|\b([1-9]\d?)\s*(?:-я|-ая)?\s+подгрупп\w*", re.I)
ISO = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
DMY = re.compile(r"\b\d{1,2}\.\d{1,2}\.\d{4}\b")


@dataclass(frozen=True)
class Params:
    group: str | None = None
    day: date | None = None
    subgroup: str | None = None


def parse_params(question, today, previous=None):
    previous = previous or Params()
    groups = {g.upper() for g in GROUP.findall(question)}
    subgroups = {a or b for a,b in SUBGROUP.findall(question)}
    days = {date.fromisoformat(x) for x in ISO.findall(question)}
    days.update(date(int(y), int(m), int(d)) for d,m,y in (x.split('.') for x in DMY.findall(question)))
    days.update(today + timedelta(days=n) for word,n in (("сегодня",0),("завтра",1),("послезавтра",2)) if re.search(r"\b"+word+r"\b",question,re.I))
    if max(len(groups),len(subgroups),len(days)) > 1:
        raise ValueError("Укажите одну группу, одну подгруппу и одну дату.")
    group = next(iter(groups), previous.group)
    day = next(iter(days), previous.day)
    subgroup = next(iter(subgroups), previous.subgroup if group == previous.group else None)
    return Params(group, day, subgroup)


def is_parameter_reply(text):
    # A pending schedule may accept just a group, date, and/or subgroup, not
    # arbitrary questions from a different topic. Match the entire remainder.
    stripped = GROUP.sub("", text)
    stripped = ISO.sub("", stripped)
    stripped = DMY.sub("", stripped)
    stripped = SUBGROUP.sub("", stripped)
    stripped = re.sub(r"\b(?:группа|группы|на|за|сегодня|завтра|послезавтра)\b", "", stripped, flags=re.I)
    return bool(text.strip()) and not re.sub(r"[\s,.;:!?]+", "", stripped)


class ScheduleStore:
    def __init__(self, rows=(), manifests=(), *, demo=False):
        self.rows = tuple(dict(r) for r in rows)
        self.manifests = tuple(dict(m) for m in manifests)
        self.demo = demo
        ids = [r["id"] for r in self.rows]
        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate schedule IDs")
        keys = [(m["group"],m["subgroup"],m["date"]) for m in self.manifests]
        if len(set(keys)) != len(keys):
            raise ValueError("Duplicate completeness manifests")

    @classmethod
    def from_demo(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("synthetic") is not True:
            raise ValueError("Demo data must be explicitly synthetic")
        return cls(data["rows"], data["complete_days"], demo=True)

    @classmethod
    def from_csv(cls, path, manifest_path):
        with Path(path).open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        if manifest.get("synthetic") is not False:
            raise ValueError("Non-demo input requires explicit synthetic=false and human verification")
        return cls(rows, manifest["complete_days"])

    def search(self, p, today, research=False):
        base = {"research_only": research, "synthetic_schedule": self.demo, "retrieved_ids": []}
        def stop(kind,text): return result(kind,text,**base)
        if self.demo and not research:
            return stop("refusal", "R-01: тестовое расписание недоступно в обычном режиме.")
        if not p.group or not p.day:
            missing = "группу и дату" if not p.group and not p.day else "группу" if not p.group else "дату"
            return stop("clarification", f"Уточните {missing} для расписания.")
        same = [r for r in self.rows if r["group"].strip().upper() == p.group and r["date"] == p.day.isoformat()]
        groups = {r["subgroup"] for r in same if r["subgroup"] != "all"}
        if groups and p.subgroup is None:
            return stop("clarification", "Уточните номер подгруппы.")
        subgroup = p.subgroup or "all"
        rows = [r for r in same if r["subgroup"] in {"all",subgroup}]
        manifest = next((m for m in self.manifests if m["group"].upper()==p.group and m["subgroup"]==subgroup and m["date"]==p.day.isoformat()),None)
        if not rows or not manifest or manifest.get("complete") is not True or set(manifest.get("record_ids",[])) != {r["id"] for r in rows}:
            return stop("refusal", "R-01: нет подтверждённого полного расписания для этой группы, подгруппы и даты.")
        if any(r["status"] == "conflict" for r in rows):
            return stop("refusal", "R-03: конфликт расписания.")
        try:
            # Schedule requires same-day review in original requirements.
            if any(r["status"]!="verified" or date.fromisoformat(r["verified_at"]) != today or date.fromisoformat(r["review_due"]) != today for r in rows):
                return stop("refusal", "R-02: расписание не сверено на день использования.")
            if any(not r["source_title"] or not (r.get("source_url", "").startswith("https://") or (r.get("source_ref") and not Path(r["source_ref"]).is_absolute() and ".." not in Path(r["source_ref"]).parts)) for r in rows):
                return stop("refusal", "R-01: не указан допустимый источник расписания.")
            free = [r for r in rows if r["entry_type"]=="no_classes"]
            lessons = [r for r in rows if r["entry_type"]=="lesson"]
            if len(free)+len(lessons)!=len(rows) or (free and lessons) or len(free)>1:
                return stop("refusal", "R-03: несовместимые записи расписания.")
            if any(r.get(k) for r in free for k in ("start_time","end_time","subject")):
                return stop("refusal", "R-03: некорректная запись свободного дня.")
            def interval(r):
                if not re.fullmatch(r"\d{2}:\d{2}",r["start_time"]) or not re.fullmatch(r"\d{2}:\d{2}",r["end_time"]):
                    raise ValueError("time")
                a,b=time.fromisoformat(r["start_time"]),time.fromisoformat(r["end_time"])
                if a>=b or not r["subject"]: raise ValueError("interval")
                return a,b
            lessons.sort(key=lambda r: (interval(r)[0],r["id"]))
            if any(interval(a)[1]>interval(b)[0] for a,b in zip(lessons,lessons[1:])):
                return stop("refusal", "R-03: занятия пересекаются.")
        except (ValueError, KeyError, TypeError):
            return stop("refusal", "R-01: некорректные данные расписания.")
        ordered = lessons or free
        header = f"{p.group}, подгруппа {subgroup}, {p.day.isoformat()} (Asia/Yekaterinburg, UTC+5)"
        if self.demo: header = "ТЕСТОВЫЕ ДАННЫЕ. " + header
        sources = [{"id":r["id"],"title":r["source_title"],"url":r.get("source_url",""),"source_ref":r.get("source_ref",""),"verified_at":r["verified_at"]} for r in ordered]
        table = [[r["start_time"],r["end_time"],r["subject"],r.get("lesson_type") or "не указано",r.get("teacher") or "не указано",r.get("location") or "не указано"] for r in lessons]
        return {**base, "type":"answer", "answer":header + (". Занятий нет." if free else ". Расписание:"), "header":header,"columns":COLUMNS,"table":table,"no_classes":bool(free),"sources":sources,"retrieved_ids":[r["id"] for r in ordered]}
