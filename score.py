"""Score answers.jsonl against the expected key facts, sources and tools.

    python score.py                                   # answers.jsonl vs data/expected.csv
    python score.py answers.jsonl data/expected.csv --csv scores.csv

For each question it reports:
- facts:   how many of the key facts appear in the answer text;
- correct: whether all key facts appear;
- sources: how many of the expected (document, page) sources were cited;
- tools:   how many of the expected tools were used.

Matching is automatic and deliberately simple, so it makes mistakes in both
directions. Read the answers it marks as wrong before you trust a number; a
miss you checked by hand and explain is worth more in the report than a score.

The instructors grade the hidden questions with this same matching code.
"""

import argparse
import csv
import json
import re
import sys
from pathlib import Path

MONTHS = {m: i for i, m in enumerate(
    ["january", "february", "march", "april", "may", "june", "july",
     "august", "september", "october", "november", "december"], start=1)}
MONTHS.update({m[:3]: i for m, i in list(MONTHS.items())})
DAYS = {"m": "monday", "t": "tuesday", "w": "wednesday", "r": "thursday", "f": "friday"}
STOPWORDS = {"a", "an", "the", "of", "in", "on", "to", "for", "and", "or", "is", "are", "with", "by",
             "only", "this", "that", "be", "after", "from", "at", "per", "each", "you", "your"}
NEGATIVE = r"\b(no|not|cannot|can't|can not|unable|ineligible|isn't|aren't|won't|don't|doesn't)\b"
POSITIVE = r"\b(yes|can|eligible|allowed|may|able|possible|permitted)\b"
NOT_FOUND = (r"(not (contain|include|mention|cover|state|specif|provide|list|available|found|in )|no information"
             r"|(do|does|did)n'?t (contain|include|mention|cover|say|have|list|specify)|could ?n[o']t find"
             r"|unable to find|cannot find|can't find|not able to find|no (mention|record|details?|data)"
             r"|don't have (that|this|any)|outside (the|my)|not something i)")


# ------------------------------------------------------------------ normalizing

def _date_iso(day: str, month: str, year: str | None) -> str:
    return f"{year or '2027'}-{MONTHS[month[:3].lower()]:02d}-{int(day):02d}"


def normalize(text: str) -> str:
    """Lower-case text with dates, times, days and dashes in one canonical form."""
    t = text.replace("–", "-").replace("—", "-").replace("−", "-")
    month = r"(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
    weekday = r"(?:(?:mon|tues?|wed(?:nes)?|thu(?:rs)?|fri|sat(?:ur)?|sun)(?:day)?,?\s+)?"
    # "Friday, 29 January 2027" / "29 Jan" / "January 29, 2027" / "Jan 29th" -> 2027-01-29
    t = re.sub(weekday + r"(\d{1,2})(?:st|nd|rd|th)?\s+(?:of\s+)?" + month + r"\.?,?(?:\s+(\d{4}))?",
               lambda m: _date_iso(m[1], m[2], m[3]), t, flags=re.I)
    t = re.sub(weekday + month + r"\.?\s+(\d{1,2})(?:st|nd|rd|th)?,?(?:\s+(\d{4}))?",
               lambda m: _date_iso(m[2], m[1], m[3]), t, flags=re.I)
    # 12-hour times -> 24-hour: "4:00 PM", "4 pm", "4:00pm" -> 16:00
    def to24(m):
        h, mins, ampm = int(m[1]), m[2] or "00", m[3].lower()
        h = h % 12 + (12 if ampm.startswith("p") else 0)
        return f"{h:02d}:{mins}"
    def range24(m):  # "4:00-5:15 PM": the suffix applies to both ends unless that puts the start after the end
        end = to24(re.match(r"(\d{1,2})(?::(\d{2}))?\s*(\w)", f"{m[3]}:{m[4] or '00'} {m[5]}"))
        start = to24(re.match(r"(\d{1,2})(?::(\d{2}))?\s*(\w)", f"{m[1]}:{m[2] or '00'} {m[5]}"))
        if start > end:
            start = f"{int(m[1]):02d}:{m[2] or '00'}"
        return f"{start}-{end}"
    t = re.sub(r"\b(\d{1,2})(?::(\d{2}))?\s*-\s*(\d{1,2})(?::(\d{2}))?\s*([ap])\.?m\.?\b", range24, t, flags=re.I)
    t = re.sub(r"\b(\d{1,2})(?::(\d{2}))?\s*([ap])\.?m\.?\b", to24, t, flags=re.I)
    t = re.sub(r"\b(\d):(\d{2})\b", r"0\1:\2", t)  # 9:30 -> 09:30
    # Meeting-day codes (only when written in capitals) -> day names
    t = re.sub(r"\b(MWF|MW|WF|TR|TTh)\b", lambda m: " ".join(DAYS[c] for c in m[1].lower().replace("th", "r")), t)
    t = re.sub(r"\bthurs?\.?\b|\bthu\b", "thursday", t, flags=re.I)
    t = re.sub(r"\b(\d+)\.(\d*?)0+\b", lambda m: f"{m[1]}.{m[2]}" if m[2] else m[1], t)  # 3.50 -> 3.5, 2.00 -> 2
    t = re.sub(r"\btues?\.?\b", "tuesday", t, flags=re.I)
    t = re.sub(r"\s*percent\b", "%", t, flags=re.I)
    t = re.sub(r"(\d)\s+%", r"\1%", t)
    t = re.sub(r"\b([a-z]{2,5})\s?(\d{3})\b", lambda m: (m[1] + m[2]).lower(), t, flags=re.I)  # CS 301 -> cs301
    return re.sub(r"\s+", " ", t.lower())


def _tokens(text: str) -> list[str]:
    return re.findall(r"\d{4}-\d{2}-\d{2}|\d{2}:\d{2}|\d+(?:\.\d+)?%?|[a-z]+\d+|[a-z][a-z'+-]*", text)


def _stem(word: str) -> str:
    return word[:-1] if len(word) > 3 and word.endswith("s") and not word.endswith("ss") else word


# -------------------------------------------------------------------- matching

def verdict(answer: str) -> str | None:
    """'yes' or 'no': the first sentence with a yes/no cue decides, and a negative cue wins within it."""
    for sentence in re.split(r"(?<=[.!?:])\s+|\n+", answer.lower()):
        if re.search(NEGATIVE, sentence):
            return "no"
        if re.search(POSITIVE, sentence):
            return "yes"
    return None


def fact_found(fact: str, answer: str) -> bool:
    """Does `answer` state `fact`? See the module docstring for the limits of this."""
    f = fact.strip()
    cue = re.match(r"(yes|no)\b,?\s*(.*)", f, flags=re.I)
    if cue:  # "Yes", "No", or "Yes, with advisor approval": check the verdict and the rest separately
        if verdict(answer) != cue[1].lower():
            return False
        return fact_found(cue[2], answer) if cue[2] else True
    if f.lower().startswith("the documents and records do not contain"):
        return bool(re.search(NOT_FOUND, answer.lower()))

    na, nf = normalize(answer), normalize(f)
    if nf in na:
        return True
    answer_tokens = set(_tokens(na))
    answer_stems = {_stem(w) for w in answer_tokens}
    anchors = [t for t in _tokens(nf) if re.search(r"\d", t)]
    # Letter grades (A, B+, C-, D, F) next to a course code or the word "grade"
    grades = re.findall(r"(?<![\w+-])([A-DF][+-]?)(?![\w+-])", re.sub(r"\bsection [A-Z]\b", "", f))
    if not all(a in answer_tokens for a in anchors):
        return False
    if not all(re.search(rf"(?<![\w+-]){re.escape(g)}(?![\w+])", answer) for g in grades):
        return False
    if anchors:  # numbers, codes, dates and times carry the fact; wording may vary
        return True
    words = [_stem(w) for w in _tokens(nf) if w not in STOPWORDS and len(w) > 1]
    return all(w in answer_stems for w in words)


def _doc_key(name: str) -> str:
    return Path(str(name)).name.lower().removesuffix(".pdf")


def parse_sources(cell: str) -> list[tuple[str, int]]:
    out = []
    for part in filter(None, (p.strip() for p in cell.split(";"))):
        doc, page = part.rsplit(":", 1)
        out.append((_doc_key(doc), int(page)))
    return out


def cited_sources(record: dict) -> set[tuple[str, int]]:
    out = set()
    for s in record.get("sources") or []:
        try:
            out.add((_doc_key(s["document"]), int(s["page"])))
        except (KeyError, TypeError, ValueError):
            continue
    return out


def score_one(expected: dict, record: dict | None) -> dict:
    facts = [f.strip() for f in expected["key_facts"].split(";") if f.strip()]
    want_sources = parse_sources(expected.get("expected_sources", ""))
    want_tools = [t.strip() for t in expected.get("expected_tools", "").split(";") if t.strip()]
    if record is None:
        return dict(question_id=expected["question_id"], category=expected.get("category", ""), answered=False,
                    facts_found=0, facts_total=len(facts), correct=False, missing_facts="; ".join(facts),
                    sources_cited=0, sources_total=len(want_sources), tools_used=0, tools_total=len(want_tools))
    answer = str(record.get("answer", ""))
    found = [f for f in facts if fact_found(f, answer)]
    cited = cited_sources(record)
    used = set(record.get("tools_used") or [])
    return dict(
        question_id=expected["question_id"], category=expected.get("category", ""), answered=True,
        facts_found=len(found), facts_total=len(facts), correct=len(found) == len(facts),
        missing_facts="; ".join(f for f in facts if f not in found),
        sources_cited=sum(1 for s in want_sources if s in cited), sources_total=len(want_sources),
        tools_used=sum(1 for t in want_tools if t in used), tools_total=len(want_tools),
    )


def load_answers(path: Path) -> dict:
    records = {}
    for n, line in enumerate(path.read_text().splitlines(), start=1):
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
            records[str(rec["question_id"])] = rec
        except (json.JSONDecodeError, KeyError) as e:
            print(f"warning: {path.name} line {n} skipped ({e})", file=sys.stderr)
    return records


def score_file(answers_path: Path, expected_path: Path) -> list[dict]:
    answers = load_answers(answers_path)
    with open(expected_path, newline="") as f:
        return [score_one(row, answers.get(row["question_id"])) for row in csv.DictReader(f)]


def summary(rows: list[dict]) -> str:
    n = len(rows)
    correct = sum(r["correct"] for r in rows)
    facts = sum(r["facts_found"] for r in rows), sum(r["facts_total"] for r in rows)
    src = sum(r["sources_cited"] for r in rows), sum(r["sources_total"] for r in rows)
    tools = sum(r["tools_used"] for r in rows), sum(r["tools_total"] for r in rows)
    pct = lambda a, b: f"{100 * a / b:.0f}%" if b else "n/a"  # noqa: E731
    return (f"correct answers: {correct}/{n} ({pct(correct, n)})\n"
            f"key facts found: {facts[0]}/{facts[1]} ({pct(*facts)})\n"
            f"sources cited:   {src[0]}/{src[1]} ({pct(*src)})\n"
            f"expected tools:  {tools[0]}/{tools[1]} ({pct(*tools)})")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("answers", nargs="?", default="answers.jsonl")
    ap.add_argument("expected", nargs="?", default="data/expected.csv")
    ap.add_argument("--csv", help="also write per-question scores to this CSV file")
    args = ap.parse_args()

    answers_path, expected_path = Path(args.answers), Path(args.expected)
    if not answers_path.exists():
        sys.exit(f"{answers_path} not found. Run batch mode first: uv run python batch.py data/questions.csv")
    if not expected_path.exists():
        sys.exit(f"{expected_path} not found. Run score.py from the repository folder.")
    if not load_answers(answers_path):
        sys.exit(f"{answers_path} has no answers to score.")

    rows = score_file(answers_path, expected_path)
    for r in rows:
        mark = "ok  " if r["correct"] else ("--  " if not r["answered"] else "miss")
        line = (f"{mark} {r['question_id']:<5} facts {r['facts_found']}/{r['facts_total']}  "
                f"sources {r['sources_cited']}/{r['sources_total']}  tools {r['tools_used']}/{r['tools_total']}")
        if r["missing_facts"] and r["answered"]:
            line += f"  missing: {r['missing_facts']}"
        print(line)
    print()
    print(summary(rows))
    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
