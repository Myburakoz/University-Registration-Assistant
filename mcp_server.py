"""MCP server that provides the assistant's three tools.

The assistant starts this server itself, over stdio, and loads the tools through
an MCP client; it contains no tool code itself. You don't run this file yourself.

Tools (all read-only; no tool may register a student or change a record):
- search_regulations(query): passages from the vector store built by index.py,
  each with its document and page (JSON list).
- get_student_record(student_id): the student's record from data/students.json.
- get_course_sections(course_code): the course's Spring 2027 sections from
  data/courses.json.

The two record tools return short labelled plain text instead of a JSON dump:
a 3B model misreads raw JSON (waitlist counts without their capacity, courses
in progress taken for completed ones). The text states facts only; rules and
conclusions come from the regulations.
"""

import json
import re

from langchain_core.vectorstores import InMemoryVectorStore
from langchain_ollama import OllamaEmbeddings
from mcp.server.fastmcp import FastMCP

import config

mcp = FastMCP("harbor_university", log_level="WARNING")

embeddings = OllamaEmbeddings(model=config.EMBED_MODEL, base_url=config.OLLAMA_URL)
store = InMemoryVectorStore.load(str(config.VECTOR_STORE_FILE), embeddings)
student_data = json.loads(config.STUDENTS_FILE.read_text(encoding="utf-8"))
courses_data = json.loads(config.COURSES_FILE.read_text(encoding="utf-8"))
SCHEDULE_TERM = courses_data.get("term", "Spring 2027")

COURSE_CODE_RE = re.compile(r"\b([A-Za-z]{2,5})\s?(\d{3})\b")
STUDENT_ID_RE = re.compile(r"\bS-?\s?\d{4}\b", re.IGNORECASE)
DAY_NAMES = {"M": "Monday", "T": "Tuesday", "W": "Wednesday", "R": "Thursday", "F": "Friday"}


def _student_key(student_id: str) -> str:
    return student_id.strip().upper().replace("-", "").replace(" ", "")


student_dict = {_student_key(s["student_id"]): s for s in student_data["students"]}
course_dict = {c["code"].upper(): c for c in courses_data["courses"]}


def _days(codes: str) -> str:
    names = [DAY_NAMES.get(c, c) for c in codes]
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def _split_meeting(meeting: str) -> tuple[str, str]:
    """'TR 09:30-10:45' -> ('TR', '09:30-10:45')."""
    parts = meeting.split()
    return (parts[0], parts[1]) if len(parts) == 2 else ("", meeting)


# --------------------------------------------------------------------- tools

@mcp.tool()
def search_regulations(query: str) -> str:
    """Search Harbor University's Academic Regulations, Registration Handbook
    and Undergraduate Course Catalogue. Use it for every rule: deadlines and
    dates, course prerequisites and restrictions (majors only, class standing),
    minimum grades, credit limits and overloads, full-time status, class
    standing, probation, holds, waitlists, repeats, pass/fail, refunds.
    Returns a JSON list of passages, each with "document", "page" and "content".
    Use a short keyword query about one topic, e.g. "CS301 prerequisites" or
    "credit overload".
    """
    cleaned = re.sub(r"\s+", " ", STUDENT_ID_RE.sub(" ", query)).strip()
    if not cleaned:
        return "Please give a non-empty search query."

    results = []
    seen: set[str] = set()

    codes = [f"{letters}{digits}".upper() for letters, digits in COURSE_CODE_RE.findall(cleaned)]
    for code in codes:
        for doc in store.similarity_search(
            cleaned, k=2, filter=lambda d, code=code: d.metadata.get("course") == code
        ):
            if doc.id not in seen:
                seen.add(doc.id)
                results.append(doc)

    topic = COURSE_CODE_RE.sub(" ", cleaned).strip(" ,.?!") if codes else cleaned
    if len(re.findall(r"[A-Za-z]{3,}", topic)) == 0:
        topic = cleaned
    for doc in store.similarity_search(topic, k=config.TOP_K + len(results)):
        if len(results) >= config.TOP_K:
            break
        if doc.id not in seen:
            seen.add(doc.id)
            results.append(doc)

    if not results:
        return "No relevant passages found."
    return json.dumps(
        [
            {"document": d.metadata["source"], "page": d.metadata["page"], "content": d.page_content}
            for d in results
        ],
        ensure_ascii=False,
    )


@mcp.tool()
def get_student_record(student_id: str) -> str:
    """Return one student's record by student ID (for example S-1003): program,
    completed courses with final grades, Spring 2027 courses in progress with
    meeting times, current and earned credits, cumulative GPA and holds.
    Contains facts only, no university rules or prerequisites.
    """
    student = student_dict.get(_student_key(student_id))
    if not student:
        return f"No student record found for student ID '{student_id}'."

    attempts: dict[str, int] = {}
    for c in student["completed_courses"]:
        attempts[c["course"]] = attempts.get(c["course"], 0) + 1

    lines = [
        f"Student {student['student_id']} ({student['name']}), program: {student['program']}",
        "",
        "Completed courses (final grades):",
    ]
    seen: dict[str, int] = {}
    for c in student["completed_courses"]:
        seen[c["course"]] = seen.get(c["course"], 0) + 1
        note = ""
        if attempts[c["course"]] > 1:
            note = f" (attempt {seen[c['course']]} of {attempts[c['course']]})"
        lines.append(
            f"- {c['course']} {c['title']}, {c['credits']} credits, {c['term']}: grade {c['grade']}{note}"
        )

    lines += ["", f"Courses in progress this term, {student['current_term']} (NOT completed yet, no grade):"]
    by_day: dict[str, list[str]] = {name: [] for name in DAY_NAMES.values()}
    for e in student["current_enrollment"]:
        days, times = _split_meeting(e["meeting"])
        lines.append(
            f"- {e['course']} section {e['section']} {e['title']}, {e['credits']} credits, "
            f"meets {_days(days)} {times}"
        )
        for code in days:
            if code in DAY_NAMES:
                by_day[DAY_NAMES[code]].append(f"{times} {e['course']}-{e['section']}")

    lines += ["", "Weekly schedule this term:"]
    for day, entries in by_day.items():
        lines.append(f"- {day}: {', '.join(sorted(entries)) if entries else 'no classes'}")

    holds = student["holds"]
    hold_text = "none"
    if holds:
        hold_text = "; ".join(
            f"{h['type']} hold (placed {h.get('placed', '?')}): {h.get('note', '')}".strip() for h in holds
        )
    lines += [
        "",
        f"Current credits (registered this term): {student['current_credits']}",
        f"Earned credits (completed so far): {student['earned_credits']}",
        f"Cumulative GPA: {student['cumulative_gpa']:.2f}",
        f"Holds: {hold_text}",
    ]
    return "\n".join(lines)


@mcp.tool()
def get_course_sections(course_code: str) -> str:
    """Return a course's credits and every section offered this term (Spring
    2027) for a course code such as CS301: meeting days and times, room,
    instructor, free seats and waitlist. Says so when the course is not on this
    term's schedule. Contains no prerequisites or restrictions.
    """
    code = course_code.strip().upper().replace(" ", "")
    course = course_dict.get(code)
    if not course:
        return f"{code} is not on the {SCHEDULE_TERM} schedule: it has no sections this term."

    lines = [f"{course['code']} {course['title']}, {course['credits']} credits. Sections in {SCHEDULE_TERM}:"]
    for s in course["sections"]:
        seats = "FULL (0 free seats)" if s["free_seats"] <= 0 else f"OPEN, {s['free_seats']} free seats"
        wl_state = "waitlist FULL" if s["waitlisted"] >= s["waitlist_capacity"] else "waitlist open"
        lines.append(
            f"- Section {s['section']}: {_days(s['days'])} {s['start']}-{s['end']}, {s['room']}, "
            f"{s['instructor']}. Seats: {seats} ({s['enrolled']} of {s['capacity']} enrolled). "
            f"Waitlist: {s['waitlisted']} of {s['waitlist_capacity']} ({wl_state})."
        )
    return "\n".join(lines)


if __name__ == "__main__":
    mcp.run(transport="stdio")
