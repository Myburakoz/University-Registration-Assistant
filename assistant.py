"""The assistant, shared by chat.py and batch.py (requirement 1).

- One system prompt for both modes. The only difference is one short
  paragraph on a missing student ID (chat can ask back, batch cannot).
- Starts the MCP server over stdio, keeps one session open for the whole run
  and loads the three tools from it.
- Runs the tool loop itself (requirement 2): call the model with the tools
  bound, run the tool calls it asks for, repeat until a reply has no tool
  calls or MAX_ROUNDS is reached.
- Two guards inside the loop, both general (they depend on student-ID and
  course-code patterns and on which tools were called, never on a question's
  wording or id):
  * coverage check: a reply without tool calls is refused (at most
    MAX_NUDGES times per question) when the question names a student ID or a
    course code whose tool was not called, when it asks about a rule and the
    regulations were not searched, or when the reply writes a tool call as
    text. The model then gets a short note saying what is missing and must
    call the tools itself;
  * student-ID guard: get_student_record is only run for an ID the user
    actually typed in this conversation.
- Chat memory: when a turn ends, its tool calls and tool results are dropped
  from the history (the question and the answer stay), and the oldest turns
  are dropped when the history gets too long for NUM_CTX.
- For batch mode, each question's result carries the answer, the tools used,
  the sources (document and page of every passage search_regulations
  returned) and the tokens.
"""

import asyncio
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
import json
import re
import sys
from typing import Any, Callable

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools
from langchain_ollama import ChatOllama
from pydantic import BaseModel

import config

MCP_SERVER_NAME = "harbor"
MCP_SERVER_PATH = config.ROOT / "mcp_server.py"

MAX_NUDGES = 3  # coverage-check refusals per question; MAX_ROUNDS stays the hard limit
ASK_FOR_ID = "ask the user for their student ID"
MAX_SEARCHES = 5  # search_regulations calls per question; more only fill the context window
HISTORY_BUDGET_TOKENS = int(config.NUM_CTX * 0.25)  # earlier turns kept in chat memory
HISTORY_ANSWER_CHARS = 300  # longest earlier answer kept in chat memory
HISTORY_TURNS = 3  # earlier question/answer pairs kept in chat memory

# ---------------------------------------------------------------------------
# System prompt (one prompt, two short mode paragraphs)
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are Harbor University's academic registration assistant. You answer students' registration questions like an academic advisor, using only what the tools return. You are read-only: you cannot register, drop or change anything.

Facts about today:
- Today is 11 January 2027. "This term" is Spring 2027, which has not started yet.
- Courses listed as in progress this term are NOT completed: they have no grade and do not satisfy prerequisites.
- Use earned credits, not current credits, for class standing. Current credits are the credits registered this term.
- Letter grades from best to worst: A, A-, B+, B, B-, C+, C, D, F. "C or better" means A to C. D and F are below C.

Tools:
- get_student_record(student_id): the student's program, completed courses with grades, courses in progress this term with meeting times, weekly schedule, current and earned credits, GPA and holds.
- get_course_sections(course_code): the course's credits and its sections this term with days, times, free seats and waitlist. It also says when a course is not offered this term.
- search_regulations(query): passages from the regulations, the registration handbook and the course catalogue, each with its document and page. Rules, dates, prerequisites, restrictions, credit limits, holds, waitlists, repeats, pass/fail and refunds are ONLY found here.

Gather the information before you answer:
1. A question about a student whose ID was given: call get_student_record with that ID.
2. A question that names a course code: call get_course_sections for it.
3. Any rule: call search_regulations with short queries, one topic each, for example "CS301 prerequisites", "credit limit", "academic probation", "holds", "waitlist", "repeating courses", "pass/fail", "full-time status", "class standing". For whether a student can take or add a course, search the course's prerequisites and restrictions, and also each topic the record raises (a hold, a GPA below 2.00, a full section).
4. Call tools directly, with no text before or between the calls. Never write a tool call as text.

How to decide:
- Compare each rule with the student's data: what the rule requires, what the record shows, met or not met.
- Prerequisites: only completed courses with the minimum grade count.
- Restrictions: compare the student's program and earned credits with the restriction.
- Holds: check what the regulations say a hold blocks.
- Credit limits: write current credits + the new course's credits = total, then compare the total with the limit that applies to this student.
- Seats: a FULL section has no seat; give its waitlist as "x of y".
- Schedule: compare the section's days and times with the student's weekly schedule. Two classes conflict when they meet on the same day and their times overlap. Name the conflicting course and section.
- Check every requirement. If any requirement is not met, the answer is No: list every reason.

How to answer:
- A yes/no question: the first word is Yes or No. Otherwise answer directly.
- Give exact values from the tool results: grades with their course, credits, GPA, and dates as written (for example "Friday, 29 January 2027").
- State the conditions and exceptions attached to a rule, not only its main number.
- Cite each rule with the file name and page of the passage it comes from, for example (registration-handbook.pdf, page 3). Use only files and pages returned by search_regulations.
- If the tool results do not contain the answer, say: "The documents and records do not contain this information." Never guess, and never give a related date or number instead.
- Be short and clear: a few sentences or bullet points."""

CHAT_MODE = """Conversation mode:
- If a question is about the user's own record or eligibility (for example "Can I take CS301?", "What is my GPA?") and no student ID (like S-1234) has been given in this conversation, do not call any tool: ask for their student ID.
- General rule questions (deadlines, limits, policies) do not need a student ID.
- Once a student ID has been given, use it for the rest of the conversation."""

BATCH_MODE = """Answering mode:
- Each question is answered once, with no follow-up. Never ask a question back.
- If a question needs a student's record but gives no student ID, answer the general rule and say that a student ID is needed for the personal part."""

CHAT_SYSTEM_PROMPT = f"{SYSTEM_PROMPT}\n\n{CHAT_MODE}"
BATCH_SYSTEM_PROMPT = f"{SYSTEM_PROMPT}\n\n{BATCH_MODE}"

# ---------------------------------------------------------------------------
# Patterns used by the guards (general, never tied to one question)
# ---------------------------------------------------------------------------

TOOL_NAMES = ("search_regulations", "get_student_record", "get_course_sections")
STUDENT_ID_RE = re.compile(r"\bS-?\s?\d{4}\b", re.IGNORECASE)
COURSE_CODE_RE = re.compile(r"\b([A-Z]{2,5})\s?(\d{3})\b")
FIRST_PERSON_RE = re.compile(r"\b(i|i'm|im|me|my|mine|myself)\b", re.IGNORECASE)
# With a student ID known from earlier turns, a later question is about that
# student only when it asks about them ("Can I ...", "Am I ...", "my GPA"),
# not when it merely says "I" ("What grade do I need in a prerequisite?").
ABOUT_ME_RE = re.compile(
    r"\b(can|could|may|am|did|have|will|would|should) i\b|\bdo i have\b|\bmy\b|\bme\b|\bi'?m\b",
    re.IGNORECASE,
)
FOLLOW_UP_RE = re.compile(r"^\s*(and|also|what about|how about|and what about|same for)\b", re.IGNORECASE)
BARE_ID_RE = re.compile(
    r"^\s*(?:(?:i'?m|i am|my (?:student )?id is|it'?s|id:?)\s*)?(S-?\s?\d{4})\s*[.!]?\s*$",
    re.IGNORECASE,
)
# Questions whose answer depends on a rule. Pure look-ups ("How many free
# seats...", "What is my GPA?", "When does X meet?") do not match.
RULE_TOPIC_RE = re.compile(
    r"\b(can|could|may|allowed|eligible|possible|able|permitted|need|needs|must|requir\w*|"
    r"prerequisite\w*|deadline|last day|limit|maximum|minimum|overload|full[- ]time|part[- ]time|"
    r"standing|probation|holds?|waitlist\w*|repeat\w*|retake|again|pass/fail|pass-fail|refund\w*|"
    r"withdraw\w*|drop\w*|add|switch|register for|qualify|requirements?|advisor|policy|rules?|"
    r"cost|fees?|graduat\w*|released?|offered|tuition|grade do i need)\b",
    re.IGNORECASE,
)
ELIGIBILITY_RE = re.compile(
    r"\b(can|could|may|allowed|eligible|possible|able|register|add|take|retake|repeat|switch|join|"
    r"enrol\w*|enroll\w*|requirements?|qualify)\b",
    re.IGNORECASE,
)
TRANSACTION_RE = re.compile(
    r"\b(add|drop|register|switch|join|waitlist|enrol\w*|enroll\w*|take|withdraw|repeat|retake)\b",
    re.IGNORECASE,
)
# Clearly about the user's own record (used in chat when no ID is known yet).
# Rule questions phrased with "I" ("What grade do I need...") do not match.
OWN_RECORD_RE = re.compile(
    r"\bmy (record|gpa|grades?|credits|holds?|schedule|standing|courses|enrol\w*|transcript|classes)\b|"
    r"\bam i (a |an |on |eligible|registered|full|part)|"
    r"\b(have|did) i (pass|complete|take)",
    re.IGNORECASE,
)
TOOL_AS_TEXT_RE = re.compile(
    r"\b(?:search_regulations|get_student_record|get_course_sections)\s*\(|"
    r"\{\s*\"(?:name|search_regulations|get_student_record|get_course_sections)\"",
)
TOPIC_HINTS = [  # (pattern in the question, suggested search query)
    (re.compile(r"full[- ]time|part[- ]time", re.I), "full-time status credits"),
    (re.compile(r"standing|junior|senior|sophomore|freshman", re.I), "class standing earned credits"),
    (re.compile(r"probation", re.I), "academic probation"),
    (re.compile(r"overload|more credits|credit limit|\d+ credits|one more", re.I), "credit limit overload"),
    (re.compile(r"pass/fail|pass-fail", re.I), "pass/fail option conditions"),
    (re.compile(r"repeat|retake|again", re.I), "repeating courses"),
    (re.compile(r"waitlist|full\b|seat", re.I), "waitlist rules"),
    (re.compile(r"drop|withdraw|refund", re.I), "drop withdraw deadline refund"),
    (re.compile(r"\bholds?\b", re.I), "holds registration"),
    (re.compile(r"switch|section", re.I), "changing section time conflict"),
]

DOC_TITLES = {  # how the model sometimes names a document -> its file name
    "academic regulations": "academic-regulations.pdf",
    "registration handbook": "registration-handbook.pdf",
    "course catalogue": "course-catalogue.pdf",
    "course catalog": "course-catalogue.pdf",
}


class Source(BaseModel):
    document: str
    page: int


@dataclass
class AssistantResult:
    answer: str
    tools_used: list[str] = field(default_factory=list)
    sources: list[Source] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    rounds: int = 0
    stopped_early: bool = False
    appendix: str = ""  # text added after the model's reply (chat prints it after the stream)
    messages: list[Any] = field(default_factory=list)  # every step of this question


# ---------------------------------------------------------------------------
# Progress lines
# ---------------------------------------------------------------------------

def format_tool_progress(tool_name: str, args: dict[str, Any]) -> str:
    if tool_name == "search_regulations":
        return f"… searching the regulations: {args.get('query', '')}"
    if tool_name == "get_student_record":
        return f"… reading the record of {args.get('student_id', '')}"
    if tool_name == "get_course_sections":
        return f"… checking sections for {args.get('course_code', '')}"
    return f"… calling {tool_name}({args})"


def print_tool_progress(tool_name: str, args: dict[str, Any]) -> None:
    print(format_tool_progress(tool_name, args), flush=True)


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def _message_text(message: Any) -> str:
    if isinstance(message, dict):
        return str(message.get("content", ""))
    text_attr = getattr(message, "text", None)
    if isinstance(text_attr, str):
        return text_attr
    content = getattr(message, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            b if isinstance(b, str) else str(b.get("text", ""))
            for b in content
            if isinstance(b, str) or (isinstance(b, dict) and b.get("type") == "text")
        )
    return str(content)


def _is_user(message: Any) -> bool:
    if isinstance(message, dict):
        return message.get("role") == "user"
    return isinstance(message, HumanMessage)


def _is_assistant(message: Any) -> bool:
    if isinstance(message, dict):
        return message.get("role") == "assistant"
    return isinstance(message, AIMessage)


def _norm_id(student_id: str) -> str:
    return re.sub(r"[\s-]", "", student_id).upper()


def _norm_code(code: str) -> str:
    return re.sub(r"\s", "", code).upper()


def _ids_in(text: str) -> list[str]:
    return [_norm_id(m) for m in STUDENT_ID_RE.findall(text)]


def _codes_in(text: str) -> list[str]:
    seen: list[str] = []
    for letters, digits in COURSE_CODE_RE.findall(text):
        code = f"{letters}{digits}"
        if code not in seen:
            seen.append(code)
    return seen


def _display_id(norm: str) -> str:
    return f"{norm[0]}-{norm[1:]}" if len(norm) == 5 else norm


def _extract_sources(tool_message: ToolMessage) -> list[Source]:
    try:
        parsed = json.loads(_message_text(tool_message).strip())
    except json.JSONDecodeError:
        return []
    if not isinstance(parsed, list):
        return []
    sources: list[Source] = []
    for item in parsed:
        if isinstance(item, dict) and "document" in item and "page" in item:
            try:
                sources.append(Source(document=str(item["document"]), page=int(item["page"])))
            except (TypeError, ValueError):
                continue
    return sources


def _extract_token_usage(reply: BaseMessage) -> tuple[int, int]:
    usage = getattr(reply, "usage_metadata", None) or {}
    return int(usage.get("input_tokens", 0)), int(usage.get("output_tokens", 0))


# ---------------------------------------------------------------------------
# Post-processing of the final reply
# ---------------------------------------------------------------------------

_WH_START_RE = re.compile(
    r"^(?:what|when|where|who|whom|whose|which|why|how|"
    r"(?:on|at|by|for|until|before|after)\s+(?:what|which)\b)",
    re.IGNORECASE,
)
_YES_NO_START_RE = re.compile(
    r"^(?:can|could|may|am|is|are|do|does|did|will|would|should|have|has)\b", re.IGNORECASE
)
_NOT_IN_DATA_RE = re.compile(
    r"(?:do not contain|does not contain|not in the (?:documents|records|data)|"
    r"no information|not mentioned|not specified|not found in|cannot find)",
    re.IGNORECASE,
)
_ASKING_FOR_ID_RE = re.compile(
    r"(?:what is your student id|provide your student id|share your student id|"
    r"give (?:me )?your student id|need your student id|your student id\s*\?)",
    re.IGNORECASE,
)
_NEG_CONCLUSION_RE = re.compile(
    r"\b(?:cannot|can't|can not|unable to|not eligible|ineligible|not allowed|not permitted|"
    r"may not|not possible|not a full-time|not meet)\b",
    re.IGNORECASE,
)
_POS_CONCLUSION_RE = re.compile(
    r"\b(?:you can|you may|you are eligible|you are allowed|is possible|you are a full-time|you meet)\b",
    re.IGNORECASE,
)
_ANSWER_IS_RE = re.compile(r"\bthe answer is[:\s]+\**(yes|no)\b", re.IGNORECASE)
_TOOL_MENTION_RE = re.compile(  # "(get_student_record(S-1002))", "(file name: get_course_sections, ...)"
    r"\s*\([^()]*\b(?:get_student_record|get_course_sections|search_regulations)\b[^()]*(?:\([^()]*\))?[^()]*\)"
)
_CITATION_RE = re.compile(
    r"\(\s*(?:(?:document|file name|file|source)\s*:\s*)?[\"']?([A-Za-z][\w .'-]*?)[\"']?\s*,\s*(?:page|p\.)\s*(\d+)\s*\)",
    re.IGNORECASE,
)


def _split_question_clauses(question: str) -> list[str]:
    return [p.strip() for p in re.split(r"[.?!]+\s*|,\s+", question.strip()) if p.strip()]


def _is_wh_question(question: str) -> bool:
    return any(_WH_START_RE.match(c) for c in _split_question_clauses(question))


def _is_yes_no_question(question: str) -> bool:
    return any(
        _YES_NO_START_RE.match(c) and not _WH_START_RE.match(c) for c in _split_question_clauses(question)
    )


def _is_not_in_data(answer: str) -> bool:
    return bool(_NOT_IN_DATA_RE.search(answer))


def _is_asking_for_id(answer: str) -> bool:
    return bool(_ASKING_FOR_ID_RE.search(answer))


def clean_response_text(answer: str) -> str:
    """Strip code fences, role labels, tool-name mentions and extra blank lines."""
    text = answer.strip()
    fence = re.fullmatch(r"```(?:\w+)?\n(.*?)\n```", text, flags=re.DOTALL)
    if fence:
        text = fence.group(1).strip()
    text = re.sub(r"^(?:answer|response|assistant)\s*:\s*", "", text, flags=re.IGNORECASE)
    text = _TOOL_MENTION_RE.sub("", text)
    # A small model sometimes repeats one line until it runs out of tokens.
    lines: list[str] = []
    seen: set[str] = set()
    for line in (raw.rstrip() for raw in text.splitlines()):
        key = line.strip().lower()
        if len(key) > 3 and key in seen:
            continue
        seen.add(key)
        lines.append(line)
    text = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()
    # "<an answer>\n\nThe documents and records do not contain this information."
    # The trailing sentence contradicts the answer before it, so it goes.
    paragraphs = text.split("\n\n")
    if len(paragraphs) > 1 and re.fullmatch(
        r"the documents and records do not contain this information\.?", paragraphs[-1].strip().lower()
    ):
        text = "\n\n".join(paragraphs[:-1]).strip()
    return text


def normalize_yes_no_opening(answer: str, question: str) -> str:
    """Make the opening Yes/No match the question type and the reply's own conclusion.

    It never invents a verdict: it only restates the conclusion the reply
    already gives ("you cannot ...", "the answer is No") as its first word.
    """
    if not answer or _is_asking_for_id(answer) or _is_not_in_data(answer):
        return answer

    is_yn = _is_yes_no_question(question)
    if _is_wh_question(question) and not is_yn:
        m = re.match(r"^(?:yes|no)\s*(?:[.,!:]|\n+)\s*(.+)$", answer, flags=re.IGNORECASE | re.DOTALL)
        if m:
            rest = m.group(1).lstrip()
            return rest[0].upper() + rest[1:] if rest else answer
        return answer
    if not is_yn:
        return answer

    stated = _ANSWER_IS_RE.search(answer)
    opening = re.match(r"^\**(yes|no)\b\**[.,!:]?\s*", answer, flags=re.IGNORECASE)
    if stated:
        verdict = stated.group(1).capitalize()
        if opening and opening.group(1).lower() != verdict.lower():
            return f"{verdict}. {answer[opening.end():]}"
        if not opening:
            return f"{verdict}. {answer}"
        return answer
    if opening:
        if re.match(r"^(yes|no)\s*\n", answer, flags=re.IGNORECASE):
            return f"{opening.group(1).capitalize()}.\n\n{answer[opening.end():]}"
        return answer

    head = " ".join(re.split(r"(?<=[.!?])\s+|\n+", answer)[:2])
    if _NEG_CONCLUSION_RE.search(head):
        return f"No. {answer}"
    if _POS_CONCLUSION_RE.search(head):
        return f"Yes. {answer}"
    return answer


def _resolve_document(name: str) -> str | None:
    lowered = name.strip().lower()
    if lowered.endswith(".pdf"):
        return lowered.replace(" ", "-")
    for title, filename in DOC_TITLES.items():
        if title in lowered:
            return filename
    return None


def fix_citations(answer: str, sources: list[Source]) -> str:
    """Write citations as (file.pdf, page N); drop any not returned by search_regulations."""
    returned = {(s.document.lower(), s.page) for s in sources}

    def repl(m: re.Match) -> str:
        doc = _resolve_document(m.group(1))
        if doc is None:
            return m.group(0)
        page = int(m.group(2))
        return f"({doc}, page {page})" if (doc, page) in returned else ""

    text = _CITATION_RE.sub(repl, answer)
    text = re.sub(r"[ \t]+([.,;:])", r"\1", text)
    return re.sub(r"[ \t]{2,}", " ", text).strip()


def sources_appendix(answer: str, sources: list[Source]) -> str:
    """A 'Sources:' line when the answer uses rules but cites no document."""
    if not sources or _is_not_in_data(answer) or _is_asking_for_id(answer):
        return ""
    lowered = answer.lower()
    if any(s.document.lower() in lowered for s in sources):
        return ""
    cited = ", ".join(f"{s.document} (page {s.page})" for s in sources[:4])
    return f"\n\nSources: {cited}"


def format_response(answer: str, question: str, sources: list[Source]) -> tuple[str, str]:
    """Return (cleaned answer, appendix)."""
    text = clean_response_text(answer)
    text = fix_citations(text, sources)
    text = normalize_yes_no_opening(text, question)
    return text, sources_appendix(text, sources)


# ---------------------------------------------------------------------------
# The assistant
# ---------------------------------------------------------------------------

@dataclass
class _Turn:
    """What the coverage check needs to know about the current question."""
    question: str
    known_id: str | None
    personal: bool
    codes: list[str]
    needs_rules: bool
    eligibility: bool
    needs_id: bool = False  # chat: about the user's own record, but no ID given yet
    follow_up_of: str | None = None  # the earlier question a follow-up refers to
    calls: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
    record_has_hold: bool = False
    record_gpa: float | None = None


class RegistrationAssistant:
    def __init__(
        self,
        *,
        system_prompt: str = BATCH_SYSTEM_PROMPT,
        max_rounds: int = config.MAX_ROUNDS,
    ) -> None:
        self.system_prompt = system_prompt
        self.can_ask_user = system_prompt == CHAT_SYSTEM_PROMPT
        self.max_rounds = max_rounds
        self._stack: AsyncExitStack | None = None
        self.tools: list[Any] = []
        self.tools_by_name: dict[str, Any] = {}
        self.model: ChatOllama | None = None
        self.model_with_tools: Any = None
        self.total_input_tokens = 0
        self.total_output_tokens = 0

    async def __aenter__(self) -> "RegistrationAssistant":
        stack = AsyncExitStack()
        client = MultiServerMCPClient(
            {
                MCP_SERVER_NAME: {
                    "command": sys.executable,
                    "args": [str(MCP_SERVER_PATH)],
                    "transport": "stdio",
                }
            }
        )
        try:
            session = await stack.enter_async_context(client.session(MCP_SERVER_NAME))
            self.tools = await load_mcp_tools(session)
        except Exception:
            await stack.aclose()
            raise

        self._stack = stack
        self.tools_by_name = {tool.name: tool for tool in self.tools}
        self.model = model = ChatOllama(
            model=config.CHAT_MODEL,
            base_url=config.OLLAMA_URL,
            num_ctx=config.NUM_CTX,
            num_predict=config.NUM_PREDICT,
            temperature=config.TEMPERATURE,
        )
        self.model_with_tools = model.bind_tools(self.tools)
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._stack is not None:
            await self._stack.aclose()
            self._stack = None

    def new_conversation(self) -> list[Any]:
        return [{"role": "system", "content": self.system_prompt}]

    # -- model and tools -----------------------------------------------------

    async def _call_model(
        self, messages: list[Any], emit: Callable[[str], None] | None, *, with_tools: bool = True
    ) -> BaseMessage:
        """One model call. with_tools=False is the answer round: every tool the
        question needs has been called, so the model must now write the answer."""
        if self.model_with_tools is None or self.model is None:
            raise RuntimeError("RegistrationAssistant must be entered with 'async with'.")
        model = self.model_with_tools if with_tools else self.model
        if emit is None:
            return await model.ainvoke(messages)

        gathered = None
        pending = ""
        seen_lines: set[str] = set()
        repeating = False
        async for chunk in model.astream(messages):
            text = _message_text(chunk)
            if text and not getattr(chunk, "tool_call_chunks", None) and not repeating:
                # Stop showing a reply once it repeats its own lines; the rest is
                # still read (for the token counts) and cleaned afterwards.
                pending += text
                *done, pending = pending.split("\n")
                for line in done:
                    key = line.strip().lower()
                    if len(key) > 20 and key in seen_lines:
                        repeating = True
                    seen_lines.add(key)
                if not repeating:
                    emit(text)
            gathered = chunk if gathered is None else gathered + chunk
        return gathered if gathered is not None else AIMessage(content="")

    async def _run_tool_call(self, tool_call: dict[str, Any], turn: _Turn, user_ids: set[str]) -> ToolMessage:
        name = tool_call["name"]
        call_id = tool_call.get("id", "")
        args = tool_call.get("args") or {}

        def error(text: str) -> ToolMessage:
            return ToolMessage(content=text, tool_call_id=call_id, name=name, status="error")

        tool = self.tools_by_name.get(name)
        if tool is None:
            return error(f"Unknown tool '{name}'. Available tools: {', '.join(self.tools_by_name)}.")

        # Student-ID guard: never look up an ID the user did not give.
        if name == "get_student_record":
            requested = _norm_id(str(args.get("student_id", "")))
            if requested not in user_ids:
                if turn.known_id:
                    return error(
                        f"The user did not give the student ID '{args.get('student_id', '')}'. "
                        f"The student ID given in this conversation is {_display_id(turn.known_id)}."
                    )
                if self.can_ask_user:
                    return error(
                        "No student ID has been given in this conversation. Do not guess one. "
                        "Ask the user for their student ID and call no other tool."
                    )
                return error(
                    "No student ID was given in the question. Do not guess one. Answer the general "
                    "rule and say that a student ID is needed for the personal part."
                )

        try:
            result = await tool.ainvoke(tool_call)
        except Exception as exc:  # noqa: BLE001
            return error(f"Error running tool '{name}': {exc}")
        if isinstance(result, ToolMessage):
            return result
        return ToolMessage(content=str(result), tool_call_id=call_id, name=name)

    # -- the coverage check --------------------------------------------------

    def _make_turn(self, question: str, history: list[Any]) -> _Turn:
        previous_user = [_message_text(m) for m in history if _is_user(m)]
        known_id = None
        for text in previous_user + [question]:
            ids = _ids_in(text)
            if ids:
                known_id = ids[-1]

        # "And what about CS350?" asks the previous question again about something else.
        follow_up_of = previous_user[-1] if previous_user and FOLLOW_UP_RE.match(question) else None
        scope = f"{question} {follow_up_of}" if follow_up_of else question

        personal = bool(_ids_in(question))
        if known_id and not personal:
            personal = bool(ABOUT_ME_RE.search(scope) or (follow_up_of and _ids_in(follow_up_of)))
        codes = _codes_in(question)
        own_eligibility = bool(FIRST_PERSON_RE.search(question)) and bool(codes) and bool(
            ELIGIBILITY_RE.search(question)
        )
        return _Turn(
            question=question,
            known_id=known_id,
            personal=personal,
            codes=codes,
            needs_rules=bool(RULE_TOPIC_RE.search(scope)),
            eligibility=personal and bool(ELIGIBILITY_RE.search(scope)),
            needs_id=self.can_ask_user and not known_id and (own_eligibility or bool(OWN_RECORD_RE.search(question))),
            follow_up_of=follow_up_of,
        )

    def _missing(self, turn: _Turn) -> list[str]:
        """Tool calls the question still needs, as short instructions for the model."""
        if turn.needs_id:
            return [ASK_FOR_ID]
        called = {name for name, _ in turn.calls}
        searches = [str(a.get("query", "")) for n, a in turn.calls if n == "search_regulations"]
        section_codes = {_norm_code(str(a.get("course_code", ""))) for n, a in turn.calls if n == "get_course_sections"}
        records = {_norm_id(str(a.get("student_id", ""))) for n, a in turn.calls if n == "get_student_record"}

        missing: list[str] = []
        if turn.personal and turn.known_id and turn.known_id not in records:
            missing.append(f'get_student_record(student_id="{_display_id(turn.known_id)}")')
        for code in turn.codes:
            if code not in section_codes:
                missing.append(f'get_course_sections(course_code="{code}")')

        wanted_queries: list[str] = []
        if turn.eligibility:
            for code in turn.codes:
                if not any(code.lower() in q.lower().replace(" ", "") for q in searches):
                    wanted_queries.append(f"{code} prerequisites restrictions")
        # Topics the record itself raises (the system prompt names the same ones).
        if turn.record_has_hold and TRANSACTION_RE.search(turn.question):
            if not any("hold" in q.lower() for q in searches):
                wanted_queries.append("holds registration")
        if turn.record_gpa is not None and turn.record_gpa < 2.0 and (turn.eligibility or turn.needs_rules):
            if not any("probation" in q.lower() for q in searches):
                wanted_queries.append("academic probation")
        if (turn.needs_rules or not called) and not searches and not wanted_queries:
            hints = [query for pattern, query in TOPIC_HINTS if pattern.search(turn.question)]
            wanted_queries.extend(hints[:2] or ["<short keywords from the question>"])
        missing.extend(f'search_regulations(query="{q}")' for q in wanted_queries)
        return missing

    @staticmethod
    def _this_question(turn: _Turn) -> str:
        """The question the check messages refer to, quoted, so earlier turns don't get answered."""
        text = f'this question: "{turn.question}"'
        if turn.follow_up_of:
            text += f' (it follows up on the earlier question "{turn.follow_up_of}")'
        return text

    def _nudge(self, turn: _Turn, missing: list[str], wrote_tool_as_text: bool) -> dict[str, str]:
        if missing == [ASK_FOR_ID]:
            return {"role": "user", "content": (
                "(Automatic check, not from the student) This question is about the user's own record "
                "and no student ID has been given. Do not answer it and call no tool. Reply only by "
                "asking: \"What is your student ID?\""
            )}
        lines = ["(Automatic check, not from the student) Do not answer yet."]
        if wrote_tool_as_text:
            lines.append("You wrote a tool call as text. Make real tool calls instead.")
        if missing:
            lines.append("Call these tools first: " + "; ".join(missing) + ".")
        lines.append(f"Then answer {self._this_question(turn)} using all the tool results.")
        return {"role": "user", "content": " ".join(lines)}

    def _final_check(self, turn: _Turn) -> dict[str, str] | None:
        """A reminder of how to decide, sent once when all the tool results are in."""
        if not turn.personal or not turn.calls:
            return None
        head = (
            "(Automatic check, not from the student) You have the tool results. "
            f"Now answer only {self._this_question(turn)}."
        )
        if turn.eligibility and turn.codes:
            text = (
                f"{head} Use a few sentences. Check the prerequisites (only completed courses with the "
                "minimum grade count; D and F are below C; courses in progress do not count), "
                "restrictions (program, earned credits), holds, the credit limit that applies to me, "
                "free seats and waitlist, and time conflicts with my weekly schedule. If a requirement "
                "is not met, start with \"No\" and name only the requirements that are not met, each "
                "with the required value and my actual value from the record (grade, earned credits, "
                "current credits, GPA, hold). If all are met, start with \"Yes\" and name the section "
                "with a free seat. Cite each rule like (academic-regulations.pdf, page 9), with the file "
                "and page of the passage you use."
            )
        elif turn.needs_rules:
            text = (
                f"{head} Compare the exact values in my record with the rule the regulations state, and "
                "write both (for example my credits and the required number of credits). For a yes/no "
                "question start with \"Yes\" or \"No\". Cite the rule like (academic-regulations.pdf, "
                "page 9), with the file and page of the passage you use."
            )
        else:
            return None
        return {"role": "user", "content": text}

    def _rule_check(self, turn: _Turn) -> dict[str, str] | None:
        """For a rule question: answer from the passages with their exact values."""
        if turn.personal or not any(n == "search_regulations" for n, _ in turn.calls):
            return None
        return {"role": "user", "content": (
            "(Automatic check, not from the student) Now answer only "
            f"{self._this_question(turn)}, from the passages above. Give the exact numbers and calendar "
            "dates they state, and every condition or exception attached (\"only if ...\", \"with "
            "approval\", \"up to ...\"). Cite the rule like (registration-handbook.pdf, page 3), with "
            "the file and page of the passage you use. A date or number for a different event is not "
            "the answer: only if no passage states what I asked, reply: \"The documents and records do "
            "not contain this information.\""
        )}

    # -- conversation memory -------------------------------------------------

    @staticmethod
    def _rewrite_bare_id(question: str, history: list[Any]) -> str:
        """'S-1003' right after the assistant asked for the ID -> 'I'm S-1003. <earlier question>'."""
        m = BARE_ID_RE.match(question)
        if not m:
            return question
        assistants = [i for i, msg in enumerate(history) if _is_assistant(msg) and _message_text(msg).strip()]
        if not assistants or not _is_asking_for_id(_message_text(history[assistants[-1]])):
            return question
        earlier = [_message_text(msg) for msg in history[: assistants[-1]] if _is_user(msg)]
        if not earlier:
            return question
        return f"I'm {_display_id(_norm_id(m.group(1)))}. {earlier[-1]}"

    @staticmethod
    def _trim_history(messages: list[Any]) -> None:
        """Keep the last HISTORY_TURNS question/answer pairs, within the token budget.

        A turn whose question gave the student ID is kept even when older, so
        the ID is not forgotten.
        """
        def size(msgs: list[Any]) -> int:
            return sum(len(_message_text(m)) for m in msgs[1:]) // 4  # ~4 characters per token

        def oldest_droppable() -> int | None:
            pairs = list(range(1, len(messages) - 1, 2))
            id_pairs = [i for i in pairs if _ids_in(_message_text(messages[i]))]
            keep = id_pairs[-1] if id_pairs else None
            for i in pairs:
                if i != keep:
                    return i
            return None

        while (len(messages) - 1) // 2 > HISTORY_TURNS or (
            len(messages) > 3 and size(messages) > HISTORY_BUDGET_TOKENS
        ):
            i = oldest_droppable()
            if i is None:
                break
            del messages[i:i + 2]

    # -- one question ----------------------------------------------------------

    async def ask(
        self,
        question: str,
        *,
        messages: list[Any] | None = None,
        on_tool_call: Callable[[str, dict[str, Any]], None] | None = None,
        stream: bool = False,
        on_token: Callable[[str], None] | None = None,
    ) -> AssistantResult:
        """Run the tool loop for one user question.

        `messages` is the conversation so far (chat mode); it is updated in
        place and keeps only questions and answers between turns.
        """
        if messages is None:
            messages = self.new_conversation()
        self._trim_history(messages)

        question = self._rewrite_bare_id(question, messages)
        turn = self._make_turn(question, messages)
        turn_start = len(messages)
        messages.append({"role": "user", "content": question})
        user_ids = {i for m in messages if _is_user(m) for i in _ids_in(_message_text(m))}

        emit_fn = on_token if on_token is not None else (
            (lambda text: print(text, end="", flush=True)) if stream else None
        )
        tools_used: list[str] = []
        sources: list[Source] = []
        seen_sources: set[tuple[str, int]] = set()
        trace: list[Any] = []
        input_tokens = output_tokens = 0
        nudges = 0
        nudge_index: int | None = None
        reminded = False
        call_cache: dict[str, str] = {}
        rounds = 0

        def finish(answer: str, appendix: str, stopped: bool) -> AssistantResult:
            # Chat memory keeps the question and the answer, not the tool traffic.
            trace.extend(messages[turn_start:])
            del messages[turn_start + 1:]
            # Long answers are cut: earlier answers are context, and a long one
            # pulls the model into repeating it for the next question.
            kept = answer if len(answer) <= HISTORY_ANSWER_CHARS else answer[:HISTORY_ANSWER_CHARS] + " ..."
            messages.append(AIMessage(content=kept))
            return AssistantResult(
                answer=answer + appendix,
                tools_used=tools_used,
                sources=sources,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                rounds=rounds,
                stopped_early=stopped,
                appendix=appendix,
                messages=trace,
            )

        for round_num in range(1, self.max_rounds + 1):
            rounds = round_num
            # Stream only a reply that will be accepted if it is text, so a
            # reply the coverage check refuses never reaches the screen.
            will_accept = nudges >= MAX_NUDGES or not self._missing(turn)
            if will_accept and not reminded and not turn.needs_id:
                check = self._final_check(turn) or self._rule_check(turn)
                if check is not None:
                    reminded = True
                    if nudge_index is not None:  # the note asking for tools is done
                        del messages[nudge_index]
                        nudge_index = None
                    messages.append(check)
            reply = await self._call_model(
                messages, emit_fn if (emit_fn and will_accept) else None, with_tools=not reminded
            )
            in_tok, out_tok = _extract_token_usage(reply)
            input_tokens += in_tok
            output_tokens += out_tok
            self.total_input_tokens += in_tok
            self.total_output_tokens += out_tok

            tool_calls = getattr(reply, "tool_calls", None) or []
            if not tool_calls:
                text = _message_text(reply)
                asking_for_id = self.can_ask_user and _is_asking_for_id(text) and not turn.known_id
                wrote_tool_as_text = bool(TOOL_AS_TEXT_RE.search(text))
                missing = [] if asking_for_id else self._missing(turn)
                if nudges < MAX_NUDGES and (missing or wrote_tool_as_text):
                    nudges += 1
                    trace.append(reply)  # kept for the failure analysis, not sent again
                    if nudge_index is not None:
                        del messages[nudge_index]
                    nudge_index = len(messages)
                    messages.append(self._nudge(turn, missing, wrote_tool_as_text))
                    if emit_fn and will_accept:
                        emit_fn("\n")
                    continue
                answer, appendix = format_response(text, question, sources)
                return finish(answer, appendix, stopped=False)

            messages.append(reply)
            if round_num >= self.max_rounds:
                for tc in tool_calls:
                    messages.append(ToolMessage(
                        content="Stopped: maximum tool rounds reached.",
                        tool_call_id=tc.get("id", ""),
                        name=tc.get("name", ""),
                    ))
                stopped = f"I stopped after reaching the maximum of {self.max_rounds} model calls without finishing."
                if emit_fn:
                    emit_fn(stopped)
                return finish(stopped, "", stopped=True)

            for tool_call in tool_calls:
                name = tool_call["name"]
                args = tool_call.get("args") or {}
                if on_tool_call is not None:
                    on_tool_call(name, args)
                tools_used.append(name)
                turn.calls.append((name, args))

                cache_key = f"{name}:{json.dumps(args, sort_keys=True).lower()}"
                if cache_key in call_cache:  # same call again this turn: don't repeat the result
                    messages.append(ToolMessage(
                        content="Same call as before: the result is already above.",
                        tool_call_id=tool_call.get("id", ""),
                        name=name,
                    ))
                    continue
                searches_done = sum(1 for n, _ in turn.calls if n == "search_regulations")
                if name == "search_regulations" and searches_done > MAX_SEARCHES:
                    messages.append(ToolMessage(
                        content="Search limit for this question reached. Answer with the passages above.",
                        tool_call_id=tool_call.get("id", ""),
                        name=name,
                    ))
                    continue
                tool_message = await self._run_tool_call(tool_call, turn, user_ids)
                ok = getattr(tool_message, "status", None) != "error"
                if ok:
                    call_cache[cache_key] = _message_text(tool_message)
                if name == "search_regulations" and ok:
                    for src in _extract_sources(tool_message):
                        key = (src.document, src.page)
                        if key not in seen_sources:
                            seen_sources.add(key)
                            sources.append(src)
                if name == "get_student_record" and ok:
                    record_text = _message_text(tool_message)
                    turn.record_has_hold = "Holds: none" not in record_text
                    gpa = re.search(r"Cumulative GPA: (\d+(?:\.\d+)?)", record_text)
                    turn.record_gpa = float(gpa.group(1)) if gpa else None
                messages.append(tool_message)

        raise AssertionError("Unreachable: the loop returns at MAX_ROUNDS or on a reply without tool calls.")


async def _main() -> None:
    question = " ".join(sys.argv[1:]).strip()
    if not question:
        print('Usage: uv run python assistant.py "<question>"')
        sys.exit(1)

    async with RegistrationAssistant() as assistant:
        result = await assistant.ask(question, on_tool_call=print_tool_progress)
        print(result.answer)
        print(f"\nTools used: {result.tools_used}")
        print(f"Sources: {[s.model_dump() for s in result.sources]}")
        print(f"Tokens: {result.input_tokens} in, {result.output_tokens} out")


if __name__ == "__main__":
    asyncio.run(_main())
