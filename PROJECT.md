# Project 1: Harbor University registration assistant

## The task

You build an assistant that answers students' registration questions the way an academic advisor would, from the university's regulations and its student and course records.

Harbor University is a hypothetical university made up for this project; its rules, students and courses are all fictional. Every term, its registrar's office answers the same kinds of questions: Can I take this course? Is there a seat left? Am I over the credit limit? When is the last day to drop? The answers are spread across long regulation documents and the students' own records.

Your assistant looks up the rules in the documents and the facts in the records, then gives a clear answer with its reasons and sources. Every question gets an answer; the assistant never sends anything or changes any data.

- **Runs locally:** with Ollama, no API keys or paid services needed
- **Builds on:** week 5 (LangChain): model calls, structured output, tools, MCP and RAG. You write the assistant's tool loop yourself instead of using `create_agent`, so you see what an agent does inside.

## What you will build

You build one assistant and two ways to use it: a chatbot for a single student, and a batch mode that answers a whole file of questions.

```
 Chat mode ──────┐                         Your MCP server
 (progress lines,│     ┌──────────────┐    ┌───────────────────────┐
  with memory)   ├───► │  Assistant   │    │ get_student_record  ──┼──► students.json
                 │     │ your tool    ├───►│ get_course_sections ──┼──► courses.json
 Batch mode ─────┘     │ loop, system │    │ search_regulations  ──┼──► vector store
 (writes               │ prompt, MCP  │    └───────────────────────┘        ▲
  answers.jsonl)       │ client       │                                     │
                       └──────────────┘                                     │
                                                                            │ nomic-embed-text
 Regulation PDFs ───► index.py (split and embed) ───────────────────────────┘
 (about 40 pages)     runs once, before any question
```

Both interfaces call the same assistant. The assistant gets its tools from your MCP server: one searches the regulations through a vector store you build once in advance, and two read the student and course records.

## Required tool stack

Use these tools, at the versions pinned in `pyproject.toml` and `uv.lock`. They are all installed by `uv sync`, except Ollama and its two models.

| Part | Use | What for |
| --- | --- | --- |
| Python and packages | Python 3.11–3.13, `uv` | One environment for everyone: `uv sync` installs the pinned versions |
| Models | Ollama with `llama3.2:3b` and `nomic-embed-text` | The chat model and the embedding model, running locally |
| LangChain | LangChain 1.x: `langchain-core`, `langchain-ollama` (`ChatOllama`, `OllamaEmbeddings`), `langchain-text-splitters` | Messages, tools, the model calls and splitting the PDFs |
| Vector store | `InMemoryVectorStore` from `langchain-core` | Saved to `vectorstore.json` with `dump()` by `index.py`, loaded with `InMemoryVectorStore.load()` by the MCP server; the same class as in the week 5 RAG examples |
| Reading PDFs | `pypdf`, or `PyPDFLoader` from `langchain-community` | Text of each page, with its page number |
| MCP | `mcp` (`FastMCP`) and `langchain-mcp-adapters` | Your MCP server, and the client that loads its tools |
| Structured output | `pydantic` | The batch answer record |

Don't replace any of these: no other vector store or database, no other model runtime, and no agent framework (you write the tool loop yourself). If you need a small extra package, add it with `uv add` so that it is in `uv.lock` and the graders get it too.

## Requirements

Your submission must meet all of the following.

**The assistant**

1. One assistant, built with LangChain, used by both interfaces: chat mode and batch mode call the same assistant code, with the same tool loop, system prompt and MCP tools, for example from one shared module they both import. No logic is duplicated between them: the two interfaces only handle their own input and output.
2. You write the assistant's tool loop yourself, as in the flowchart in the appendix: bind the tools to the chat model and call it; if the reply has tool calls, run each one through the MCP client, add the results to the messages and call the model again; a reply without tool calls is the answer. Stop after a maximum number of model calls (`MAX_ROUNDS` in `config.py`), and say so in the answer instead of looping forever. If the last allowed call still asks for tools, stop there: the answer says the assistant stopped without finishing. Whether you still run that call's tools is up to you. Don't use `create_agent` or any other ready-made agent from LangChain or LangGraph.
3. It has three tools:
   - `search_regulations(query)`: searches the vector store and returns the most relevant passages, each with its document and page
   - `get_student_record(student_id)`: the student's whole record: program, completed courses with grades, current enrollment with each section's meeting times, current and earned credits, cumulative GPA and holds
   - `get_course_sections(course_code)`: every section of the course this term: meeting days and times, capacity, enrolled, free seats, waitlisted and waitlist capacity
4. The tools run in your own MCP server. The assistant starts the server itself, over stdio, and loads the tools through an MCP client; it contains no tool code itself. Chat mode and batch mode each need only one command, with no second terminal.
5. The PDFs are indexed once, by a separate script, into an `InMemoryVectorStore` saved to `vectorstore.json` (see Required tool stack). Questions only search the index; they never re-read the PDFs.
6. When an answer depends on a rule, it names the document and page the rule comes from.
7. When the documents and records don't contain the answer, the assistant says so. It never invents a rule, a deadline or a number.

**Chat mode**

8. A command starts a conversation. When a question is about the student's own record, the student gives their id in the message ("I'm S-1003, can I take CS301?"). If the id is missing, the assistant should ask for it instead of guessing. Small models don't always manage this, and yours isn't expected to get it right every time; a case where it doesn't makes a good failure for your report. The assistant remembers earlier turns within the session.
9. For every tool call, it prints a short progress line before running it, for example `… searching the regulations: drop deadline` or `… reading the record of S-1003`.
10. On `quit`, it prints the total input and output tokens for the session.

**Batch mode**

11. `uv run python batch.py <file.csv>` answers every question in the CSV file and writes `answers.jsonl` in the repository folder, with no other arguments or input (see How we run it).
12. Each answer is a structured record defined by a Pydantic schema, with at least: `question_id`, `answer`, `sources` and `tools_used`. `sources` lists the document and page of every passage `search_regulations` returned for that question; `tools_used` lists the tools the assistant called.
13. At the end, it prints the total tokens and what the run would cost at a commercial model's prices (use the price list in `prices.json`).

## Data and setup

This repository contains everything you need. All data is fictional.

| File | Contents |
| --- | --- |
| `data/regulations/*.pdf` | Academic regulations, registration handbook and course catalogue (about 40 pages) |
| `data/students.json` | 5 students: program, completed courses with grades, current enrollment, credits, GPA and holds |
| `data/courses.json` | 14 courses offered this term, with sections, seats and times |
| `data/questions.csv` | 20 practice questions; those about a student's own record include the student id in the text |
| `data/expected.csv` | The key facts a correct answer to each practice question must contain |
| `data/README.md` | The fields of every data file |
| `config.py` | Model names and paths: keep every model name here, so switching models is a one-line change |
| `assistant.py`, `index.py`, `mcp_server.py`, `chat.py`, `batch.py` | Empty stubs; each docstring says what the file must do, the design is up to you. `assistant.py` holds the assistant and its tool loop |
| `score.py` | Scores `answers.jsonl` against `data/expected.csv` |
| `check_setup.py` | Checks that Ollama runs, the models are pulled and the packages import |
| `prices.json` | Commercial model prices for the cost estimate |
| `pyproject.toml`, `uv.lock` | Pinned package versions |

Install [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com), pull the two models, install the packages and check the setup (details in the README):

```
ollama pull llama3.2:3b
ollama pull nomic-embed-text
uv sync
uv run python check_setup.py
```

Use `llama3.2:3b` as the chat model. `nomic-embed-text` is for embeddings only; the chat model can't produce them.

**Page numbers** (pages counted from 1) match the "Page n of N" footer printed on each PDF page. Use them in every source you store or cite.

**Today and this term.** The data is a snapshot from 11 January 2027: "this term" is Spring 2027, which hasn't started yet. Your assistant needs to know this, for example in its system prompt.

## Tips

**Write a careful system prompt.** Your system prompt is where you tell the model when to use each tool, how to cite a rule, and when to ask for the student id. Small models follow it only partly, so test it with questions of each kind and change it when they go wrong.

**Use the model settings in `config.py`.** Pass `NUM_CTX`, `NUM_PREDICT` and `TEMPERATURE` to `ChatOllama` (`num_ctx=config.NUM_CTX, num_predict=config.NUM_PREDICT, temperature=config.TEMPERATURE`).

- `num_ctx` is the context window: everything the model sees in one call. Ollama's default is small (often 4,096 tokens), and a prompt that doesn't fit is cut off from the start without any warning, so the model loses its system prompt and answers worse. You can see the size in use with `ollama ps` while your assistant runs.
- `num_predict` caps the length of one reply. Without it, a small model can keep generating, and a batch run looks frozen with no error.
- `temperature` 0 makes the model pick its most likely next word every time, so the same question gets nearly the same answer on every run. Your scores then change because of your code, not by chance.

A long chat can still fill 8,192 tokens, since every turn re-sends the whole conversation. If answers get worse late in a session, that may be why.

**Load the vector store once.** Load it when the MCP server starts, not inside `search_regulations`, so each search doesn't reload the file. `load()` needs the embedding model as well as the file, the same one `index.py` used: `InMemoryVectorStore.load(str(config.VECTOR_STORE_FILE), OllamaEmbeddings(model=config.EMBED_MODEL))`.

**Keep one MCP session open.** Over stdio, the client starts your server as a separate process. Open one session at the start and run the whole chat or batch run inside it:

```python
client = MultiServerMCPClient({"harbor": {"command": sys.executable, "args": ["mcp_server.py"], "transport": "stdio"}})
async with client.session("harbor") as session:
    tools = await load_mcp_tools(session)
    ...  # the whole chat or batch run happens inside this block
```

If you call `client.get_tools()` without a session instead, every tool call starts a new server process, which loads the vector store again: everything works, but slowly.

**Reading the PDFs.** You may use `PyPDFLoader`, as in the week 5 RAG examples, or read them with `pypdf` directly. `PyPDFLoader`'s `page` metadata counts from 0, so add 1 before you store it.

**Writing the tool loop.**

- `model.bind_tools(tools)` returns a model that knows the tools' names, descriptions and arguments. The MCP tools come from `load_mcp_tools` or the client's `get_tools()`.
- Add the model's reply that requests tool call(s) to the messages **before** their results.
- One reply can hold several tool calls; run them all before calling the model again.
- The MCP tools are async: run them with `await tool.ainvoke(...)`. Pass the whole tool call (`reply.tool_calls[i]`), not only its arguments: you then get back a `ToolMessage` linked to that call's id, which the model needs to match results to requests.
- Each model call re-sends the whole message list, so input tokens grow every round. Add up `usage_metadata` over all model calls of a question.
- Keep the messages: printing them after a question shows every step the assistant took, which is the best material for your failure analysis.

## Bonus: streaming (+5%)

Stream each reply in chat mode as it is written, instead of printing it when it is complete. Stream every model call with `astream`, print the text chunks as they arrive, and add the chunks together, so the tool calls of that call come out whole:

```python
gathered = None
async for chunk in model_with_tools.astream(messages):
    if chunk.content and not chunk.tool_call_chunks:
        print(chunk.content, end="", flush=True)
    gathered = chunk if gathered is None else gathered + chunk
# gathered.tool_calls and gathered.usage_metadata are now complete
```

## Deliverables and grading

You hand in a repository, a two-page evaluation report and a demo video of at most three minutes.

- **Repository:** your code, a README that explains how to index the documents and run both modes and shows your system prompt, and the `answers.jsonl` from a batch run on the practice questions.
- **Evaluation report (at most two pages):** run batch mode on the practice questions and score the answers with `score.py`. The matching is automatic and sometimes wrong, so check the misses by hand before you report a number. The report has four parts:
  1. **Results.** A small table with the score from `score.py`, the score after your manual check (and how many answers you changed, and why), the total tool calls, the input and output tokens, and the commercial cost estimate from batch mode.
  2. **Failures.** Two or three wrong answers. For each, give the question, what the assistant did (which tools it called and what they returned), why it went wrong, and what you tried and whether it helped. Name the kind of failure, for example: retrieval missed the right passage, wrong tool or no tool, misread the record, invented a fact, or answered only part of a combined question.
  3. **System-prompt change.** One change you made to your system prompt: the wording before and after, and its effect on the score and on which questions.
  4. **Discussion.** One or two paragraphs. Which kinds of questions does your assistant handle well, and which badly (rules only, a student's record, or both combined)? Are the failures limits of the small model, or could your design fix them? What would you change next?

  You may add the per-question table from `score.py --csv` as an appendix; it doesn't count towards the two pages.
- **Demo video (at most 3 minutes):** a screen recording with your own voice explaining what happens. Show:
  1. a chat conversation of two or three questions, including one that needs both a student's record and a rule, with the progress line before each tool call; one follow-up that relies on the earlier turns; and `quit` with the token totals;
  2. if you did the bonus, the replies streaming as they are written;
  3. a batch run: start it, cut the waiting, and show the final token totals and cost estimate.

  Upload the video somewhere the graders can watch it without signing in, and put the link at the top of both your README and your evaluation report.

**Handing in:** include your code, README (with the link to your demo video at the top) and `answers.jsonl`. Leave out `.venv/`, `vectorstore.json` and other generated files: the graders rebuild them with `uv sync` and `index.py`. The `.gitignore` in this repository already does this if you hand in through git; check it yourself if you hand in a zip.

We will also run your batch mode on a hidden set of questions similar to the practice ones.

**How we run it:** in a fresh copy of your repository we run `uv sync`, then `uv run python index.py`, then `uv run python batch.py hidden-questions.csv`, and read `answers.jsonl` from the repository folder. Your scripts must work exactly like that, with no other arguments or input.

| Part | Weight |
| --- | --- |
| Requirements met | 40% |
| Accuracy on the hidden questions | 20% |
| Evaluation report | 20% |
| Code quality and README | 10% |
| Demo video | 10% |
| Bonus: streaming | +5% |

Small local models make mistakes. A failure you found, explained and tried to fix counts in your favour in the report.

## Rules

- This is individual work: the code and the report must be your own.
- Use the current LangChain API (version 1.x). Legacy classes such as `LLMChain` or `RetrievalQA` are not accepted.
- Build messages as lists of dicts and f-strings; don't use prompt templates.
- Write the tool loop yourself: no `create_agent` or other ready-made agents.
- Everything runs locally with Ollama: no API keys or paid services.
- The assistant only reads data. No tool may register a student or change a record.
- Your assistant must work for any registration question, not only the practice ones. Don't build answers to specific questions into your code or system prompt, special-case a question's wording or id, or read `expected.csv` at run time. General guidance in the system prompt (which tool to use for which kind of question, how to cite) is fine.

## Appendix: the tool loop

An agent is a loop around the chat model: the model either asks for tools or answers. You write this loop yourself (requirement 2); it is what `create_agent` does for you inside.

```
            ┌──────────────────────────────────────────────┐
            │  messages = system prompt + conversation     │
            └──────────────────────┬───────────────────────┘
                                   ▼
            ┌──────────────────────────────────────────────┐
     ┌─────►│  call the chat model (tools bound to it)     │
     │      │  and add its reply to messages               │
     │      └──────────────────────┬───────────────────────┘
     │                             ▼
     │                 does the reply have tool calls? ──── no ───► the reply is the answer
     │                             │ yes
     │                             ▼
     │                 reached the round limit? ─────────── yes ──► stop and say so
     │                             │ no
     │                             ▼
     │      ┌──────────────────────────────────────────────┐
     │      │  for each tool call: run it through the MCP  │
     │      │  client and add its result to messages       │
     │      └──────────────────────┬───────────────────────┘
     └─────────────────────────────┘
```

Each round re-sends the whole message list to the model, so a question that needs several rounds costs more input tokens each time.
