"""Index the regulation PDFs into the vector store. Run once, before any question.

    uv run python index.py

- Reads every PDF in data/regulations/ with PyPDFLoader (page metadata + 1 =
  the "Page n of N" footer number).
- Cleans each page: drops the running header, the "Page n of N" line, the
  table of contents, cover pages and the course index (they repeat every
  keyword but hold no rule text).
- Splits along the documents' own structure instead of at arbitrary character
  positions: one passage per course entry in the catalogue, one per numbered
  section (or group of subsections) in the regulations and the handbook. The
  character splitter is only used inside a unit that is still too long.
- Prefixes every passage with where it comes from (document, section, course),
  so a passage that is a continuation still says what it is about.
- Stores the passages in an InMemoryVectorStore saved with dump(), with the
  document file name, page, section and (for course entries) course code.

Running this script again rebuilds the index from scratch.
"""

import re

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

import config

PAGE_LINE_RE = re.compile(r"^\s*Page \d+ of \d+\s*$")
RUNNING_HEADER_RE = re.compile(r"^\s*Harbor University - .+$")
# "6. Credit load", "6.2 Maximum credit load" -- short, no sentence-ending period.
# Numbered list items ("1. Sign in to Harbor Self-Service ... tab.") end with a period.
SECTION_RE = re.compile(r"^(\d+)\.\s+([A-Z][^.]{1,60})$")
SUBSECTION_RE = re.compile(r"^(\d+\.\d+)\s+([A-Z][^.]{1,60})$")
COURSE_HEADING_RE = re.compile(r"^([A-Z]{2,5}\d{3})\s+(\S.{1,60})$")
CREDITS_LINE_RE = re.compile(r"^\d+ credits?\.")

splitter = RecursiveCharacterTextSplitter(
    chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP
)


def document_title(pages: list[Document]) -> str:
    """The title line of the running header ('Harbor University - <title>')."""
    for page in pages:
        for line in page.page_content.splitlines():
            if RUNNING_HEADER_RE.match(line):
                return line.split(" - ", 1)[1].strip()
    return pages[0].metadata["source"]


def clean_lines(text: str) -> list[str]:
    """Page text without running header, page line, contents table and empty lines."""
    lines = [line.strip() for line in text.splitlines()]
    lines = [l for l in lines if l and not PAGE_LINE_RE.match(l) and not RUNNING_HEADER_RE.match(l)]

    if "Contents" in lines:  # a table of contents: "N. Title" followed by its page number
        start = lines.index("Contents")
        out = lines[:start]
        i = start + 1
        while i < len(lines) and lines[i] in {"Section", "Page"}:
            i += 1
        while i + 1 < len(lines) and SECTION_RE.match(lines[i]) and lines[i + 1].isdigit():
            i += 2
        lines = out + lines[i:]
    return lines


def is_skipped_page(lines: list[str]) -> bool:
    """Cover pages and the course index carry no rules."""
    text = " ".join(lines)
    return "is a fictional institution" in text or (bool(lines) and lines[0].startswith("Index of"))


def pack(blocks: list[list[str]]) -> list[str]:
    """Join consecutive blocks (lists of lines) into texts of at most CHUNK_SIZE characters."""
    texts: list[str] = []
    current: list[str] = []
    for block in blocks:
        candidate = "\n".join(current + block)
        if current and len(candidate) > config.CHUNK_SIZE:
            texts.append("\n".join(current))
            current = list(block)
        else:
            current = current + block
    if current:
        texts.append("\n".join(current))
    # A single block may still be too long: only then split by characters.
    return [piece for text in texts for piece in splitter.split_text(text)]


def rule_units(lines: list[str]) -> list[tuple[str, list[str]]]:
    """Group a regulations/handbook page by numbered section: [(section heading, lines)]."""
    units: list[tuple[str, list[str]]] = []
    heading, current = "", []
    for line in lines:
        if SECTION_RE.match(line):
            if current:
                units.append((heading, current))
            heading, current = line, [line]
        else:
            current.append(line)
    if current:
        units.append((heading, current))
    return units


def split_subsections(lines: list[str]) -> list[list[str]]:
    """Blocks of a section, each starting at a subsection heading ('7.1 Eligibility')."""
    blocks: list[list[str]] = []
    for line in lines:
        if SUBSECTION_RE.match(line) and blocks:
            blocks.append([line])
        elif not blocks:
            blocks.append([line])
        else:
            blocks[-1].append(line)
    return blocks


def catalogue_units(lines: list[str]) -> list[tuple[str, str, list[str]]]:
    """Split a catalogue page into (course code or '', heading, lines).

    A course entry starts at "CODE Title" followed by an "N credits." line.
    Text before the first entry (department introduction, general pages) is
    one unit headed by the page's first line.
    """
    units: list[tuple[str, str, list[str]]] = []
    code, heading, current = "", lines[0] if lines else "", []
    for i, line in enumerate(lines):
        m = COURSE_HEADING_RE.match(line)
        if m and i + 1 < len(lines) and CREDITS_LINE_RE.match(lines[i + 1]):
            if current:
                units.append((code, heading, current))
            code, heading, current = m.group(1), line, [line]
        else:
            current.append(line)
    if current:
        units.append((code, heading, current))
    return units


def page_passages(page: Document, title: str, department: list[str]) -> list[Document]:
    lines = clean_lines(page.page_content)
    if not lines or is_skipped_page(lines):
        return []

    source = page.metadata["source"]
    number = page.metadata["page"]
    passages: list[Document] = []

    def add(text: str, section: str, course: str = "") -> None:
        context = " - ".join(part for part in (title, section) if part)
        passages.append(
            Document(
                page_content=f"[{context}]\n{text}",
                metadata={"source": source, "page": number, "section": section, "course": course},
            )
        )

    if source == "course-catalogue.pdf":
        # The page's first line names the department ("Computer Science (continued)").
        if not COURSE_HEADING_RE.match(lines[0]):
            department[0] = lines[0].replace("(continued)", "").strip()
        for code, heading, unit_lines in catalogue_units(lines):
            if len(unit_lines) < 2:  # a bare "Computer Science (continued)" heading
                continue
            if code:
                section = f"{department[0]} - {heading}"
                for text in pack([unit_lines]):
                    add(text, section, code)
            else:
                for text in pack([unit_lines]):
                    add(text, heading)
        return passages

    for heading, unit_lines in rule_units(lines):
        for text in pack(split_subsections(unit_lines)):
            add(text, heading)
    return passages


def main() -> None:
    passages: list[Document] = []
    for pdf_path in sorted(config.REGULATIONS_DIR.glob("*.pdf")):
        pages = PyPDFLoader(str(pdf_path)).load()
        for page in pages:
            page.metadata["source"] = pdf_path.name
            page.metadata["page"] = page.metadata["page"] + 1  # 0-based -> footer number
        title = document_title(pages)
        department = [""]
        for page in pages:
            passages.extend(page_passages(page, title, department))

    embeddings = OllamaEmbeddings(model=config.EMBED_MODEL, base_url=config.OLLAMA_URL)
    store = InMemoryVectorStore.from_documents(documents=passages, embedding=embeddings)
    store.dump(str(config.VECTOR_STORE_FILE))
    print(f"Indexed {len(passages)} passages into {config.VECTOR_STORE_FILE.name}")


if __name__ == "__main__":
    main()
