"""Check that your environment is ready for the project.

    python check_setup.py

Checks the Python version, the installed packages, the Ollama server and
models, and the data files, and prints how to fix anything that is missing.
"""

import importlib
import json
import sys
import urllib.request

import config

PACKAGES = ["langchain", "langchain_core", "langchain_ollama", "langchain_mcp_adapters", "mcp",
            "langchain_community", "langchain_text_splitters", "pypdf", "pydantic"]
failures = 0


def report(ok: bool, what: str, fix: str = ""):
    global failures
    print(f"  [{'ok' if ok else 'FAIL'}] {what}")
    if not ok:
        failures += 1
        if fix:
            print(f"         fix: {fix}")


def ollama(path: str, body: dict | None = None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(config.OLLAMA_URL + path, data, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)


def main():
    print("Python")
    report((3, 11) <= sys.version_info[:2] <= (3, 13), f"Python {sys.version.split()[0]} (3.11 to 3.13)",
           "run everything through `uv run`, which uses the repository's Python")

    print("Packages")
    for name in PACKAGES:
        try:
            importlib.import_module(name)
            report(True, name)
        except ImportError:
            report(False, name, "run `uv sync` in the repository folder, then `uv run python check_setup.py`")

    print("Ollama")
    try:
        tags = ollama("/api/tags")
        report(True, f"server running at {config.OLLAMA_URL}")
        have = {m["name"] for m in tags.get("models", [])}
        have |= {n.removesuffix(":latest") for n in have}
        for model in (config.CHAT_MODEL, config.EMBED_MODEL):
            report(model in have, f"model {model}", f"ollama pull {model}")
        if config.EMBED_MODEL in have:
            try:
                vec = ollama("/api/embed", {"model": config.EMBED_MODEL, "input": ["test"]})["embeddings"][0]
                report(len(vec) > 0, f"{config.EMBED_MODEL} returns embeddings ({len(vec)} dimensions)")
            except Exception as e:  # noqa: BLE001
                report(False, f"{config.EMBED_MODEL} embedding call", str(e))
    except Exception:  # noqa: BLE001
        report(False, f"server running at {config.OLLAMA_URL}",
               "install Ollama from https://ollama.com and start it (open the app, or run `ollama serve`)")

    print("Data")
    pdfs = sorted(config.REGULATIONS_DIR.glob("*.pdf"))
    report(len(pdfs) == 3, f"{len(pdfs)} regulation PDFs in {config.REGULATIONS_DIR.relative_to(config.ROOT)}",
           "restore data/regulations/ from the starter repository")
    for path in (config.STUDENTS_FILE, config.COURSES_FILE):
        try:
            json.loads(path.read_text())
            report(True, str(path.relative_to(config.ROOT)))
        except (OSError, ValueError):
            report(False, str(path.relative_to(config.ROOT)), "restore it from the starter repository")
    for path in (config.QUESTIONS_FILE, config.EXPECTED_FILE, config.PRICES_FILE):
        report(path.exists(), str(path.relative_to(config.ROOT)), "restore it from the starter repository")

    print()
    print("All checks passed. You're ready to start." if not failures else f"{failures} check(s) failed; see the fixes above.")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
