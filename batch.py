"""Batch mode: answer every question in a CSV file.

    uv run python batch.py data/questions.csv

- Uses the assistant from assistant.py, the same one chat.py uses.
- Answers each question in the file (columns: question_id, question) and
  writes answers.jsonl, one AnswerRecord (Pydantic) per line.
- A question that fails (Ollama or tool error) still gets a line, with the
  error in the answer, so one failure does not lose the rest of the run.
- At the end, prints the total tokens and the cost at commercial prices
  (prices.json).
"""

import asyncio
import csv
import json
import sys
from pathlib import Path

from pydantic import BaseModel

import config
from assistant import BATCH_SYSTEM_PROMPT, RegistrationAssistant, Source


class AnswerRecord(BaseModel):
    question_id: str
    answer: str
    sources: list[Source]
    tools_used: list[str]
    input_tokens: int
    output_tokens: int


def print_cost_summary(total_in: int, total_out: int) -> None:
    print(f"\nTotal tokens: {total_in:,} input, {total_out:,} output")
    prices = json.loads(config.PRICES_FILE.read_text(encoding="utf-8"))
    default_model = config.PRICE_MODEL or prices["default"]
    currency = prices.get("currency", "USD")
    for model_name, rates in prices["models"].items():
        cost = total_in / 1_000_000 * rates["input"] + total_out / 1_000_000 * rates["output"]
        tag = " (default)" if model_name == default_model else ""
        print(f"  {model_name}{tag}: {cost:.4f} {currency}")


async def run_batch(csv_path: Path) -> None:
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    async with RegistrationAssistant(system_prompt=BATCH_SYSTEM_PROMPT) as assistant:
        with config.ANSWERS_FILE.open("w", encoding="utf-8") as out:
            for i, row in enumerate(rows, start=1):
                qid = row["question_id"].strip()
                question = row["question"].strip()
                print(f"[{i}/{len(rows)}] {qid}...", flush=True)
                try:
                    result = await assistant.ask(question)
                    record = AnswerRecord(
                        question_id=qid,
                        answer=result.answer,
                        sources=result.sources,
                        tools_used=result.tools_used,
                        input_tokens=result.input_tokens,
                        output_tokens=result.output_tokens,
                    )
                except Exception as exc:  # noqa: BLE001 - one failure must not end the run
                    print(f"  failed: {exc}", flush=True)
                    record = AnswerRecord(
                        question_id=qid,
                        answer=f"The assistant failed on this question: {exc}",
                        sources=[],
                        tools_used=[],
                        input_tokens=0,
                        output_tokens=0,
                    )
                out.write(record.model_dump_json() + "\n")
                out.flush()

        print_cost_summary(assistant.total_input_tokens, assistant.total_output_tokens)


def main() -> None:
    if len(sys.argv) != 2:
        print("Usage: uv run python batch.py <questions.csv>")
        sys.exit(1)
    asyncio.run(run_batch(Path(sys.argv[1])))


if __name__ == "__main__":
    main()
