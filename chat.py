"""Chat mode: a conversation with one student.

    uv run python chat.py

- Uses the assistant from assistant.py, the same one batch.py uses.
- Prints a progress line before each tool call.
- Streams each reply as it is written (bonus). Text the assistant adds after
  the reply (a "Sources:" line) is printed when the stream ends.
- Remembers earlier turns within the session (assistant.py keeps the history).
- On quit, prints the total input and output tokens for the session.
"""

import asyncio
from typing import Any

from assistant import CHAT_SYSTEM_PROMPT, RegistrationAssistant, print_tool_progress


async def run_chat() -> None:
    async with RegistrationAssistant(system_prompt=CHAT_SYSTEM_PROMPT) as assistant:
        messages = assistant.new_conversation()
        print("Harbor University registration assistant (type 'quit' to exit)")

        while True:
            try:
                user_input = input("\nyou: ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not user_input:
                continue
            if user_input.lower() in {"quit", "exit"}:
                break

            started = False

            def on_tool_call(tool_name: str, args: dict[str, Any]) -> None:
                nonlocal started
                if started:  # text the model wrote before deciding to call a tool
                    print()
                    started = False
                print_tool_progress(tool_name, args)

            def on_token(text: str) -> None:
                nonlocal started
                if not started:
                    if not text.strip():
                        return
                    print("assistant: ", end="", flush=True)
                    started = True
                    text = text.lstrip()
                print(text, end="", flush=True)

            try:
                result = await assistant.ask(
                    user_input,
                    messages=messages,
                    on_tool_call=on_tool_call,
                    stream=True,
                    on_token=on_token,
                )
            except Exception as exc:  # noqa: BLE001 - keep the session alive
                print(f"\nassistant: sorry, something went wrong ({exc}).")
                continue

            if started:
                if result.appendix:
                    print(result.appendix, end="")
                print()
            else:
                print(f"assistant: {result.answer}")

        print(
            f"Session tokens: {assistant.total_input_tokens:,} in, "
            f"{assistant.total_output_tokens:,} out"
        )


def main() -> None:
    asyncio.run(run_chat())


if __name__ == "__main__":
    main()
