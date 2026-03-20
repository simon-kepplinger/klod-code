import argparse
import os
import sys
import json

from typing import List
from openai import OpenAI, responses
from openai.types.chat import (
    ChatCompletionMessageToolCall,
    ChatCompletionToolParam,
)

API_KEY = os.getenv("OPENROUTER_API_KEY")
BASE_URL = os.getenv("OPENROUTER_BASE_URL", default="https://openrouter.ai/api/v1")


TOOL_FILE: ChatCompletionToolParam = {
    "type": "function",
    "function": {
        "name": "Read",
        "description": "Read and return the contents of a file",
        "parameters": {
            "type": "object",
            "properties": {
                "file_path": {
                    "type": "string",
                    "description": "The path to the file to read",
                }
            },
            "required": ["file_path"],
        },
    },
}

TOOL_HANDLERS = {
    "Read": lambda args: read_file(args["file_path"]),
}


def read_file(file_path: str) -> str:
    with open(file_path, "r") as f:
        return f.read()


def handle_tool_call(tool_call: ChatCompletionMessageToolCall):
    name = tool_call.function.name
    args_str = tool_call.function.arguments
    args = json.loads(args_str)

    if name not in TOOL_HANDLERS:
        raise ValueError(f"No handler for function {name}")

    return TOOL_HANDLERS[name](args)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("-p", required=True)
    p.add_argument("-m", default="anthropic/claude-haiku-4.5")
    args = p.parse_args()

    if not API_KEY:
        raise RuntimeError("OPENROUTER_API_KEY is not set")

    client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

    chat = client.chat.completions.create(
        model=args.m,
        messages=[{"role": "user", "content": args.p}],
        tools=[TOOL_FILE],
    )

    if not chat.choices or len(chat.choices) == 0:
        raise RuntimeError("no choices in response")

    # You can use print statements as follows for debugging, they'll be visible when running tests.
    print("Logs from your program will appear here!", file=sys.stderr)

    choice = chat.choices[0]

    response = []

    if choice.message.tool_calls:
        for tool_call in choice.message.tool_calls:
            response.append(handle_tool_call(tool_call))

    if choice.message.content:
        response.append(choice.message.content)

    print("\n".join(response))


if __name__ == "__main__":
    main()
