import argparse
import json
import os

from typing import cast
from typing import List

from openai import OpenAI
from openai.types.chat import (
    ChatCompletionMessageParam,
    ChatCompletionMessageToolCall,
    ChatCompletionToolMessageParam,
    ChatCompletionAssistantMessageParam,
    ChatCompletionToolParam,
)

API_KEY = os.getenv("OPENROUTER_API_KEY")
BASE_URL = os.getenv("OPENROUTER_BASE_URL", default="https://openrouter.ai/api/v1")

client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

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

TOOL_WRITE: ChatCompletionToolParam = {
    "type": "function",
    "function": {
        "name": "Write",
        "description": "Write content to a file",
        "parameters": {
            "type": "object",
            "required": ["file_path", "content"],
            "properties": {
                "file_path": {
                    "type": "string",
                    "description": "The path of the file to write to",
                },
                "content": {
                    "type": "string",
                    "description": "The content to write to the file",
                },
            },
        },
    },
}

TOOL_BASH: ChatCompletionToolParam = {
    "type": "function",
    "function": {
        "name": "Bash",
        "description": "Execute a shell command",
        "parameters": {
            "type": "object",
            "required": ["command"],
            "properties": {
                "command": {"type": "string", "description": "The command to execute"}
            },
        },
    },
}

TOOL_HANDLERS = {
    "Read": lambda args: read_file(args["file_path"]),
    "Write": lambda args: write_file(args["file_path"], args["content"]),
    "Bash": lambda args: os.popen(args["command"]).read(),
}


def read_file(file_path: str) -> str:
    with open(file_path, "r") as f:
        return f.read()


def write_file(file_path: str, content: str) -> str:
    with open(file_path, "w") as f:
        f.write(content)
    return f"Wrote to {file_path} successfully."


def call_llm(model, messages: List[ChatCompletionMessageParam]):
    chat = client.chat.completions.create(
        model=model,
        messages=messages,
        tools=[TOOL_FILE, TOOL_WRITE, TOOL_BASH],
    )

    if not chat.choices or len(chat.choices) == 0:
        raise RuntimeError("no choices in response")

    choice = chat.choices[0]

    # handle tool calls recurisively
    if choice.message.tool_calls:
        messages.append(
            cast(
                ChatCompletionAssistantMessageParam,
                choice.message.model_dump(exclude_none=True),
            )
        )

        for tool_call in choice.message.tool_calls:
            tool_message = handle_tool_call(tool_call)
            messages.append(tool_message)

        messages = call_llm(model, messages)

    # simple assistence response
    elif choice.message.content:
        messages.append(
            {
                "role": choice.message.role,
                "content": choice.message.content,
            }
        )

    return messages


def handle_tool_call(
    tool_call: ChatCompletionMessageToolCall,
) -> ChatCompletionToolMessageParam:
    name = tool_call.function.name
    args_str = tool_call.function.arguments
    args = json.loads(args_str)

    if name not in TOOL_HANDLERS:
        raise ValueError(f"No handler for function {name}")

    response = TOOL_HANDLERS[name](args)

    return {"role": "tool", "tool_call_id": tool_call.id, "content": response}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("-p", required=True)
    p.add_argument("-m", default="anthropic/claude-haiku-4.5")
    args = p.parse_args()

    if not API_KEY:
        raise RuntimeError("OPENROUTER_API_KEY is not set")

    model = args.m

    messages: List[ChatCompletionMessageParam] = [{"role": "user", "content": args.p}]

    response = call_llm(model, messages)

    out = response[-1].get("content").strip()

    print(out)


if __name__ == "__main__":
    main()
