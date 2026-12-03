import json
import os
from pathlib import Path

from openai import OpenAI
from openai.types.chat.chat_completion import Choice
from pydantic import ValidationError
from quiver.models import Selection

from quiver.exceptions.selection_error import SelectionError

MAX_ATTEMPTS = 3

SYSTEM_PROMPT = (
    "You help select tools. Select tools strictly from the list below and do not add extra ones.\n"
    "List format: tool name - short description of when to use it.\n"
    "Select the tools needed throughout the entire chain of work, not only the ones needed at the first step: "
    "if the task contains several actions, split it into actions and pick a suitable tool for each of them.\n"
    "If the task does not make clear which of several similar tools is meant, return all of them.\n"
    "Do not pick a tool that only looks similar to the needed action but cannot perform it.\n"
    "Return an empty list only if you are sure that no tool in the list can perform any action of the task.\n"
    'Answer only with JSON: {"tools": [{"tool": "<tool name>", "reason": "<why>"}]}\n'
)


def select_tool(task: str, temperature: float, catalog: dict[str, str], client: OpenAI) -> Selection:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT + format_catalog(catalog)},
        {"role": "user", "content": task},
    ]

    last_error = None
    for _ in range(MAX_ATTEMPTS):
        choice = call_llm(messages, temperature, client)
        try:
            selection = parse_choice(choice, catalog)

        except SelectionError as e:
            last_error = e

            if choice.message.content:
                messages.append({"role": "assistant", "content": str(choice.message.content)})

            if choice.finish_reason == "length":
                messages.append({"role": "user", "content": "Answer was cut off, get shorter answer"})
            else:
                messages.append({"role": "user", "content": "Your answer is invalid: " + str(last_error)})

        else:
            return selection

    raise SelectionError(f"Failed after {MAX_ATTEMPTS} attempts: {last_error}") from last_error


def call_llm(messages, temperature: float, client: OpenAI) -> Choice:
    response = client.chat.completions.create(
        model=os.environ["LLM_MODEL"],
        temperature=temperature,
        max_tokens=700,
        messages=messages,
    )

    return response.choices[0]


def parse_choice(choice: Choice, catalog: dict[str, str]) -> Selection:
    if choice.finish_reason == "length": raise SelectionError("Model ran out of output tokens")
    if not choice.message.content: raise SelectionError("Model didn't output anything")
    try:
        selection = Selection.model_validate_json(extract_json(choice.message.content))
    except ValidationError as e:
        raise SelectionError(f"Invalid model output: {e}") from e
    validate_tool_name(selection, catalog)

    return selection


def extract_json(content: str) -> str:
    start, end = content.find("{"), content.rfind("}")
    if start == -1 or end < start:
        return content
    return content[start:end + 1]


def get_catalog_dict(path: Path) -> dict[str, str]:
    with open(path, 'r', encoding="utf-8") as f:
        data = json.load(f)

    if not data: raise SelectionError("No tools in catalog json")

    catalog = {}
    for d in data:
        catalog[d["name"]] = d["description"]

    return catalog


def format_catalog(catalog: dict[str, str]) -> str:
    return '\n'.join(name + " - " + description for name, description in catalog.items())


def validate_tool_name(selection: Selection, catalog: dict[str, str]) -> None:
    for tool_choice in selection.tools:
        if tool_choice.tool not in catalog: raise SelectionError(f"Tool {tool_choice.tool} not in catalog")


def create_client() -> OpenAI:
    return OpenAI(
        api_key=os.environ["LLM_API_KEY"],
        base_url=os.environ["LLM_BASE_URL"],
        project=os.environ["LLM_FOLDER_ID"],
    )
