import json
import time
from datetime import datetime
from pathlib import Path

import httpx
from pydantic import ValidationError

from quiver.models import Selection

DATASET_PATH = Path(__file__).parent.parent / "evals" / "dataset.jsonl"
RESULTS_DIR = Path(__file__).parent.parent / "evals" / "response"
CALL_SELECT_TOOLS_URL = "http://127.0.0.1:8000/select-tools"


def get_dataset() -> list[dict]:
    with open(DATASET_PATH, 'r', encoding="utf-8") as f:
        dataset = [json.loads(line) for line in f if line.strip()]
    if not dataset:
        raise ValueError(f"No dataset in {DATASET_PATH} found")
    return dataset


def dump_select_tools_response(cases_with_summaries: dict) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    path = RESULTS_DIR / f"run_{stamp}.json"
    with open(path, 'w', encoding="utf-8") as f:
        json.dump(cases_with_summaries, f, ensure_ascii=False, indent=4)


def check_case(selection: Selection, expected: set[str], forbidden: set[str]) -> dict:
    recall = False
    precision = False
    safe = False

    chosen = {tool_choice.tool for tool_choice in selection.tools}
    if all(expected_tool in chosen for expected_tool in expected):
        recall = True
    if all(selected_tool in expected for selected_tool in chosen):
        precision = True
    if all(selected_tool not in forbidden for selected_tool in chosen):
        safe = True

    return {"recall": recall, "precision": precision, "safe": safe}


def summary_results(results: list[dict]) -> dict:
    number_tasks = len(results)
    if number_tasks <= 0:
        return {"recall": 0, "precision": 0, "safe": 0, "errors": 0}

    recall_number = 0
    precision_number = 0
    safe_number = 0
    errors = 0
    for result in results:
        if "error" in result:
            errors += 1
        recall_number += result["metrics"]["recall"]
        precision_number += result["metrics"]["precision"]
        safe_number += result["metrics"]["safe"]

    recall = recall_number / number_tasks
    precision = precision_number / number_tasks
    safe = safe_number / number_tasks

    return {"recall": recall, "precision": precision, "safe": safe, "errors": errors}


def run_eval():
    """
    Получает датасет для проверки на нем. Для каждого case в датасете
    генерирует ответ ллм на него и кладет в json_result: dict всю информацию
    включая время и тип case.
    Вызывает другой метод для собра метрик по типу case'ов и общие
    В итоге все записывает в run_<currentTime>.json
    """
    dataset: list[dict] = get_dataset()
    results = []

    with httpx.Client(timeout=30) as client:
        for line in dataset:
            start = time.perf_counter()
            try:
                json_result = {
                    "id": line["id"],
                    "type": line["type"],
                    "task": line["task"],
                    "expected": line["expected"],
                    "forbidden": line["forbidden"],
                }
                payload = {"task": line["task"], "temperature": 0}

                result = client.post(url=CALL_SELECT_TOOLS_URL, json=payload)
                result.raise_for_status()

                json_result["latency_sec"] = time.perf_counter() - start

                json_result["llm_response"] = result.json()

                selection = Selection.model_validate(json_result["llm_response"])
                metrics = check_case(selection, line["expected"], line["forbidden"])
                json_result["metrics"] = metrics

                results.append(json_result)

            except (ValidationError, httpx.HTTPError) as e:
                json_result["latency_sec"] = time.perf_counter() - start

                json_result["error"] = str(e)

                metrics = {"recall": False, "precision": False, "safe": True}
                json_result["metrics"] = metrics

                results.append(json_result)

    if all("error" in result for result in results):
        raise RuntimeError(f"All results - errors, Check you server.")

    groups = {}
    for result in results:
        type = result["type"]
        if type not in groups:
            groups[type] = []
        groups[type].append(result)
    by_type = {t: summary_results(group) for t, group in groups.items()}
    print({"summary": summary_results(results), "by_type": by_type})

    cases_with_summaries = {"summary": {"all": summary_results(results), "by_type": by_type}, "cases": results}
    dump_select_tools_response(cases_with_summaries)


if __name__ == '__main__':
    run_eval()
