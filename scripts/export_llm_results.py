"""Export reproducible LLM results without raw API metadata."""

import json
from pathlib import Path

from finentity.config import DATA_DIR
from finentity.llm import LLMEvaluationCache, LLMResult, experiment_path


def export_result(result: LLMResult) -> LLMResult:
    return {
        "paragraph_id": result["paragraph_id"],
        "input_text": result["input_text"],
        "response_id": "",
        "model": result["model"],
        "status": result["status"],
        "output_text": result["output_text"],
        "input_tokens": result["input_tokens"],
        "output_tokens": result["output_tokens"],
        "reasoning_tokens": result["reasoning_tokens"],
        "seconds": result["seconds"],
        "api_response": {"usage": result["api_response"].get("usage")},
        "api_headers": {},
    }


def export_cache(source: Path, destination: Path) -> int:
    cache: LLMEvaluationCache = json.loads(source.read_text(encoding="utf-8"))
    if source.name != experiment_path(cache["experiment"]).name:
        raise ValueError(f"Unexpected experiment filename: {source.name}")
    snapshot: LLMEvaluationCache = {
        "experiment": cache["experiment"],
        "results": [export_result(result) for result in cache["results"]],
        "failures": [
            {
                "paragraph_id": failure["paragraph_id"],
                "error_type": failure["error_type"],
                "status_code": failure["status_code"],
                "request_id": None,
            }
            for failure in cache["failures"]
        ],
    }
    destination.write_text(
        json.dumps(snapshot, ensure_ascii=False, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    return len(snapshot["results"])


def main() -> None:
    processed = DATA_DIR / "processed"
    source = processed / "llm_runs"
    destination = processed / "llm_results"
    files = sorted(source.glob("*.json"))
    if not files:
        raise ValueError("No local LLM runs to export.")
    destination.mkdir(parents=True, exist_ok=True)
    total = sum(export_cache(path, destination / path.name) for path in files)
    print(f"Exported {total} responses from {len(files)} experiments.")


if __name__ == "__main__":
    main()
