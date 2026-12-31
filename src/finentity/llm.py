import hashlib
import json
import time
from pathlib import Path
from typing import Literal, NotRequired, TypedDict

from dotenv import dotenv_values
from openai import APIError, APIStatusError, OpenAI
from tqdm.auto import tqdm

from finentity.config import DATA_DIR, ROOT
from finentity.data import Paragraph
from finentity.llm_output import PositionMode, find_occurrences


def find_development_candidates(
    paragraphs: list[Paragraph],
    split: dict[int, str],
) -> dict[str, list[Paragraph]]:
    candidates: dict[str, list[Paragraph]] = {
        "single_positive": [],
        "single_neutral": [],
        "single_negative": [],
        "mixed_entities": [],
        "repeated_different": [],
        "repeated_same": [],
        "dense_tickers": [],
    }

    for paragraph in paragraphs:
        if split[paragraph["id"]] == "test":
            continue

        entities = paragraph["entities"]
        sentiments: set[str] = set()
        sentiments_by_name: dict[str, list[str]] = {}

        for entity in entities:
            name = entity["text"]
            sentiment = entity["sentiment"]
            sentiments.add(sentiment)
            if name not in sentiments_by_name:
                sentiments_by_name[name] = []
            sentiments_by_name[name].append(sentiment)

        if len(entities) == 1:
            label = entities[0]["sentiment"].lower()
            candidates[f"single_{label}"].append(paragraph)

        if len(sentiments_by_name) > 1 and len(sentiments) > 1:
            candidates["mixed_entities"].append(paragraph)

        repeated_different = False
        repeated_same = False
        for labels in sentiments_by_name.values():
            if len(labels) > 1:
                if len(set(labels)) > 1:
                    repeated_different = True
                else:
                    repeated_same = True

        if repeated_different:
            candidates["repeated_different"].append(paragraph)
        if repeated_same:
            candidates["repeated_same"].append(paragraph)
        if len(entities) >= 5 and "<" in paragraph["text"]:
            candidates["dense_tickers"].append(paragraph)

    return candidates


def build_prompt_with_examples(prompt: str, examples: list[Paragraph]) -> str:
    sections = [prompt]
    for number, example in enumerate(examples, 1):
        answers: list[dict[str, str | int]] = []
        for entity in example["entities"]:
            positions = find_occurrences(example["text"], entity["text"])
            occurrence = positions.index((entity["start"], entity["end"])) + 1
            answers.append(
                {
                    "text": entity["text"],
                    "occurrence": occurrence,
                    "sentiment": entity["sentiment"],
                }
            )
        sections.append(
            f"Example {number}:\nParagraph: {example['text']}\n"
            f"Answer: {json.dumps(answers, ensure_ascii=False)}"
        )
    return "\n\n".join(sections)


class DynamicPrompt(TypedDict):
    example_ids: list[int]
    prompt: str


def build_dynamic_prompts(
    prompt: str, examples_by_id: dict[int, list[Paragraph]]
) -> dict[str, DynamicPrompt]:
    return {
        str(paragraph_id): {
            "example_ids": [example["id"] for example in examples],
            "prompt": build_prompt_with_examples(prompt, examples),
        }
        for paragraph_id, examples in examples_by_id.items()
    }


ReasoningLevel = Literal["low", "medium"]


class LLMExperiment(TypedDict):
    model: str
    reasoning_effort: ReasoningLevel
    prompt: str
    max_output_tokens: int
    position_mode: NotRequired[PositionMode]
    repetition: NotRequired[int]
    dynamic_prompts: NotRequired[dict[str, DynamicPrompt]]


class LLMResult(TypedDict):
    paragraph_id: int
    input_text: str
    response_id: str
    model: str
    status: str | None
    output_text: str
    input_tokens: int | None
    output_tokens: int | None
    reasoning_tokens: int | None
    seconds: float
    api_response: dict[str, object]
    api_headers: dict[str, str]


class LLMRun(TypedDict):
    experiment: LLMExperiment
    results: list[LLMResult]


class LLMRequestFailure(TypedDict):
    paragraph_id: int
    error_type: str
    status_code: int | None
    request_id: str | None


class LLMEvaluationCache(TypedDict):
    experiment: LLMExperiment
    results: list[LLMResult]
    failures: list[LLMRequestFailure]


def create_llm_client(run_requests: bool) -> OpenAI | None:
    if not run_requests:
        return None

    api_key = dotenv_values(ROOT / ".env").get("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("Set OPENAI_API_KEY in the project's .env file.")

    return OpenAI(api_key=api_key, max_retries=0, timeout=120.0)


def experiment_path(experiment: LLMExperiment) -> Path:
    config = json.dumps(experiment, sort_keys=True)
    fingerprint = hashlib.sha256(config.encode("utf-8")).hexdigest()[:16]
    name = f"{experiment['model']}_{experiment['reasoning_effort']}_{fingerprint}"
    return DATA_DIR / "processed" / "llm_runs" / f"{name}.json"


def send_llm_request(
    client: OpenAI,
    experiment: LLMExperiment,
    paragraph: Paragraph,
) -> LLMResult:
    instructions = experiment["prompt"]
    if "dynamic_prompts" in experiment:
        instructions = experiment["dynamic_prompts"][str(paragraph["id"])]["prompt"]
    start_time = time.perf_counter()
    raw_response = client.responses.with_raw_response.create(
        model=experiment["model"],
        reasoning={"effort": experiment["reasoning_effort"]},
        instructions=instructions,
        input=paragraph["text"],
        max_output_tokens=experiment["max_output_tokens"],
        store=False,
    )
    response = raw_response.parse()
    usage = response.usage
    api_headers = {
        name: value
        for name, value in raw_response.headers.items()
        if name.startswith("x-ratelimit-")
        or name in ("x-request-id", "openai-processing-ms", "openai-version", "date")
    }
    return {
        "paragraph_id": paragraph["id"],
        "input_text": paragraph["text"],
        "response_id": response.id,
        "model": response.model,
        "status": response.status,
        "output_text": response.output_text,
        "input_tokens": usage.input_tokens if usage else None,
        "output_tokens": usage.output_tokens if usage else None,
        "reasoning_tokens": usage.output_tokens_details.reasoning_tokens
        if usage
        else None,
        "seconds": time.perf_counter() - start_time,
        "api_response": raw_response.http_response.json(),
        "api_headers": api_headers,
    }


def replace_cache_file(source: Path, destination: Path) -> None:
    for attempt in range(3):
        try:
            source.replace(destination)
            return
        except PermissionError:
            if attempt == 2:
                raise
            time.sleep(0.2)


def load_experiment_cache(path: Path, experiment: LLMExperiment) -> LLMEvaluationCache:
    cache: LLMEvaluationCache = {
        "experiment": experiment,
        "results": [],
        "failures": [],
    }
    snapshot_path = path.parent.parent / "llm_results" / path.name
    cache_path = path if path.exists() else snapshot_path
    if cache_path.exists():
        cache = json.loads(cache_path.read_text(encoding="utf-8"))
        if cache["experiment"] != experiment:
            raise ValueError("The cached experiment configuration does not match.")

    temporary_path = path.with_suffix(".tmp")
    if not temporary_path.exists():
        return cache

    try:
        temporary_cache: LLMEvaluationCache = json.loads(
            temporary_path.read_text(encoding="utf-8")
        )
    except json.JSONDecodeError:
        print("Incomplete temporary cache. Using the last saved responses.")
        return cache

    if temporary_cache["experiment"] != experiment:
        raise ValueError("The temporary cache configuration does not match.")
    if (
        temporary_cache["results"][: len(cache["results"])] != cache["results"]
        or temporary_cache["failures"][: len(cache["failures"])] != cache["failures"]
    ):
        raise ValueError("The temporary cache does not contain the saved responses.")
    paragraph_ids = [result["paragraph_id"] for result in temporary_cache["results"]]
    if len(paragraph_ids) != len(set(paragraph_ids)):
        raise ValueError("The temporary cache contains duplicate paragraph IDs.")

    replace_cache_file(temporary_path, path)
    print("Recovered temporary cache.")
    return temporary_cache


def save_experiment_cache(path: Path, cache: LLMEvaluationCache) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(".tmp")
    temporary_path.write_text(
        json.dumps(cache, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    replace_cache_file(temporary_path, path)


def send_and_save_llm_request(
    client: OpenAI,
    paragraph: Paragraph,
    cache: LLMEvaluationCache,
    path: Path,
) -> LLMResult:
    try:
        result = send_llm_request(client, cache["experiment"], paragraph)
    except APIError as error:
        status_error = error if isinstance(error, APIStatusError) else None
        cache.setdefault("failures", []).append(
            {
                "paragraph_id": paragraph["id"],
                "error_type": type(error).__name__,
                "status_code": status_error.status_code if status_error else None,
                "request_id": status_error.request_id if status_error else None,
            }
        )
        save_experiment_cache(path, cache)
        raise

    cache["results"].append(result)
    save_experiment_cache(path, cache)
    return result


def run_llm_experiment(
    experiment: LLMExperiment,
    paragraphs: list[Paragraph],
    client: OpenAI | None,
) -> list[LLMResult]:
    path = experiment_path(experiment)
    cache = load_experiment_cache(path, experiment)

    cached_results = {result["paragraph_id"]: result for result in cache["results"]}
    cached_count = sum(paragraph["id"] in cached_results for paragraph in paragraphs)
    print(f"{experiment['model']}: {cached_count}/{len(paragraphs)} responses cached.")
    if client is None:
        print("API requests disabled.")
    else:
        print(f"New requests: {len(paragraphs) - cached_count}")

    results: list[LLMResult] = []

    progress = tqdm(
        paragraphs,
        desc=experiment["model"],
        unit="paragraph",
        disable=client is None or cached_count == len(paragraphs),
    )
    for paragraph in progress:
        paragraph_id = paragraph["id"]
        if paragraph_id in cached_results:
            result = cached_results[paragraph_id]
            if result["input_text"] != paragraph["text"]:
                raise ValueError(f"Cached input changed for paragraph {paragraph_id}.")
        elif client is not None:
            result = send_and_save_llm_request(client, paragraph, cache, path)
            cached_results[paragraph_id] = result
        else:
            continue

        results.append(result)

    return results


def compare_llm_models(
    models: tuple[str, ...],
    paragraphs: list[Paragraph],
    prompt: str,
    reasoning_effort: ReasoningLevel,
    max_output_tokens: int,
    client: OpenAI | None,
    *,
    position_mode: PositionMode = "direct",
    repetition: int = 1,
    dynamic_prompts: dict[str, DynamicPrompt] | None = None,
) -> list[LLMRun]:
    runs: list[LLMRun] = []
    for model in models:
        experiment: LLMExperiment = {
            "model": model,
            "reasoning_effort": reasoning_effort,
            "prompt": prompt,
            "max_output_tokens": max_output_tokens,
        }
        if position_mode != "direct":
            experiment["position_mode"] = position_mode
        if repetition != 1:
            experiment["repetition"] = repetition
        if dynamic_prompts is not None:
            experiment["dynamic_prompts"] = dynamic_prompts
        print("Output limit:", max_output_tokens)
        results = run_llm_experiment(experiment, paragraphs, client)
        runs.append({"experiment": experiment, "results": results})
    return runs
