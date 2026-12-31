import json
from collections import Counter
from typing import TypedDict

import pandas as pd
from openai.types.responses.response_usage import ResponseUsage

from finentity.config import DATA_DIR
from finentity.data import Entity, Paragraph
from finentity.llm import LLMResult, LLMRun
from finentity.llm_output import PositionMode, parse_llm_prediction
from finentity.metrics import Scores, scores_from_counts, span_scores, strict_scores
from finentity.ner import Span


class LLMEvaluation(TypedDict):
    strict: Scores
    spans: Scores
    invalid_json: int
    invalid_entities: int
    text_mismatches: int
    incomplete_responses: int
    extra_reuters_codes: int


def evaluate_spans(
    expected: list[list[Entity]],
    predicted: list[list[Entity]],
    invalid_entities: int = 0,
) -> Scores:
    expected_spans: list[list[Span]] = []
    predicted_spans: list[list[Span]] = []
    for entities in expected:
        expected_spans.append(
            [{"start": e["start"], "end": e["end"]} for e in entities]
        )
    for entities in predicted:
        predicted_spans.append(
            [{"start": e["start"], "end": e["end"]} for e in entities]
        )
    scores = span_scores(expected_spans, predicted_spans)
    return scores_from_counts(
        scores["correct"], scores["predicted"] + invalid_entities, scores["expected"]
    )


def evaluate_llm_results(
    paragraphs: list[Paragraph],
    results: list[LLMResult],
    position_mode: PositionMode = "direct",
) -> LLMEvaluation:
    results_by_id = {result["paragraph_id"]: result for result in results}
    if set(results_by_id) != {paragraph["id"] for paragraph in paragraphs}:
        raise ValueError("The evaluation is incomplete.")

    expected: list[list[Entity]] = []
    predicted: list[list[Entity]] = []
    invalid_json = 0
    invalid_entities = 0
    text_mismatches = 0
    incomplete_responses = 0
    extra_reuters_codes = 0

    for paragraph in paragraphs:
        result = results_by_id[paragraph["id"]]
        parsed = parse_llm_prediction(
            result["output_text"], paragraph["text"], position_mode
        )
        expected.append(paragraph["entities"])
        predicted.append(parsed["entities"])
        invalid_json += int(not parsed["valid_json"])
        invalid_entities += parsed["invalid_entities"]
        text_mismatches += parsed["text_mismatches"]
        incomplete_responses += int(result["status"] != "completed")

        expected_names = Counter(e["text"] for e in paragraph["entities"])
        predicted_names = Counter(parsed["raw_names"])
        for name, count in (predicted_names - expected_names).items():
            if f"<{name.strip('<>')}>" in paragraph["text"]:
                extra_reuters_codes += count

    strict = strict_scores(expected, predicted)
    strict = scores_from_counts(
        strict["correct"], strict["predicted"] + invalid_entities, strict["expected"]
    )
    return {
        "strict": strict,
        "spans": evaluate_spans(expected, predicted, invalid_entities),
        "invalid_json": invalid_json,
        "invalid_entities": invalid_entities,
        "text_mismatches": text_mismatches,
        "incomplete_responses": incomplete_responses,
        "extra_reuters_codes": extra_reuters_codes,
    }


def evaluate_possessive_mentions(
    paragraphs: list[Paragraph], results: list[LLMResult]
) -> tuple[int, int]:
    results_by_id = {result["paragraph_id"]: result for result in results}
    correct = 0
    expected = 0
    for paragraph in paragraphs:
        text = paragraph["text"]
        parsed = parse_llm_prediction(
            results_by_id[paragraph["id"]]["output_text"], text, "python"
        )
        predicted_spans = {
            (entity["start"], entity["end"]) for entity in parsed["entities"]
        }
        for entity in paragraph["entities"]:
            if text[entity["end"] :].startswith(("'s", "\u2019s")):
                expected += 1
                if (entity["start"], entity["end"]) in predicted_spans:
                    correct += 1
    return correct, expected


class BertEvaluation(TypedDict):
    strict: Scores
    spans: Scores


def evaluate_bert_cv(paragraphs: list[Paragraph]) -> BertEvaluation:
    path = DATA_DIR / "processed" / "sentiment_bert_cv_predictions.json"
    saved: dict[str, dict[str, str]] = json.loads(path.read_text(encoding="utf-8"))
    by_id = {paragraph["id"]: paragraph for paragraph in paragraphs}
    predictions_by_id: dict[int, list[Entity]] = {}
    for key, sentiment in saved["entités du NER"].items():
        paragraph_id, start, end = map(int, key.split(":"))
        if paragraph_id not in by_id:
            continue
        paragraph = by_id[paragraph_id]
        predictions_by_id.setdefault(paragraph_id, []).append(
            {
                "start": start,
                "end": end,
                "text": paragraph["text"][start:end],
                "sentiment": sentiment,
            }
        )

    expected = [paragraph["entities"] for paragraph in paragraphs]
    predicted = [predictions_by_id.get(paragraph["id"], []) for paragraph in paragraphs]
    return {
        "strict": strict_scores(expected, predicted),
        "spans": evaluate_spans(expected, predicted),
    }


class TokenPrices(TypedDict):
    input: float
    output: float
    cached_input: float
    cache_write_30m: float
    cache_write_12h: float


# USD per million tokens, standard tier, as of 30 December 2026.
# https://developers.openai.com/api/docs/pricing
TOKEN_PRICES: dict[str, TokenPrices] = {
    "gpt-6-luna": {
        "input": 0.10,
        "output": 0.50,
        "cached_input": 0.01,
        "cache_write_30m": 0.125,
        "cache_write_12h": 0.25,
    },
    "gpt-6.1-terra": {
        "input": 1.00,
        "output": 5.00,
        "cached_input": 0.05,
        "cache_write_30m": 1.25,
        "cache_write_12h": 2.50,
    },
}


class UsageSummary(TypedDict):
    requests: int
    input_tokens: int
    output_tokens: int
    reasoning_tokens: int
    cached_input_tokens: int
    cache_write_tokens: int
    total_tokens: int
    mean_seconds: float
    total_seconds: float
    estimated_cost_usd: float | None
    missing_usage: int


def summarize_llm_usage(model: str, results: list[LLMResult]) -> UsageSummary:
    prices = TOKEN_PRICES[model]
    summary: UsageSummary = {
        "requests": len(results),
        "input_tokens": 0,
        "output_tokens": 0,
        "reasoning_tokens": 0,
        "cached_input_tokens": 0,
        "cache_write_tokens": 0,
        "total_tokens": 0,
        "mean_seconds": 0.0,
        "total_seconds": 0.0,
        "estimated_cost_usd": 0.0,
        "missing_usage": 0,
    }
    total_cost = 0.0
    for result in results:
        summary["total_seconds"] += result["seconds"]
        raw_usage = result["api_response"].get("usage")
        if raw_usage is None:
            summary["missing_usage"] += 1
            continue
        usage = ResponseUsage.model_validate(raw_usage)
        details = usage.input_tokens_details
        summary["input_tokens"] += usage.input_tokens
        summary["output_tokens"] += usage.output_tokens
        summary["reasoning_tokens"] += usage.output_tokens_details.reasoning_tokens
        summary["cached_input_tokens"] += details.cached_tokens
        summary["cache_write_tokens"] += details.cache_write_tokens
        summary["total_tokens"] += usage.total_tokens

        uncached = (
            usage.input_tokens - details.cached_tokens - details.cache_write_tokens
        )
        writes = details.cache_write_tokens_details
        writes_30m = writes.ttl_30m_tokens if writes else 0
        writes_12h = writes.ttl_12h_tokens if writes else 0
        if writes_30m + writes_12h != details.cache_write_tokens:
            summary["estimated_cost_usd"] = None
        total_cost += (
            uncached * prices["input"]
            + details.cached_tokens * prices["cached_input"]
            + writes_30m * prices["cache_write_30m"]
            + writes_12h * prices["cache_write_12h"]
            + usage.output_tokens * prices["output"]
        ) / 1_000_000

    if results:
        summary["mean_seconds"] = summary["total_seconds"] / len(results)
    if summary["missing_usage"] or summary["estimated_cost_usd"] is None:
        summary["estimated_cost_usd"] = None
    else:
        summary["estimated_cost_usd"] = total_cost

    return summary


def build_comparison_tables(
    paragraphs: list[Paragraph],
    runs: list[LLMRun],
    prompt_versions: dict[str, str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    bert = evaluate_bert_cv(paragraphs)
    score_rows: list[dict[str, str | int | float | None]] = [
        {
            "Modèle": "BERT (CV)",
            "Prompt": None,
            "Répétition": None,
            "Positions": "BIO/Python",
            "Raisonnement": None,
            "Plafond": None,
            "Précision (%)": round(100 * bert["strict"]["precision"], 2),
            "Rappel (%)": round(100 * bert["strict"]["recall"], 2),
            "F1 strict (%)": round(100 * bert["strict"]["f1"], 2),
            "F1 positions (%)": round(100 * bert["spans"]["f1"], 2),
            "Positions supplémentaires valides": (
                bert["spans"]["predicted"] - bert["spans"]["correct"]
            ),
            "Positions manquantes": (
                bert["spans"]["expected"] - bert["spans"]["correct"]
            ),
            "Sentiments incorrects (positions exactes)": (
                bert["spans"]["correct"] - bert["strict"]["correct"]
            ),
            "JSON invalides": None,
            "Entités invalides": None,
            "Texte/indices incohérents": None,
            "Réponses incomplètes": None,
            "Codes Reuters supplémentaires": None,
        }
    ]
    usage_rows: list[dict[str, str | int | float | None]] = []

    for run in runs:
        experiment = run["experiment"]
        results = run["results"]
        position_mode = experiment.get("position_mode", "direct")
        evaluation = evaluate_llm_results(paragraphs, results, position_mode)
        strict = evaluation["strict"]
        model = experiment["model"]
        prompt_version = prompt_versions[experiment["prompt"]]
        if "dynamic_prompts" in experiment:
            first_prompt = next(iter(experiment["dynamic_prompts"].values()))
            example_count = len(first_prompt["example_ids"])
            prompt_version = f"Dynamic few-shot ({example_count}) {prompt_version}"
        parameters = {
            "Modèle": model,
            "Prompt": prompt_version,
            "Répétition": experiment.get("repetition", 1),
            "Positions": "Python" if position_mode == "python" else "LLM",
            "Raisonnement": experiment["reasoning_effort"],
            "Plafond": experiment["max_output_tokens"],
        }
        score_rows.append(
            {
                **parameters,
                "Précision (%)": round(100 * strict["precision"], 2),
                "Rappel (%)": round(100 * strict["recall"], 2),
                "F1 strict (%)": round(100 * strict["f1"], 2),
                "F1 positions (%)": round(100 * evaluation["spans"]["f1"], 2),
                "Positions supplémentaires valides": (
                    evaluation["spans"]["predicted"]
                    - evaluation["invalid_entities"]
                    - evaluation["spans"]["correct"]
                ),
                "Positions manquantes": (
                    evaluation["spans"]["expected"] - evaluation["spans"]["correct"]
                ),
                "Sentiments incorrects (positions exactes)": (
                    evaluation["spans"]["correct"] - strict["correct"]
                ),
                "JSON invalides": evaluation["invalid_json"],
                "Entités invalides": evaluation["invalid_entities"],
                "Texte/indices incohérents": evaluation["text_mismatches"],
                "Réponses incomplètes": evaluation["incomplete_responses"],
                "Codes Reuters supplémentaires": evaluation["extra_reuters_codes"],
            }
        )
        usage = summarize_llm_usage(model, results)
        cost = usage["estimated_cost_usd"]
        usage_rows.append(
            {
                **parameters,
                "Requêtes": usage["requests"],
                "Tokens entrée": usage["input_tokens"],
                "Tokens sortie": usage["output_tokens"],
                "Dont raisonnement": usage["reasoning_tokens"],
                "Cache lu": usage["cached_input_tokens"],
                "Cache écrit": usage["cache_write_tokens"],
                "Tokens total": usage["total_tokens"],
                "Temps moyen (s)": round(usage["mean_seconds"], 2),
                "Temps total (s)": round(usage["total_seconds"], 2),
                "Coût estimé ($)": round(cost, 6) if cost is not None else None,
            }
        )

    return pd.DataFrame(score_rows), pd.DataFrame(usage_rows)
