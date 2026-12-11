
import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Iterable

import requests

from chat_utils import parse_response, SYSTEM_PROMPT


CASES = [
    {
        "message": "I've been feeling overwhelmed lately, and I don't know what to do.",
        "emotion": "overwhelmed",
        "intent": "seeking_support",
        "sentiment": "negative",
        "tone": "empathetic",
    },
    {
        "message": "I finally got the promotion I've been working towards!",
        "emotion": "joy",
        "intent": "sharing_good_news",
        "sentiment": "positive",
        "tone": "warm",
    },
    {
        "message": "I'm worried about my presentation tomorrow.",
        "emotion": "anxiety",
        "intent": "expressing_concern",
        "sentiment": "negative",
        "tone": "reassuring",
    },
    {
        "message": "My friend completely forgot my birthday. I feel hurt.",
        "emotion": "sadness",
        "intent": "expressing_disappointment",
        "sentiment": "negative",
        "tone": "empathetic",
    },
    {
        "message": "How do I reset my password?",
        "emotion": "neutral",
        "intent": "asking_for_help",
        "sentiment": "neutral",
        "tone": "helpful",
    },
    {
        "message": "I'm furious. I've contacted support three times and nobody has fixed my refund.",
        "emotion": "anger",
        "intent": "seeking_resolution",
        "sentiment": "negative",
        "tone": "calm",
    },
    {
        "message": "The sunset this evening was absolutely beautiful.",
        "emotion": "admiration",
        "intent": "sharing_experience",
        "sentiment": "positive",
        "tone": "warm",
    },
    {
        "message": "I don't really want to talk about it right now.",
        "emotion": "withdrawn",
        "intent": "setting_boundary",
        "sentiment": "neutral",
        "tone": "respectful",
    },
]


def normalize(value) -> str:
    """Normalize labels for exact comparison."""

    if not isinstance(value, str):
        return ""

    return (
        value.strip()
        .lower()
        .replace("-", "_")
        .replace(" ", "_")
    )


def evaluate_case(
    case: dict,
    url: str,
    model: str,
    timeout: float
) -> dict:

    payload = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": case["message"],
            },
        ],
        "format": "json",
        "stream": False,
        "options": {
            "temperature": 0.4,
            "top_p": 0.8,
            "num_predict": 180,
            "repeat_penalty": 1.2,
            "repeat_last_n": 128,
        },
    }

    started = time.perf_counter()

    try:
        response = requests.post(
            url,
            json=payload,
            timeout=timeout,
        )

        response.raise_for_status()

        data = response.json()
        content = data.get("message", {}).get("content", "")

        error = None

    except (
        requests.exceptions.RequestException,
        json.JSONDecodeError,
    ) as exc:

        content = ""
        error = str(exc)

    latency_ms = (time.perf_counter() - started) * 1000

    # Check whether the raw model output is valid JSON.
    try:
        raw_parsed = json.loads(content)
        valid_json = isinstance(raw_parsed, dict)

    except (json.JSONDecodeError, TypeError):
        raw_parsed = None
        valid_json = False

    # Parse and normalize the model output.
    parsed = parse_response(content)

    required_fields = (
        "emotion",
        "intent",
        "sentiment",
        "tone",
        "response",
    )

    # Check whether all required fields exist.
    schema_valid = (
        valid_json
        and isinstance(parsed, dict)
        and all(field in parsed for field in required_fields)
    )

    field_scores = {}

    if schema_valid:

        for field in ("emotion", "intent", "sentiment", "tone"):

            predicted = parsed.get(field)

            field_scores[field] = (
                isinstance(predicted, str)
                and bool(predicted.strip())
                and normalize(predicted) == normalize(case[field])
            )

    # Check that all required fields contain non-empty strings.
    fields_complete = (
        schema_valid
        and all(
            isinstance(parsed.get(field), str)
            and bool(parsed[field].strip())
            for field in required_fields
        )
    )

    response_present = (
        schema_valid
        and isinstance(parsed.get("response"), str)
        and bool(parsed["response"].strip())
    )

    return {
        "message": case["message"],
        "valid_json": valid_json,
        "schema_valid": schema_valid,
        "fields_complete": fields_complete,
        "response_present": response_present,
        "field_scores": field_scores,
        "latency_ms": round(latency_ms, 1),
        "raw": content,
        "error": error,
    }


def summarize(results: Iterable[dict]) -> dict:

    results = list(results)
    count = len(results)

    fields = (
        "emotion",
        "intent",
        "sentiment",
        "tone",
    )

    field_accuracy = {
        field: (
            sum(
                bool(result["field_scores"].get(field))
                for result in results
            ) / count
            if count else 0.0
        )
        for field in fields
    }

    return {
        "cases": count,

        "json_validity": (
            sum(result["valid_json"] for result in results) / count
            if count else 0.0
        ),

        "schema_validity": (
            sum(result["schema_valid"] for result in results) / count
            if count else 0.0
        ),

        "field_completeness": (
            sum(result["fields_complete"] for result in results) / count
            if count else 0.0
        ),

        "response_presence": (
            sum(result["response_present"] for result in results) / count
            if count else 0.0
        ),

        "field_accuracy": field_accuracy,

        "mean_field_accuracy": (
            statistics.mean(field_accuracy.values())
            if field_accuracy else 0.0
        ),

        "mean_latency_ms": (
            statistics.mean(
                result["latency_ms"] for result in results
            )
            if results else 0.0
        ),
    }


def main() -> int:

    parser = argparse.ArgumentParser(
        description="Evaluate the emotion-aware Ollama model."
    )

    parser.add_argument(
        "--url",
        default="http://localhost:11434/api/chat",
    )

    parser.add_argument(
        "--model",
        default="emotion-aware-chatbot",
    )

    parser.add_argument(
        "--timeout",
        type=float,
        default=180.0,
    )

    parser.add_argument(
        "--cases",
        type=Path,
        help="Optional JSON file containing evaluation cases.",
    )

    parser.add_argument(
        "--min-json-validity",
        type=float,
        default=1.0,
    )

    parser.add_argument(
        "--min-field-accuracy",
        type=float,
        default=0.0,
    )

    args = parser.parse_args()

    cases = CASES

    if args.cases:

        with args.cases.open("r", encoding="utf-8") as handle:
            cases = json.load(handle)

    results = [
        evaluate_case(
            case,
            args.url,
            args.model,
            args.timeout,
        )
        for case in cases
    ]

    summary = summarize(results)

    report = {
        "summary": summary,
        "results": results,
    }

    print(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False,
        )
    )

    if summary["json_validity"] < args.min_json_validity:
        return 1

    if summary["mean_field_accuracy"] < args.min_field_accuracy:
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
