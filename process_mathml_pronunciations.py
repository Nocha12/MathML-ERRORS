#!/usr/bin/env python3
"""Generate Korean MathML read-outs from multiple Ollama models."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from typing import Any, Dict, Iterable, List, Optional


SYSTEM_PROMPT = (
    "You convert MathML expressions into the spoken-form Korean strings used in our "
    "training data. Preserve the exact wording style: announce brackets with '괄호 열고/닫고', "
    "wrap fractions with '분수 시작/분수 끝', square roots with '루트 시작/루트 끝', absolute values with "
    "'절대값 시작/절대값 끝', permutations with '순열의 수 시작/끝', combinations with '조합의 수 시작/끝', "
    "and factorials with '팩토리얼'. Read operators as '플러스', '마이너스', '곱하기', '나누기', equality as '은' or "
    "'는' depending on flow, and composition '∘' as '합성함수 도트'. Voice '→' as '에서 … 로', treat ':' in function "
    "headers as '… 로의 함수', and read superscripts like '-1' as '위 첨자 마이너스 일'. State integers in "
    "Sino-Korean (예: 31 → '삼십일') and read each decimal digit separately (예: 0.016 → '영 점 영일육'). "
)

JSON_SCHEMA_KOR = {
    "type": "object",
    "properties": {
        "kor_answer": {"type": "string"}
    },
    "required": ["kor_answer"],
    "additionalProperties": False,
}


FEW_SHOT_EXAMPLES = [
    {
        "mathml": "<math xmlns=\"http://www.w3.org/1998/Math/MathML\"><mo>(</mo><mn>4</mn><mo>.</mo><mn>36</mn><mo>&#xD7;</mo><mn>2</mn><mo>.</mo><mn>27</mn><mo>)</mo><mo>+</mo><mn>3</mn><mo>.</mo><mn>33</mn><mo>=</mo><mn>13</mn><mo>.</mo><mn>2272</mn></math>",
        "kor_answer": "괄호 열고 사 점 삼육 곱하기 이 점 이칠 괄호 닫고 플러스 삼 점 삼삼 은 십삼 점 이이칠이",
    },
    {
        "mathml": "<math xmlns=\"http://www.w3.org/1998/Math/MathML\"><mfenced><mrow><mn>2</mn><mfrac><mn>2</mn><mn>5</mn></mfrac><mo>&#xF7;</mo><mn>2</mn></mrow></mfenced><mo>+</mo><mfrac><mn>4</mn><mrow><mn>7</mn><mi>a</mi></mrow></mfrac></math>",
        "kor_answer": "괄호 열고 이 와 오 분의 이 나누기 이 괄호 닫고 플러스 분수 시작 칠 에이 분의 사 분수 끝",
    },
    {
        "mathml": "<math xmlns=\"http://www.w3.org/1998/Math/MathML\"><mfenced open=\"|\" close=\"|\"><mfrac><mn>1</mn><mn>2</mn></mfrac></mfenced><mo>=</mo><mfenced open=\"|\" close=\"|\"><mrow><mo>-</mo><mfrac><mn>1</mn><mn>2</mn></mfrac></mrow></mfenced></math>",
        "kor_answer": "절대값 시작 이 분의 일 절대값 끝은 절대값 시작 마이너스 이 분의 일 절대값 끝",
    },
    {
        "mathml": "<math xmlns=\"http://www.w3.org/1998/Math/MathML\"><msup><mi>g</mi><mrow><mo>-</mo><mn>1</mn></mrow></msup><mo>:</mo><mi>X</mi><mo>&#x2192;</mo><mi>Y</mi></math>",
        "kor_answer": "대문자 엑스 에서 대문자 와이 로의 함수 쥐 위 첨자 마이너스 일",
    },
    {
        "mathml": "<math xmlns=\"http://www.w3.org/1998/Math/MathML\"><mmultiscripts><mi>P</mi><mrow><mi>r</mi><mo>-</mo><mn>1</mn></mrow><none></none><mprescripts/><mrow><mi>n</mi><mo>-</mo><mn>1</mn></mrow><none></none></mmultiscripts><mo>+</mo><mi>r</mi><mo>&#xD7;</mo><mmultiscripts><mi>C</mi><mrow><mi>r</mi><mo>-</mo><mn>2</mn></mrow><none></none><mprescripts/><mi>n</mi><none></none></mmultiscripts><mo>+</mo><mi>n</mi></math>",
        "kor_answer": "순열의 수 시작 엔 마이너스 일 퍼뮤테이션 아르 마이너스 일 순열의 수 끝 플러스 아르 곱하기 조합의 수 시작 엔 콤비네이션 아르 마이너스 이 조합의 수 끝 플러스 엔",
    },
]


class OllamaError(RuntimeError):
    """Raised when Ollama returns an error payload."""


def ollama_host() -> str:
    base = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
    return base.rstrip("/")


def call_ollama(
    model: str,
    messages: List[Dict[str, str]],
    *,
    format_schema: Optional[Dict[str, Any]] = None,
    temperature: Optional[float] = None,
    request_timeout: Optional[float] = None,
    max_output_tokens: Optional[int] = None,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": False,
    }
    if format_schema is not None:
        payload["format"] = format_schema
    options = payload.setdefault("options", {})
    if temperature is not None:
        options["temperature"] = temperature
    if max_output_tokens is not None:
        options["num_predict"] = max_output_tokens

    data = json.dumps(payload).encode("utf-8")
    url = f"{ollama_host()}/api/chat"
    request = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})

    try:
        with urllib.request.urlopen(request, timeout=request_timeout) as response:
            body = response.read()
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise OllamaError(f"Ollama HTTP error {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:  # pragma: no cover - network edge case
        raise OllamaError(f"Failed to reach Ollama at {url}: {exc.reason}") from exc

    parsed = json.loads(body.decode("utf-8"))
    if "error" in parsed:
        raise OllamaError(parsed["error"])
    return parsed


def build_user_content(mathml: str) -> str:
    return (
        "MathML:\n"
        f"{mathml}\n\n"
        "Respond strictly as JSON with the schema {\"kor_answer\": string}."
    )


def strip_think_block(content: str) -> str:
    if not content.lstrip().startswith("<think>"):
        return content
    start = content.find("<think>")
    end = content.find("</think>")
    if start == -1 or end == -1:
        return content
    return content[end + len("</think>"):].lstrip()


def pronounce_mathml(
    model: str,
    mathml: str,
    *,
    temperature: float,
    request_timeout: Optional[float] = None,
    few_shot_examples: Optional[List[Dict[str, str]]] = None,
    max_output_tokens: Optional[int] = None,
) -> Dict[str, Any]:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
    ]
    if few_shot_examples:
        for example in few_shot_examples:
            example_content = build_user_content(example["mathml"])
            messages.append({"role": "user", "content": example_content})
            messages.append({
                "role": "assistant",
                "content": json.dumps({"kor_answer": example["kor_answer"]}, ensure_ascii=False),
            })
    messages.append({"role": "user", "content": build_user_content(mathml)})
    try:
        response = call_ollama(
            model,
            messages,
            format_schema=JSON_SCHEMA_KOR,
            temperature=temperature,
            request_timeout=request_timeout,
            max_output_tokens=max_output_tokens,
        )
    except OllamaError as exc:
        # Handle older Ollama builds that need legacy format value.
        if "invalid JSON schema in format" in str(exc):
            legacy_format = {"type": "json", "schema": JSON_SCHEMA_KOR}
            response = call_ollama(
                model,
                messages,
                format_schema=legacy_format,
                temperature=temperature,
                request_timeout=request_timeout,
                max_output_tokens=max_output_tokens,
            )
        else:
            raise
    content = response.get("message", {}).get("content", "")
    content = strip_think_block(content)
    try:
        return json.loads(content)
    except json.JSONDecodeError as exc:
        raise OllamaError(
            f"Model {model} did not return valid JSON: {content!r}"
        ) from exc


def iter_jsonl(path: str) -> Iterable[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_no} of {path}: {exc}") from exc


def pronounce_file(
    input_path: str,
    output_path: str,
    models: List[str],
    temperatures: List[float],
    *,
    limit: Optional[int] = None,
    delay: float = 0.0,
    resume: bool = False,
    request_timeout: Optional[float] = None,
    few_shot_models: Optional[List[str]] = None,
    max_output_tokens: Optional[int] = None,
) -> None:
    if os.path.exists(output_path) and not resume:
        with open(output_path, "w", encoding="utf-8"):
            pass
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    processed = 0
    if resume and os.path.exists(output_path):
        with open(output_path, "r", encoding="utf-8") as handle:
            processed = sum(1 for _ in handle)

    few_shot_set = set(few_shot_models or [])

    with open(output_path, "a", encoding="utf-8") as sink:
        for index, record in enumerate(iter_jsonl(input_path)):
            if limit is not None and index >= limit:
                break
            if index < processed:
                continue

            mathml = record.get("mathml")
            if not mathml:
                raise ValueError(f"Record {index} missing 'mathml'")

            entry: Dict[str, Any] = {
                "index": index,
                "mathml": mathml,
                "model_outputs": {},
            }

            for model in models:
                runs: List[Dict[str, Any]] = []
                for temp in temperatures:
                    try:
                        result = pronounce_mathml(
                            model,
                            mathml,
                            temperature=temp,
                            request_timeout=request_timeout,
                            few_shot_examples=FEW_SHOT_EXAMPLES if model in few_shot_set else None,
                            max_output_tokens=max_output_tokens,
                        )
                        runs.append({
                            "temperature": temp,
                            "result": result,
                        })
                    except Exception as exc:  # noqa: BLE001 - capture inference failures
                        runs.append({
                            "temperature": temp,
                            "error": str(exc),
                        })

                    if delay:
                        time.sleep(delay)

                entry["model_outputs"][model] = runs

            sink.write(json.dumps(entry, ensure_ascii=False) + "\n")
            sink.flush()


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="xmls.jsonl", help="Path to MathML JSONL input")
    parser.add_argument(
        "--output",
        default="outputs/pronunciations.jsonl",
        help="Destination for combined model outputs",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=[
            "deepseek-r1:1.5b",
            "deepseek-r1:8b",
            "qwen3:0.6b",
            "qwen3:1.7b",
            "qwen3:4b",
            "qwen3:8b",
        ],
        help="List of Ollama models to query",
    )
    parser.add_argument(
        "--temperatures",
        nargs="+",
        type=float,
        default=[0.0, 0.5, 1.0],
        help="Temperatures to sample for each model",
    )
    parser.add_argument(
        "--few-shot-models",
        nargs="+",
        help="Subset of models that should receive built-in few-shot examples",
    )
    parser.add_argument("--limit", type=int, help="Upper bound on processed records")
    parser.add_argument("--delay", type=float, default=0.0, help="Delay between model calls (seconds)")
    parser.add_argument("--resume", action="store_true", help="Append to existing output file")
    parser.add_argument("--timeout", type=float, help="Per-request timeout in seconds")
    parser.add_argument(
        "--max-output-tokens",
        type=int,
        default=500,
        help="Maximum tokens to generate per response",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    pronounce_file(
        args.input,
        args.output,
        args.models,
        args.temperatures,
        limit=args.limit,
        delay=args.delay,
        resume=args.resume,
        request_timeout=args.timeout,
        few_shot_models=args.few_shot_models,
        max_output_tokens=args.max_output_tokens,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
