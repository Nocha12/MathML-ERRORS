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
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": False,
    }
    if format_schema is not None:
        payload["format"] = {
            "type": "json",
            "schema": format_schema,
        }
    if temperature is not None:
        payload.setdefault("options", {})["temperature"] = temperature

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


def pronounce_mathml(
    model: str,
    mathml: str,
    *,
    temperature: float,
    request_timeout: Optional[float] = None,
) -> Dict[str, Any]:
    user_content = (
        "MathML:\n"
        f"{mathml}\n\n"
        "Respond strictly as JSON with the schema {\"kor_answer\": string}."
    )
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]
    response = call_ollama(
        model,
        messages,
        format_schema=JSON_SCHEMA_KOR,
        temperature=temperature,
        request_timeout=request_timeout,
    )
    content = response.get("message", {}).get("content", "")
    return json.loads(content)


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
) -> None:
    if os.path.exists(output_path) and not resume:
        with open(output_path, "w", encoding="utf-8"):
            pass
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    processed = 0
    if resume and os.path.exists(output_path):
        with open(output_path, "r", encoding="utf-8") as handle:
            processed = sum(1 for _ in handle)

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
    parser.add_argument("--limit", type=int, help="Upper bound on processed records")
    parser.add_argument("--delay", type=float, default=0.0, help="Delay between model calls (seconds)")
    parser.add_argument("--resume", action="store_true", help="Append to existing output file")
    parser.add_argument("--timeout", type=float, help="Per-request timeout in seconds")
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
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
