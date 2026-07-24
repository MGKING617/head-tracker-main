#!/usr/bin/env python3
"""Safely switch the Head Mouse computer-agent backend."""

from __future__ import annotations

import argparse
import getpass
import os
from pathlib import Path
import re
import stat
import tempfile
from typing import Mapping, Optional


PROJECT_DIR = Path(__file__).resolve().parent.parent
ENV_PATH = PROJECT_DIR / ".env"
NAME_PATTERN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def _read_lines(path: Path) -> list[str]:
    if not path.exists():
        return []
    info = path.lstat()
    if stat.S_ISLNK(info.st_mode) or not stat.S_ISREG(info.st_mode):
        raise ValueError(".env가 일반 파일이 아님")
    return path.read_text(encoding="utf-8").splitlines()


def _values(lines: list[str]) -> dict[str, str]:
    values: dict[str, str] = {}
    for raw in lines:
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("export "):
            stripped = stripped[7:].lstrip()
        if "=" not in stripped:
            continue
        name, value = stripped.split("=", 1)
        name = name.strip()
        if NAME_PATTERN.fullmatch(name):
            value = value.strip()
            if (
                len(value) >= 2
                and value[0] == value[-1]
                and value[0] in {"'", '"'}
            ):
                value = value[1:-1]
            values[name] = value
    return values


def _safe_value(name: str, value: str) -> str:
    text = str(value)
    if (
        not NAME_PATTERN.fullmatch(name)
        or "\n" in text
        or "\r" in text
        or "\x00" in text
    ):
        raise ValueError(f"{name} 값 형식 오류")
    return text


def update_environment(path: Path, updates: Mapping[str, str]) -> None:
    normalized = {
        str(name): _safe_value(str(name), str(value))
        for name, value in updates.items()
    }
    lines = _read_lines(path)
    output: list[str] = []
    replaced: set[str] = set()
    for raw in lines:
        stripped = raw.strip()
        candidate = stripped[7:].lstrip() if stripped.startswith("export ") else stripped
        name = candidate.split("=", 1)[0].strip() if "=" in candidate else ""
        if name not in normalized:
            output.append(raw)
            continue
        if name not in replaced:
            output.append(f"{name}={normalized[name]}")
            replaced.add(name)
    missing = [name for name in normalized if name not in replaced]
    if missing:
        if output and output[-1].strip():
            output.append("")
        output.extend(f"{name}={normalized[name]}" for name in missing)
    data = ("\n".join(output).rstrip() + "\n").encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        dir=path.parent,
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.chmod(0o600)
        os.replace(temporary, path)
        path.chmod(0o600)
    finally:
        temporary.unlink(missing_ok=True)


def _validated_api_key(value: str) -> str:
    key = str(value or "").strip()
    if (
        not key
        or len(key) > 4096
        or any(character.isspace() for character in key)
        or any(ord(character) < 33 or ord(character) == 127 for character in key)
    ):
        raise ValueError("OpenAI API 키 형식 오류")
    return key


def _bounded_integer(label: str, minimum: int, maximum: int):
    def parse(value: str) -> int:
        try:
            number = int(value)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(f"{label}: 정수 필요") from exc
        if not minimum <= number <= maximum:
            raise argparse.ArgumentTypeError(
                f"{label}: {minimum}~{maximum}"
            )
        return number

    return parse


def configure_local(args: argparse.Namespace) -> None:
    update_environment(
        ENV_PATH,
        {
            "AGENT_BACKEND": "local",
            "LOCAL_AGENT_MODEL": args.model,
            "LOCAL_AGENT_NUM_CTX": str(args.num_ctx),
            "LOCAL_AGENT_NUM_PREDICT": str(args.num_predict),
            "AGENT_REQUEST_TIMEOUT": str(args.request_timeout),
            "MAX_AGENT_SECONDS": str(args.max_seconds),
            "MAX_AGENT_STEPS": str(args.max_steps),
        },
    )
    print(f"에이전트: local · {args.model}")


def configure_openai(args: argparse.Namespace) -> None:
    current = _values(_read_lines(ENV_PATH))
    key = current.get("OPENAI_API_KEY", "")
    if not key:
        if not os.isatty(0):
            raise ValueError(
                "대화형 터미널에서 실행하거나 .env에 OPENAI_API_KEY를 설정"
            )
        key = getpass.getpass("OpenAI API 키(화면에 표시되지 않음): ")
    key = _validated_api_key(key)
    update_environment(
        ENV_PATH,
        {
            "AGENT_BACKEND": "openai",
            "OPENAI_API_KEY": key,
            "OPENAI_MODEL": args.model,
            "OPENAI_REASONING_EFFORT": args.reasoning_effort,
            "AGENT_REQUEST_TIMEOUT": str(args.request_timeout),
            "MAX_AGENT_SECONDS": str(args.max_seconds),
            "MAX_AGENT_STEPS": str(args.max_steps),
        },
    )
    print(
        f"에이전트: openai · {args.model} · "
        f"reasoning {args.reasoning_effort}"
    )


def show_status() -> None:
    values = _values(_read_lines(ENV_PATH))
    backend = values.get("AGENT_BACKEND", "local")
    print(f"backend: {backend}")
    if backend == "openai":
        print(f"model: {values.get('OPENAI_MODEL', 'gpt-5.6')}")
        print(
            "reasoning: "
            + values.get("OPENAI_REASONING_EFFORT", "medium")
        )
        print(
            "OPENAI_API_KEY: "
            + ("설정됨" if values.get("OPENAI_API_KEY") else "없음")
        )
    elif backend == "local":
        print(
            "model: "
            + values.get("LOCAL_AGENT_MODEL", "qwen3-vl:4b")
        )
        print(
            "context: "
            + values.get("LOCAL_AGENT_NUM_CTX", "8192")
        )


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="컴퓨터 에이전트 backend 설정")
    subparsers = parser.add_subparsers(dest="command", required=True)

    local = subparsers.add_parser("local", help="로컬 Ollama 사용")
    local.add_argument("--model", default="qwen3.6:latest")
    local.add_argument(
        "--num-ctx",
        type=_bounded_integer("num-ctx", 4096, 32768),
        default=8192,
    )
    local.add_argument(
        "--num-predict",
        type=_bounded_integer("num-predict", 128, 4096),
        default=640,
    )
    local.add_argument(
        "--request-timeout",
        type=_bounded_integer("request-timeout", 5, 180),
        default=90,
    )
    local.add_argument(
        "--max-seconds",
        type=_bounded_integer("max-seconds", 10, 1800),
        default=240,
    )
    local.add_argument(
        "--max-steps",
        type=_bounded_integer("max-steps", 1, 100),
        default=16,
    )

    openai = subparsers.add_parser("openai", help="OpenAI Responses API 사용")
    openai.add_argument("--model", default="gpt-5.6")
    openai.add_argument(
        "--reasoning-effort",
        choices=("none", "low", "medium", "high", "xhigh"),
        default="high",
    )
    openai.add_argument(
        "--request-timeout",
        type=_bounded_integer("request-timeout", 5, 180),
        default=90,
    )
    openai.add_argument(
        "--max-seconds",
        type=_bounded_integer("max-seconds", 10, 1800),
        default=240,
    )
    openai.add_argument(
        "--max-steps",
        type=_bounded_integer("max-steps", 1, 100),
        default=25,
    )

    subparsers.add_parser("status", help="키를 숨기고 현재 설정 표시")
    subparsers.add_parser("disabled", help="일반 컴퓨터 에이전트 끄기")
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    try:
        if args.command == "local":
            configure_local(args)
        elif args.command == "openai":
            configure_openai(args)
        elif args.command == "disabled":
            update_environment(ENV_PATH, {"AGENT_BACKEND": "disabled"})
            print("에이전트: disabled")
        else:
            show_status()
            return 0
    except (OSError, ValueError) as exc:
        print(f"설정 실패: {exc}")
        return 2
    print(f"설정 파일: {ENV_PATH}")
    print("적용: 실행 중인 Head Mouse 재시작")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
