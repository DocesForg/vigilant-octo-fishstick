"""Последовательный запуск экспериментов PandaPickCube.

Каждая стадия выполняется в отдельном Python-процессе, чтобы освобождать
ресурсы ускорителя между обучением и оценкой. Логи сохраняются по каждому
эксперименту; при NaN во время обучения сценарий повторяет запуск, используя
механизм восстановления из чекпоинта в practice2_experiments.py.

Автор: Виталий Мальцев.
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import time
from pathlib import Path

AUTHOR = "Виталий Мальцев"
EXPERIMENT_NAMES = (
    "baseline",
    "scale",
    "box_target_strong",
    "qpos_strong",
    "no_floor_strong",
    "smoke",
)
DEFAULT_EXPERIMENTS = EXPERIMENT_NAMES[:-1]
LOGS_DIR = Path(os.environ.get("P2_LOGS_DIR", "logs"))
RESULTS_DIR = Path(os.environ.get("P2_RESULTS_DIR", "results"))
POLL_INTERVAL = 5.0
NAN_RETRY_DELAY = 3.0
ITERATION_PATTERN = re.compile(r"Learning iteration (\d+)/(\d+)")
REWARD_PATTERN = re.compile(r"Mean reward:\\s+([-+]?\d*\.?\d+)")


def read_new_text(path: Path, offset: int) -> tuple[str, int]:
    """Читает только добавленную часть файла журнала."""
    try:
        with path.open("r", encoding="utf-8", errors="replace") as stream:
            stream.seek(offset)
            chunk = stream.read()
            return chunk, stream.tell()
    except FileNotFoundError:
        return "", offset


def read_log_tail(path: Path, line_count: int = 40) -> str:
    """Возвращает последние строки журнала для диагностики."""
    try:
        with path.open("r", encoding="utf-8", errors="replace") as stream:
            return "".join(stream.readlines()[-line_count:])
    except FileNotFoundError:
        return ""


def build_command(experiment: str, stage: str, episodes: int) -> list[str]:
    return [
        sys.executable,
        "-u",
        "practice2_experiments.py",
        "--experiment",
        experiment,
        "--stage",
        stage,
        "--episodes",
        str(episodes),
    ]


def print_training_progress(experiment: str, chunk: str) -> str | None:
    """Извлекает последнее состояние обучения из очередного фрагмента лога."""
    iterations = ITERATION_PATTERN.findall(chunk)
    if not iterations:
        return None
    rewards = REWARD_PATTERN.findall(chunk)
    current, total = iterations[-1]
    reward = rewards[-1] if rewards else "?"
    return f"[{experiment}/train] итерация {current}/{total}, mean_reward={reward}"


def run_attempt(
    experiment: str,
    stage: str,
    episodes: int,
) -> tuple[int, Path, float]:
    """Запускает одну попытку стадии и возвращает код, лог и длительность."""
    command = build_command(experiment, stage, episodes)
    log_dir = LOGS_DIR / experiment
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"console_{stage}.log"

    print("\n" + "#" * 78, flush=True)
    print(f"# ЗАПУСК: {' '.join(command)}", flush=True)
    print(f"# Лог: {log_path}", flush=True)
    print("#" * 78, flush=True)

    started_at = time.monotonic()
    offset = log_path.stat().st_size if log_path.exists() else 0
    with log_path.open("a", encoding="utf-8", errors="replace") as log:
        log.write(
            f"\n\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} =====\n"
            f"CMD: {' '.join(command)}\n\n"
        )
        log.flush()
        process = subprocess.Popen(
            command,
            stdout=log,
            stderr=subprocess.STDOUT,
        )

        last_status = ""
        last_status_at = 0.0
        while process.poll() is None:
            time.sleep(POLL_INTERVAL)
            chunk, offset = read_new_text(log_path, offset)
            if stage != "train" or not chunk:
                continue

            status = print_training_progress(experiment, chunk)
            now = time.monotonic()
            if status and status != last_status and now - last_status_at >= POLL_INTERVAL:
                print(status, flush=True)
                last_status = status
                last_status_at = now

        return_code = process.wait()

    elapsed = time.monotonic() - started_at
    print(
        f"\n[run_all] {experiment} / {stage}: код возврата {return_code}, "
        f"время {elapsed:.1f} с ({elapsed / 60:.1f} мин)",
        flush=True,
    )
    return return_code, log_path, elapsed


def run_stage(
    experiment: str,
    stage: str,
    episodes: int = 10,
    max_retries: int = 8,
) -> None:
    """Выполняет стадию с повторными попытками при NaN в обучении."""
    for attempt in range(1, max_retries + 1):
        return_code, log_path, _ = run_attempt(experiment, stage, episodes)
        tail = read_log_tail(log_path, 80)

        if return_code == 0:
            if stage == "eval":
                print(read_log_tail(log_path, 25), flush=True)
            return

        contains_nan = "contain NaN values" in tail or "NaN values" in tail
        if stage == "train" and contains_nan and attempt < max_retries:
            print(
                f"[run_all] {experiment}/train: среда вернула NaN "
                f"(попытка {attempt}/{max_retries}). "
                "Возобновляю обучение из последнего чекпоинта.",
                flush=True,
            )
            time.sleep(NAN_RETRY_DELAY)
            continue

        print(f"--- хвост лога {log_path} ---", flush=True)
        print(tail, flush=True)
        raise SystemExit(
            f"Стадия {stage} эксперимента {experiment} завершилась "
            f"с ошибкой {return_code}"
        )

    raise SystemExit(
        f"Стадия {stage} эксперимента {experiment}: "
        f"исчерпано число попыток ({max_retries})"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Последовательный запуск экспериментов Практики 2"
    )
    parser.add_argument(
        "--experiments",
        nargs="+",
        default=list(DEFAULT_EXPERIMENTS),
        choices=sorted(EXPERIMENT_NAMES),
    )
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument(
        "--force",
        action="store_true",
        help="Перезапускать стадии, даже если JSON-результаты уже существуют",
    )
    parser.add_argument("--max_retries", type=int, default=8)
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes должен быть положительным числом")
    if args.max_retries < 1:
        parser.error("--max_retries должен быть не меньше 1")
    return args


def main() -> None:
    args = parse_args()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    for experiment in args.experiments:
        train_result = RESULTS_DIR / f"{experiment}_train.json"
        eval_result = RESULTS_DIR / f"{experiment}_eval.json"

        for stage, result_path in (
            ("train", train_result),
            ("eval", eval_result),
        ):
            if args.force or not result_path.exists():
                run_stage(
                    experiment,
                    stage,
                    episodes=args.episodes,
                    max_retries=args.max_retries,
                )
            else:
                print(
                    f"[run_all] {experiment}: {stage} уже готов, пропускаем",
                    flush=True,
                )

    print("\n[run_all] Все эксперименты завершены.", flush=True)


if __name__ == "__main__":
    main()
