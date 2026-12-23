"""Последовательный запуск всех экспериментов Практики 2 с возможностью возобновления.

Каждый эксперимент запускается в отдельном процессе (train, затем eval), чтобы
между запусками освобождалась память GPU. Если файл результатов уже существует,
соответствующая стадия пропускается.

Вывод обучения пишется в logs/<эксперимент>/console_<стадия>.log, а в консоль
Colab выводятся только компактные строки прогресса (итерация и mean_reward),
чтобы не перегружать вывод ячейки тысячами строк.

Если среда вернула NaN в награде (ValueError: The rewards returned by the
environment contain NaN values), обучение автоматически возобновляется из
последнего сохранённого чекпоинта (см. авто-возобновление в
practice2_experiments.py).

Пример:
    python practice2_run_all.py --experiments baseline scale box_target_strong qpos_strong no_floor_strong
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import time

EXPERIMENT_NAMES = [
    "baseline",
    "scale",
    "box_target_strong",
    "qpos_strong",
    "no_floor_strong",
    "smoke",
]

LOGS_DIR = os.environ.get("P2_LOGS_DIR", "logs")
RESULTS_DIR = os.environ.get("P2_RESULTS_DIR", "results")

SLEEP_SEC = 5.0


def _read_new(log_path: str, pos: int) -> tuple[str, int]:
    try:
        with open(log_path, "r", encoding="utf-8", errors="replace") as f:
            f.seek(pos)
            chunk = f.read()
            return chunk, f.tell()
    except FileNotFoundError:
        return "", pos


def _tail(log_path: str, n_lines: int = 40) -> str:
    try:
        with open(log_path, "r", encoding="utf-8", errors="replace") as f:
            lines = f.readlines()
        return "".join(lines[-n_lines:])
    except FileNotFoundError:
        return ""


def _run_attempt(exp_name: str, stage: str, episodes: int) -> tuple[int, str, float]:
    cmd = [
        sys.executable,
        "-u",
        "practice2_experiments.py",
        "--experiment",
        exp_name,
        "--stage",
        stage,
        "--episodes",
        str(episodes),
    ]
    log_dir = os.path.join(LOGS_DIR, exp_name)
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, f"console_{stage}.log")

    print("\n" + "#" * 78, flush=True)
    print(f"# ЗАПУСК: {' '.join(cmd)}", flush=True)
    print(f"# Лог: {log_path}", flush=True)
    print("#" * 78, flush=True)

    started = time.time()
    start_pos = os.path.getsize(log_path) if os.path.exists(log_path) else 0
    with open(log_path, "a", encoding="utf-8", errors="replace") as lf:
        lf.write(
            f"\n\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} =====\nCMD: {' '.join(cmd)}\n\n"
        )
        lf.flush()
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)

        pos = start_pos
        last_summary = ""
        last_print = 0.0
        while proc.poll() is None:
            time.sleep(SLEEP_SEC)
            chunk, pos = _read_new(log_path, pos)
            if stage == "train" and chunk:
                its = re.findall(r"Learning iteration (\d+)/(\d+)", chunk)
                mrs = re.findall(r"Mean reward:\s+([-+]?\d*\.?\d+)", chunk)
                if its:
                    it_done, it_total = its[-1]
                    mr = mrs[-1] if mrs else "?"
                    summary = f"[{exp_name}/train] итерация {it_done}/{it_total}, mean_reward={mr}"
                    now = time.time()
                    if summary != last_summary and (now - last_print >= SLEEP_SEC):
                        print(summary, flush=True)
                        last_summary = summary
                        last_print = now

        rc = proc.wait()

    elapsed = time.time() - started
    print(
        f"\n[run_all] {exp_name} / {stage}: код возврата {rc}, "
        f"время {elapsed:.1f} с ({elapsed / 60:.1f} мин)",
        flush=True,
    )
    return rc, log_path, elapsed


def run_stage(exp_name: str, stage: str, episodes: int = 10, max_retries: int = 8) -> None:
    attempt = 0
    while True:
        attempt += 1
        rc, log_path, _ = _run_attempt(exp_name, stage, episodes)
        tail = _tail(log_path, 80)
        if rc == 0:
            break
        is_nan = "contain NaN values" in tail or "NaN values" in tail
        if stage == "train" and is_nan and attempt < max_retries:
            print(
                f"[run_all] {exp_name}/train: среда вернула NaN (попытка {attempt}/{max_retries}). "
                "Возобновляю обучение из последнего чекпоинта.",
                flush=True,
            )
            time.sleep(3)
            continue
        print(f"--- хвост лога {log_path} ---", flush=True)
        print(tail, flush=True)
        raise SystemExit(f"Стадия {stage} эксперимента {exp_name} завершилась с ошибкой {rc}")

    if stage == "eval":
        print(_tail(log_path, 25), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Запуск всех экспериментов Практики 2")
    parser.add_argument(
        "--experiments",
        nargs="+",
        default=["baseline", "scale", "box_target_strong", "qpos_strong", "no_floor_strong"],
        choices=sorted(EXPERIMENT_NAMES),
    )
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--force", action="store_true", help="Перезапускать даже при наличии результатов")
    parser.add_argument("--max_retries", type=int, default=8)
    args = parser.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)
    for exp_name in args.experiments:
        train_json = os.path.join(RESULTS_DIR, f"{exp_name}_train.json")
        eval_json = os.path.join(RESULTS_DIR, f"{exp_name}_eval.json")

        if args.force or not os.path.exists(train_json):
            run_stage(exp_name, "train", args.episodes, args.max_retries)
        else:
            print(f"[run_all] {exp_name}: train уже готов, пропускаем", flush=True)

        if args.force or not os.path.exists(eval_json):
            run_stage(exp_name, "eval", args.episodes, args.max_retries)
        else:
            print(f"[run_all] {exp_name}: eval уже готов, пропускаем", flush=True)

    print("\n[run_all] Все эксперименты завершены.", flush=True)


if __name__ == "__main__":
    main()
