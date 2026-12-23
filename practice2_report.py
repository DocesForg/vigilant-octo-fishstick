"""Формирование сводного отчёта по экспериментам PandaPickCube.

Модуль читает JSON-результаты обучения и оценки, рассчитывает отклонения
от baseline и сохраняет сводку в Markdown и JSON.

Автор: Виталий Мальцев.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

AUTHOR = "Виталий Мальцев"
RESULTS_DIR = Path(os.environ.get("P2_RESULTS_DIR", "results"))

EXPERIMENTS: dict[str, dict[str, Any]] = {
    "baseline": {"code_change": "—", "num_envs": 4096, "max_iters": 1001},
    "scale": {
        "code_change": "MAX_ITERS = 500 (вместо 1001)",
        "num_envs": 4096,
        "max_iters": 500,
    },
    "box_target_strong": {
        "code_change": "env_cfg.reward_config.scales.box_target = 40.0",
        "num_envs": 4096,
        "max_iters": 1001,
    },
    "qpos_strong": {
        "code_change": "env_cfg.reward_config.scales.robot_target_qpos = 30.0",
        "num_envs": 4096,
        "max_iters": 1001,
    },
    "no_floor_strong": {
        "code_change": "env_cfg.reward_config.scales.no_floor_collision = 2.5",
        "num_envs": 4096,
        "max_iters": 1001,
    },
    "smoke": {
        "code_change": "smoke test: NUM_ENVS=4096, MAX_ITERS=3",
        "num_envs": 4096,
        "max_iters": 3,
    },
}
EXPERIMENT_ORDER = tuple(EXPERIMENTS)


def read_json(path: Path) -> dict[str, Any] | None:
    """Возвращает JSON-объект или None, если файл отсутствует."""
    if not path.is_file():
        return None
    with path.open("r", encoding="utf-8") as source:
        payload = json.load(source)
    if not isinstance(payload, dict):
        raise ValueError(f"Ожидался JSON-объект в файле: {path}")
    return payload


def load_experiment_row(name: str) -> dict[str, Any] | None:
    """Объединяет данные train/eval для одного эксперимента."""
    train = read_json(RESULTS_DIR / f"{name}_train.json")
    evaluation = read_json(RESULTS_DIR / f"{name}_eval.json")
    if train is None and evaluation is None:
        return None

    defaults = EXPERIMENTS[name]
    training = train or {}
    evaluated = evaluation or {}
    return {
        "experiment": name,
        "code_change": training.get("code_change", defaults["code_change"]),
        "num_envs": training.get("num_envs", defaults["num_envs"]),
        "max_iters": training.get("max_iters", defaults["max_iters"]),
        "learning_rate": training.get("learning_rate"),
        "mean_reward": training.get("final_mean_reward"),
        "train_time_min": training.get("train_time_min"),
        "sr": evaluated.get("sr"),
        "sr_str": evaluated.get("sr_str"),
        "grasp_count": evaluated.get("grasp_count"),
        "mean_final_pos_err": evaluated.get("mean_final_pos_err"),
        "checkpoint": training.get("final_checkpoint"),
    }


def add_baseline_deltas(rows: list[dict[str, Any]]) -> None:
    """Добавляет разницы метрик относительно baseline прямо в строки."""
    baseline = next(
        (row for row in rows if row["experiment"] == "baseline"),
        None,
    )
    for row in rows:
        base_reward = baseline.get("mean_reward") if baseline else None
        reward = row["mean_reward"]
        row["delta_mean_reward"] = (
            reward - base_reward
            if reward is not None and base_reward is not None
            else None
        )

        base_sr = baseline.get("sr") if baseline else None
        sr = row["sr"]
        row["delta_sr"] = (
            sr - base_sr if sr is not None and base_sr is not None else None
        )


def _number(value: Any, digits: int = 2, signed: bool = False) -> str:
    if value is None:
        return "—"
    return f"{value:+.{digits}f}" if signed else f"{value:.{digits}f}"


def render_markdown(rows: list[dict[str, Any]]) -> str:
    """Преобразует строки отчёта в Markdown-таблицу."""
    lines = [
        "| Эксперимент | Изменения в коде | mean_reward | Δ mean_reward | SR | Δ SR | Время, мин |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        delta_sr = row["delta_sr"]
        sr_delta_text = "—" if delta_sr is None else f"{delta_sr:+.2f}"
        lines.append(
            "| {name} | {change} | {reward} | {delta_reward} | {sr} | {delta_sr} | {minutes} |".format(
                name=row["experiment"],
                change=row["code_change"] or "—",
                reward=_number(row["mean_reward"]),
                delta_reward=_number(row["delta_mean_reward"], signed=True),
                sr=row["sr_str"] or "—",
                delta_sr=sr_delta_text,
                minutes=_number(row["train_time_min"], digits=1),
            )
        )
    return "\n".join(lines)


def build_report() -> list[dict[str, Any]]:
    """Собирает доступные результаты и рассчитывает baseline-дельты."""
    rows = [
        row
        for name in EXPERIMENT_ORDER
        if (row := load_experiment_row(name)) is not None
    ]
    add_baseline_deltas(rows)
    return rows


def save_report(rows: list[dict[str, Any]]) -> tuple[Path, Path]:
    """Сохраняет Markdown- и JSON-представления сводки."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    markdown_path = RESULTS_DIR / "summary.md"
    json_path = RESULTS_DIR / "summary.json"

    markdown_path.write_text(render_markdown(rows) + "\n", encoding="utf-8")
    json_path.write_text(
        json.dumps(rows, indent=2, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8",
    )
    return markdown_path, json_path


def main() -> None:
    rows = build_report()
    markdown_path, json_path = save_report(rows)
    print(render_markdown(rows), flush=True)
    print(f"\nСохранено: {markdown_path}", flush=True)
    print(f"Сохранено: {json_path}", flush=True)


if __name__ == "__main__":
    main()
