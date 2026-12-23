"""Сводка результатов Практики 2: таблица наблюдений и дельты относительно baseline."""

from __future__ import annotations

import json
import os

RESULTS_DIR = os.environ.get("P2_RESULTS_DIR", "results")

ORDER = ["baseline", "scale", "box_target_strong", "qpos_strong", "no_floor_strong", "smoke"]

EXPERIMENTS = {
    "baseline": {"code_change": "—", "num_envs": 4096, "max_iters": 1001},
    "scale": {"code_change": "MAX_ITERS = 500 (вместо 1001)", "num_envs": 4096, "max_iters": 500},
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
    "smoke": {"code_change": "smoke test: NUM_ENVS=4096, MAX_ITERS=3", "num_envs": 4096, "max_iters": 3},
}


def load_json(path: str):
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main() -> None:
    rows = []
    baseline = None
    for exp in ORDER:
        if exp not in EXPERIMENTS:
            continue
        train = load_json(os.path.join(RESULTS_DIR, f"{exp}_train.json"))
        ev = load_json(os.path.join(RESULTS_DIR, f"{exp}_eval.json"))
        if not train and not ev:
            continue
        row = {
            "experiment": exp,
            "code_change": (train or {}).get("code_change", EXPERIMENTS[exp].get("code_change")),
            "num_envs": (train or {}).get("num_envs", EXPERIMENTS[exp]["num_envs"]),
            "max_iters": (train or {}).get("max_iters", EXPERIMENTS[exp]["max_iters"]),
            "learning_rate": (train or {}).get("learning_rate"),
            "mean_reward": (train or {}).get("final_mean_reward"),
            "train_time_min": (train or {}).get("train_time_min"),
            "sr": (ev or {}).get("sr"),
            "sr_str": (ev or {}).get("sr_str"),
            "grasp_count": (ev or {}).get("grasp_count"),
            "mean_final_pos_err": (ev or {}).get("mean_final_pos_err"),
            "checkpoint": (train or {}).get("final_checkpoint"),
        }
        if exp == "baseline":
            baseline = row
        rows.append(row)

    for row in rows:
        if baseline and baseline["mean_reward"] is not None and row["mean_reward"] is not None:
            row["delta_mean_reward"] = row["mean_reward"] - baseline["mean_reward"]
        else:
            row["delta_mean_reward"] = None
        if baseline and baseline["sr"] is not None and row["sr"] is not None:
            row["delta_sr"] = row["sr"] - baseline["sr"]
        else:
            row["delta_sr"] = None

    header = (
        "| Эксперимент | Изменения в коде | mean_reward | Δ mean_reward | SR | Δ SR | Время, мин |"
    )
    sep = "|---|---|---:|---:|---:|---:|---:|"
    lines = [header, sep]
    for row in rows:
        mr = row["mean_reward"]
        d_mr = row["delta_mean_reward"]
        sr = row["sr_str"] if row["sr_str"] else "—"
        d_sr = row["delta_sr"]
        d_sr_str = "—" if d_sr is None else (f"{d_sr:+.2f}" if isinstance(d_sr, float) else str(d_sr))
        lines.append(
            "| {exp} | {code} | {mr} | {dmr} | {sr} | {dsr} | {t} |".format(
                exp=row["experiment"],
                code=row["code_change"] or "—",
                mr="—" if mr is None else f"{mr:.2f}",
                dmr="—" if d_mr is None else f"{d_mr:+.2f}",
                sr=sr,
                dsr=d_sr_str,
                t="—" if row["train_time_min"] is None else f"{row['train_time_min']:.1f}",
            )
        )

    table = "\n".join(lines)
    print(table, flush=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, "summary.md"), "w", encoding="utf-8") as f:
        f.write(table + "\n")
    with open(os.path.join(RESULTS_DIR, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2, ensure_ascii=False, default=str)
    print(f"\nСохранено: {os.path.join(RESULTS_DIR, 'summary.md')}", flush=True)
    print(f"Сохранено: {os.path.join(RESULTS_DIR, 'summary.json')}", flush=True)


if __name__ == "__main__":
    main()
