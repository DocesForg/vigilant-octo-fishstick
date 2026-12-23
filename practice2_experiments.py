"""Практика 2: эксперименты с конфигурацией обучения PandaPickCube (RSL-RL PPO).

Автор: Виталий Мальцев.

Скрипт запускает обучение и инференс для одного эксперимента и сохраняет
результаты в JSON. Предназначен для запуска в Google Colab (GPU) или локально
на машине с CUDA. В Colab обучение идёт через этот скрипт, а не через
CLI-флаги train.py, поэтому все параметры запуска задаются в словаре
EXPERIMENTS ниже.

Примеры:
    python practice2_experiments.py --experiment baseline --stage train
    python practice2_experiments.py --experiment baseline --stage eval
    python practice2_experiments.py --experiment baseline --stage all
"""

from __future__ import annotations

import argparse
import gc
import glob
import json
import os
import re
import time

# Настройки для headless-запуска в Colab (должны быть выставлены до импорта JAX/MuJoCo).
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import numpy as np

from device_utils import (
    apply_mjx_overrides_to_playground_cfg,
    rslrl_brax_wrapper_jax_device_rank,
)

import jax
import torch
from mujoco_playground import registry, wrapper_torch
from rsl_rl.runners import OnPolicyRunner

from config import ENV_NAME, build_runner_cfg

AUTHOR = "Виталий Мальцев"

jax.config.update("jax_default_matmul_precision", "highest")

# Порог подъёма куба и порог успеха — как в inference.py.
GRASP_Z_THRESHOLD = 0.2
SUCCESS_THRESHOLD = 0.05

RESULTS_DIR = os.environ.get("P2_RESULTS_DIR", "results")
LOGS_DIR = os.environ.get("P2_LOGS_DIR", "logs")


# ----------------------------------------------------------------------------
# Конфигурация экспериментов Практики 2.
# baseline — дефолтная конфигурация (num_envs=4096, max_iters=1001).
# В каждом следующем эксперименте меняется ровно один параметр.
# ----------------------------------------------------------------------------
DEFAULT_NUM_ENVS = 4096
DEFAULT_MAX_ITERS = 1001
DEFAULT_SAVE_INTERVAL = 50
DEFAULT_SEED = 1

EXPERIMENTS = {
    "baseline": {
        "num_envs": DEFAULT_NUM_ENVS,
        "max_iters": DEFAULT_MAX_ITERS,
        "save_interval": DEFAULT_SAVE_INTERVAL,
        "seed": DEFAULT_SEED,
        "overrides": {},
        "code_change": "—",
    },
    "scale": {
        "num_envs": DEFAULT_NUM_ENVS,
        "max_iters": 500,
        "save_interval": DEFAULT_SAVE_INTERVAL,
        "seed": DEFAULT_SEED,
        "overrides": {},
        "code_change": "MAX_ITERS = 500 (вместо 1001)",
    },
    "box_target_strong": {
        "num_envs": DEFAULT_NUM_ENVS,
        "max_iters": DEFAULT_MAX_ITERS,
        "save_interval": DEFAULT_SAVE_INTERVAL,
        "seed": DEFAULT_SEED,
        "overrides": {"reward_config.scales.box_target": 40.0},
        "code_change": "env_cfg.reward_config.scales.box_target = 40.0",
    },
    "qpos_strong": {
        "num_envs": DEFAULT_NUM_ENVS,
        "max_iters": DEFAULT_MAX_ITERS,
        "save_interval": DEFAULT_SAVE_INTERVAL,
        "seed": DEFAULT_SEED,
        "overrides": {"reward_config.scales.robot_target_qpos": 30.0},
        "code_change": "env_cfg.reward_config.scales.robot_target_qpos = 30.0",
    },
    "no_floor_strong": {
        "num_envs": DEFAULT_NUM_ENVS,
        "max_iters": DEFAULT_MAX_ITERS,
        "save_interval": DEFAULT_SAVE_INTERVAL,
        "seed": DEFAULT_SEED,
        "overrides": {"reward_config.scales.no_floor_collision": 2.5},
        "code_change": "env_cfg.reward_config.scales.no_floor_collision = 2.5",
    },
    # Диагностический короткий запуск для проверки среды (на полном числе сред).
    "smoke": {
        "num_envs": 4096,
        "max_iters": 3,
        "save_interval": 3,
        "seed": DEFAULT_SEED,
        "overrides": {},
        "code_change": "smoke test: NUM_ENVS=4096, MAX_ITERS=3",
    },
}


def detect_device() -> str:
    if torch.cuda.is_available():
        return "cuda:0"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def apply_overrides(env_cfg, overrides: dict) -> None:
    """Применяет точечные переопределения к конфигу среды до registry.load()."""
    if not overrides:
        return
    with env_cfg.unlocked():
        for dotted_path, value in overrides.items():
            parts = dotted_path.split(".")
            obj = env_cfg
            for part in parts[:-1]:
                obj = getattr(obj, part)
            setattr(obj, parts[-1], value)


def make_env_cfg(exp_cfg: dict):
    env_cfg = registry.get_default_config(ENV_NAME)
    apply_mjx_overrides_to_playground_cfg(env_cfg)
    apply_overrides(env_cfg, exp_cfg.get("overrides", {}))
    return env_cfg


# ----------------------------------------------------------------------------
# Вспомогательные функции инференса (логика как в inference.py).
# ----------------------------------------------------------------------------
def _cube_z(state) -> float:
    return float(state.data.qpos[..., 11])


def _box_pos(state) -> np.ndarray:
    qpos = state.data.qpos
    return np.array([float(qpos[..., 9]), float(qpos[..., 10]), float(qpos[..., 11])])


def _target_pos(state) -> np.ndarray:
    return np.array(state.info["target_pos"]).flatten()


def _pos_err(state) -> float:
    return float(np.linalg.norm(_target_pos(state) - _box_pos(state)))


def _iter_num(path: str) -> int:
    m = re.search(r"model_(\d+)\.pt$", path)
    return int(m.group(1)) if m else -1


def find_final_checkpoint(log_dir: str) -> str | None:
    checkpoints = glob.glob(os.path.join(log_dir, "model_*.pt"))
    if not checkpoints:
        return None
    return max(checkpoints, key=_iter_num)


def read_last_mean_reward(log_dir: str) -> dict:
    """Читает последнее значение mean_reward из TensorBoard-логов RSL-RL.

    Поддерживает несколько файлов событий (например, после возобновления
    обучения из чекпоинта) и выбирает значение с наибольшим шагом.
    """
    info = {"mean_reward": None, "tag": None, "all_scalar_tags": [], "files": []}
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    except Exception as exc:  # pragma: no cover
        info["error"] = f"tensorboard import failed: {exc}"
        return info

    files = sorted(
        glob.glob(os.path.join(log_dir, "events.out.tfevents.*")),
        key=os.path.getmtime,
    )
    info["files"] = files
    if not files:
        info["error"] = "no tensorboard event files found"
        return info

    all_tags = set()
    best = None  # (step, wall_time, value, tag, file)
    for fp in files:
        try:
            ea = EventAccumulator(fp, size_guidance={"scalars": 0})
            ea.Reload()
            tags = list(ea.Tags().get("scalars", []))
            all_tags.update(tags)
            candidates = [t for t in tags if t.lower().endswith("mean_reward")]
            if not candidates:
                candidates = [t for t in tags if "mean_reward" in t.lower()]
            if not candidates:
                candidates = [t for t in tags if "reward" in t.lower()]
            if not candidates:
                continue
            tag = candidates[0]
            events = ea.Scalars(tag)
            if not events:
                continue
            last = events[-1]
            cand = (int(last.step), float(last.wall_time), float(last.value), tag, fp)
            if best is None or (cand[0], cand[1]) > (best[0], best[1]):
                best = cand
        except Exception as exc:  # pragma: no cover
            info.setdefault("errors", []).append(f"{fp}: {exc}")

    info["all_scalar_tags"] = sorted(all_tags)
    if best is not None:
        info["tag"] = best[3]
        info["mean_reward"] = best[2]
        info["step"] = best[0]
        info["source_file"] = best[4]
    else:
        info["error"] = "mean_reward scalar tag not found"
    return info


# ----------------------------------------------------------------------------
# Стадии
# ----------------------------------------------------------------------------
def stage_train(exp_name: str, exp_cfg: dict) -> dict:
    os.makedirs(LOGS_DIR, exist_ok=True)
    log_dir = os.path.join(LOGS_DIR, exp_name)
    os.makedirs(log_dir, exist_ok=True)

    device = detect_device()
    device_rank = rslrl_brax_wrapper_jax_device_rank(device)

    env_cfg = make_env_cfg(exp_cfg)
    raw_env = registry.load(ENV_NAME, config=env_cfg)

    brax_env = wrapper_torch.RSLRLBraxWrapper(
        raw_env,
        num_actors=exp_cfg["num_envs"],
        seed=exp_cfg["seed"],
        episode_length=env_cfg.episode_length,
        action_repeat=1,
        device_rank=device_rank,
    )
    brax_env.device = torch.device(device)
    brax_env.cfg = {}

    runner_cfg = build_runner_cfg(raw_env.observation_size)
    runner_cfg["seed"] = exp_cfg["seed"]
    runner_cfg["max_iterations"] = exp_cfg["max_iters"]
    runner_cfg["save_interval"] = exp_cfg["save_interval"]

    with open(os.path.join(log_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(runner_cfg, f, indent=2, default=str)
    with open(os.path.join(log_dir, "experiment.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "experiment": exp_name,
                "env_name": ENV_NAME,
                "device": device,
                "num_envs": exp_cfg["num_envs"],
                "max_iters": exp_cfg["max_iters"],
                "save_interval": exp_cfg["save_interval"],
                "seed": exp_cfg["seed"],
                "overrides": exp_cfg.get("overrides", {}),
                "code_change": exp_cfg.get("code_change", ""),
                "learning_rate": runner_cfg.get("algorithm", {}).get("learning_rate"),
            },
            f,
            indent=2,
            ensure_ascii=False,
            default=str,
        )

    print("=" * 70, flush=True)
    print(f"Эксперимент: {exp_name}", flush=True)
    print(f"Устройство: {device}", flush=True)
    print(f"num_envs: {exp_cfg['num_envs']}", flush=True)
    print(f"max_iters: {exp_cfg['max_iters']}", flush=True)
    print(f"overrides: {exp_cfg.get('overrides', {})}", flush=True)
    print(f"learning_rate: {runner_cfg.get('algorithm', {}).get('learning_rate')}", flush=True)
    print("=" * 70, flush=True)

    runner = OnPolicyRunner(brax_env, runner_cfg, log_dir, device=device)

    # Автоматическое возобновление, если в logs/<exp>/ уже есть чекпоинт
    # (например, после аварийного завершения из-за NaN в среде).
    resume_path = find_final_checkpoint(log_dir)
    resume_iter = _iter_num(resume_path) if resume_path else -1
    already_finished = resume_iter >= exp_cfg["max_iters"] - 1
    resumed_from = None

    if resume_path and not already_finished:
        print(f"Возобновление обучения из чекпоинта: {resume_path} (итерация {resume_iter})", flush=True)
        runner.load(resume_path, map_location=device)
        resumed_from = resume_path

    if already_finished:
        print(
            f"Обучение уже завершено: найден финальный чекпоинт {resume_path} "
            f"(итерация {resume_iter} >= {exp_cfg['max_iters'] - 1})",
            flush=True,
        )
        remaining_iters = 0
    else:
        start_iter = runner.current_learning_iteration if resumed_from else 0
        remaining_iters = max(0, exp_cfg["max_iters"] - start_iter)
        print(f"Итераций к выполнению в этой сессии: {remaining_iters}", flush=True)

    t_start = time.time()
    if remaining_iters > 0:
        runner.learn(
            num_learning_iterations=remaining_iters,
            init_at_random_ep_len=False,
        )
    elapsed = time.time() - t_start

    ckpt = find_final_checkpoint(log_dir)
    reward_info = read_last_mean_reward(log_dir)

    result = {
        "experiment": exp_name,
        "stage": "train",
        "env_name": ENV_NAME,
        "device": device,
        "num_envs": exp_cfg["num_envs"],
        "max_iters": exp_cfg["max_iters"],
        "seed": exp_cfg["seed"],
        "overrides": exp_cfg.get("overrides", {}),
        "code_change": exp_cfg.get("code_change", ""),
        "learning_rate": runner_cfg.get("algorithm", {}).get("learning_rate"),
        "train_time_sec": elapsed,
        "train_time_min": elapsed / 60.0,
        "resumed_from": resumed_from,
        "iterations_run_this_session": remaining_iters,
        "log_dir": log_dir,
        "final_checkpoint": ckpt,
        "final_mean_reward": reward_info.get("mean_reward"),
        "mean_reward_tag": reward_info.get("tag"),
        "reward_scalar_tags": reward_info.get("all_scalar_tags", []),
        "reward_read_info": reward_info,
    }
    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_path = os.path.join(RESULTS_DIR, f"{exp_name}_train.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False, default=str)

    print("=" * 70, flush=True)
    print(f"Обучение завершено за {elapsed:.1f} с ({elapsed / 60:.1f} мин)", flush=True)
    print(f"Финальный mean_reward: {result['final_mean_reward']}", flush=True)
    print(f"Финальный чекпоинт: {ckpt}", flush=True)
    print(f"Результат сохранён: {out_path}", flush=True)
    print("=" * 70, flush=True)

    del runner, brax_env, raw_env
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


def stage_eval(exp_name: str, exp_cfg: dict, episodes: int = 10, seed: int = 42) -> dict:
    device = detect_device()
    device_rank = rslrl_brax_wrapper_jax_device_rank(device)

    log_dir = os.path.join(LOGS_DIR, exp_name)
    checkpoint = find_final_checkpoint(log_dir)
    if checkpoint is None:
        raise FileNotFoundError(f"Не найден чекпоинт в {log_dir}")

    env_cfg = make_env_cfg(exp_cfg)
    raw_env = registry.load(ENV_NAME, config=env_cfg)

    brax_env = wrapper_torch.RSLRLBraxWrapper(
        raw_env,
        num_actors=1,
        seed=1,
        episode_length=env_cfg.episode_length,
        action_repeat=1,
        device_rank=device_rank,
    )
    brax_env.device = torch.device(device)
    brax_env.cfg = {}

    runner_cfg = build_runner_cfg(raw_env.observation_size)
    runner_cfg["seed"] = seed
    checkpoint_dir = os.path.dirname(os.path.abspath(checkpoint))
    runner = OnPolicyRunner(brax_env, runner_cfg, checkpoint_dir, device=device)
    runner.load(checkpoint, map_location=device)
    policy = runner.get_inference_policy(device=device)

    jit_reset = jax.jit(raw_env.reset)
    jit_step = jax.jit(raw_env.step)
    is_dict_obs = isinstance(raw_env.observation_size, dict)

    per_episode = []
    for ep in range(episodes):
        rng = jax.random.PRNGKey(seed + ep)
        state = jit_reset(rng)
        max_cube_z = _cube_z(state)
        final_pos_err = _pos_err(state)
        episode_length = env_cfg.episode_length

        # Приблизительная проверка, что гриппер дотянулся до куба (для описания поведения).
        for _ in range(episode_length):
            obs = state.obs["state"] if is_dict_obs else state.obs
            obs_torch = wrapper_torch._jax_to_torch(obs)
            with torch.no_grad():
                actions = policy({"state": obs_torch})
                actions = torch.clip(actions, -1.0, 1.0)
            state = jit_step(state, wrapper_torch._torch_to_jax(actions.flatten()))
            max_cube_z = max(max_cube_z, _cube_z(state))
            final_pos_err = _pos_err(state)
            if bool(state.done):
                break

        grasped = max_cube_z > GRASP_Z_THRESHOLD
        success = final_pos_err < SUCCESS_THRESHOLD
        per_episode.append(
            {
                "episode": ep + 1,
                "seed": seed + ep,
                "grasped": bool(grasped),
                "success": bool(success),
                "max_cube_z": float(max_cube_z),
                "final_pos_err": float(final_pos_err),
            }
        )
        print(
            f"  эпизод {ep + 1}/{episodes}: "
            f"grasped={grasped}, success={success}, "
            f"final_pos_err={final_pos_err:.4f} м",
            flush=True,
        )

    n_success = sum(int(e["success"]) for e in per_episode)
    n_grasped = sum(int(e["grasped"]) for e in per_episode)
    result = {
        "experiment": exp_name,
        "stage": "eval",
        "env_name": ENV_NAME,
        "device": device,
        "checkpoint": checkpoint,
        "episodes": episodes,
        "seed": seed,
        "success_count": n_success,
        "sr": n_success / episodes if episodes else 0.0,
        "sr_str": f"{n_success}/{episodes}",
        "grasp_count": n_grasped,
        "mean_final_pos_err": float(np.mean([e["final_pos_err"] for e in per_episode])) if per_episode else None,
        "per_episode": per_episode,
    }
    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_path = os.path.join(RESULTS_DIR, f"{exp_name}_eval.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False, default=str)

    print(
        f"Итог инференса {exp_name}: SR = {result['sr_str']}, "
        f"grasped = {n_grasped}/{episodes}, "
        f"mean_final_pos_err = {result['mean_final_pos_err']:.4f} м",
        flush=True,
    )
    print(f"Результат сохранён: {out_path}", flush=True)

    del runner, brax_env, raw_env, policy
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Эксперименты Практики 2 (PandaPickCube)")
    parser.add_argument("--experiment", required=True, choices=sorted(EXPERIMENTS.keys()))
    parser.add_argument("--stage", default="all", choices=["train", "eval", "all"])
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--eval_seed", type=int, default=42)
    args = parser.parse_args()

    exp_cfg = EXPERIMENTS[args.experiment]
    print(f"Запуск эксперимента '{args.experiment}', стадия '{args.stage}'", flush=True)

    if args.stage in ("train", "all"):
        stage_train(args.experiment, exp_cfg)
    if args.stage in ("eval", "all"):
        stage_eval(args.experiment, exp_cfg, episodes=args.episodes, seed=args.eval_seed)


if __name__ == "__main__":
    main()
