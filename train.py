"""Обучение PandaPickCube с RSL-RL PPO.

Автор: Виталий Мальцев.

Совместимость: сохраняются исходные имена CLI-аргументов, каталог logs/<exp>,
формат config.json и стандартные файлы чекпоинтов RSL-RL (model_N.pt).
"""
from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import jax
import torch
from mujoco_playground import registry, wrapper_torch
from rsl_rl.runners import OnPolicyRunner

from config import ENV_NAME, build_runner_cfg
from device_utils import (
    apply_mjx_overrides_to_playground_cfg,
    default_num_envs,
    default_torch_device,
    rslrl_brax_wrapper_jax_device_rank,
)

AUTHOR = "Виталий Мальцев"
jax.config.update("jax_default_matmul_precision", "highest")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Обучение PandaPickCube (RSL-RL PPO)")
    parser.add_argument("--exp_name", default=None, help="Имя эксперимента")
    parser.add_argument("--num_envs", type=int, default=None, help="Количество параллельных сред")
    parser.add_argument("--max_iters", type=int, default=1001, help="Количество итераций обучения")
    parser.add_argument("--device", default=None, help="Устройство PyTorch")
    parser.add_argument("--resume", default=None, help="Путь к чекпоинту для продолжения")
    parser.add_argument("--save_interval", type=int, default=50, help="Интервал сохранения чекпоинтов")
    parser.add_argument("--seed", type=int, default=1, help="Начальное значение генератора")
    return parser.parse_args()


def resolve_log_dir(args: argparse.Namespace) -> str:
    """Выбирает прежний каталог эксперимента, в том числе при resume."""
    if args.exp_name:
        name = args.exp_name
    elif args.resume:
        name = Path(args.resume).resolve().parent.name
    else:
        name = f"{ENV_NAME}_{datetime.now():%Y%m%d_%H%M%S}"
    path = Path("logs") / name
    path.mkdir(parents=True, exist_ok=True)
    return str(path)


def create_environment(num_envs: int, seed: int, device: str):
    """Создаёт среду Playground и совместимую обёртку RSL-RL."""
    cfg = registry.get_default_config(ENV_NAME)
    apply_mjx_overrides_to_playground_cfg(cfg)
    raw_env = registry.load(ENV_NAME, config=cfg)
    wrapped = wrapper_torch.RSLRLBraxWrapper(
        raw_env,
        num_actors=num_envs,
        seed=seed,
        episode_length=cfg.episode_length,
        action_repeat=1,
        device_rank=rslrl_brax_wrapper_jax_device_rank(device),
    )
    wrapped.device = torch.device(device)
    # Требуется Logger в RSL-RL 3.x.
    wrapped.cfg = {}
    return cfg, raw_env, wrapped


def build_training_config(observation_size: Any, args: argparse.Namespace) -> dict:
    """Подготавливает конфигурацию, не меняя архитектуру actor/critic."""
    cfg = build_runner_cfg(observation_size)
    cfg["seed"] = args.seed
    cfg["max_iterations"] = args.max_iters
    cfg["save_interval"] = args.save_interval
    return cfg


def save_config(config: dict, log_dir: str) -> str:
    path = os.path.join(log_dir, "config.json")
    with open(path, "w", encoding="utf-8") as stream:
        json.dump(config, stream, indent=2, ensure_ascii=False, default=str)
    return path


def run_training(runner: OnPolicyRunner, args: argparse.Namespace) -> float:
    """Запускает обучение; max_iters сохраняет прежнюю семантику RSL-RL."""
    started = time.monotonic()
    runner.learn(num_learning_iterations=args.max_iters, init_at_random_ep_len=False)
    return time.monotonic() - started


def main() -> None:
    args = parse_args()
    if args.max_iters < 1 or args.save_interval < 1:
        raise SystemExit("--max_iters и --save_interval должны быть положительными")

    device = default_torch_device(args.device)
    num_envs = default_num_envs(args.num_envs)
    log_dir = resolve_log_dir(args)
    print(f"Среда:             {ENV_NAME}")
    print(f"Устройство:        {device}")
    print(f"Параллельных сред: {num_envs}")
    print(f"Итерации:          {args.max_iters}")
    print(f"Лог/чекпоинты:     {log_dir}\n")

    env_cfg, raw_env, env = create_environment(num_envs, args.seed, device)
    runner_cfg = build_training_config(raw_env.observation_size, args)
    config_path = save_config(runner_cfg, log_dir)
    print(f"Конфиг сохранён: {config_path}")

    runner = OnPolicyRunner(env, runner_cfg, log_dir, device=device)
    if args.resume:
        if not os.path.isfile(args.resume):
            raise FileNotFoundError(f"Чекпоинт не найден: {args.resume}")
        print(f"Загрузка чекпоинта: {args.resume}")
        runner.load(args.resume, map_location=device)

    print("=" * 60, "\n  Начинаю обучение...\n", "=" * 60, sep="")
    elapsed = run_training(runner, args)
    print(f"\nОбучение завершено за {elapsed:.0f} с ({elapsed / 60:.1f} мин)")
    print(f"Логи и чекпоинты: {log_dir}")


if __name__ == "__main__":
    main()
