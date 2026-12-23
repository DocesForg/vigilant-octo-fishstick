"""Инференс обученной политики PandaPickCube.

Автор: Виталий Мальцев.
Загрузка использует исходный build_runner_cfg и штатный runner.load, поэтому
веса actor/critic из существующих model_N.pt остаются совместимыми.
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from typing import Any

import jax
import mujoco
import mujoco.viewer
import numpy as np
import torch
from mujoco_playground import registry, wrapper_torch
from rsl_rl.runners import OnPolicyRunner

from config import ENV_NAME, build_runner_cfg
from device_utils import (
    apply_mjx_overrides_to_playground_cfg,
    default_torch_device,
    rslrl_brax_wrapper_jax_device_rank,
)

AUTHOR = "Виталий Мальцев"
GRASP_Z_THRESHOLD = 0.2
SUCCESS_THRESHOLD = 0.05
RENDER_HEIGHT = 480
RENDER_WIDTH = 640
RENDER_EVERY = 2

jax.config.update("jax_default_matmul_precision", "highest")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Инференс обученной политики PandaPickCube")
    parser.add_argument("--checkpoint", required=True, help="Путь к model_N.pt")
    parser.add_argument("--device", default=None, help="Устройство PyTorch")
    parser.add_argument("--record", default=None, help="Путь для сохранения MP4")
    parser.add_argument("--episodes", type=int, default=5, help="Количество эпизодов")
    parser.add_argument("--seed", type=int, default=42, help="Начальное значение генератора")
    parser.add_argument("--cube_x", type=float, default=None, help="Начальная координата куба X")
    parser.add_argument("--cube_y", type=float, default=None, help="Начальная координата куба Y")
    parser.add_argument("--obs_noise", type=float, default=0.0, help="Стандартное отклонение шума наблюдений")
    return parser.parse_args()


def _maybe_add_obs_noise(obs_torch: torch.Tensor, obs_noise: float) -> torch.Tensor:
    if obs_noise < 0:
        raise ValueError("obs_noise не может быть отрицательным")
    return obs_torch + torch.randn_like(obs_torch) * obs_noise if obs_noise else obs_torch


def _cube_z(state) -> float:
    return float(state.data.qpos[..., 11])


def _box_pos(state) -> np.ndarray:
    qpos = state.data.qpos
    return np.asarray([float(qpos[..., i]) for i in (9, 10, 11)])


def _target_pos(state) -> np.ndarray:
    return np.asarray(state.info["target_pos"]).flatten()


def _pos_err(state) -> float:
    return float(np.linalg.norm(_target_pos(state) - _box_pos(state)))


def create_inference_environment(device: str):
    cfg = registry.get_default_config(ENV_NAME)
    apply_mjx_overrides_to_playground_cfg(cfg)
    raw_env = registry.load(ENV_NAME, config=cfg)
    wrapped = wrapper_torch.RSLRLBraxWrapper(
        raw_env,
        num_actors=1,
        seed=1,
        episode_length=cfg.episode_length,
        action_repeat=1,
        device_rank=rslrl_brax_wrapper_jax_device_rank(device),
    )
    wrapped.device = torch.device(device)
    wrapped.cfg = {}
    return cfg, raw_env, wrapped


def build_runner(checkpoint_path: str, device: str) -> OnPolicyRunner:
    """Создаёт runner с исходной архитектурой и загружает старый checkpoint."""
    checkpoint = Path(checkpoint_path).expanduser()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Чекпоинт не найден: {checkpoint}")
    cfg, raw_env, wrapped = create_inference_environment(device)
    runner_cfg = build_runner_cfg(raw_env.observation_size)
    runner = OnPolicyRunner(wrapped, runner_cfg, str(checkpoint.resolve().parent), device=device)
    # map_location обеспечивает загрузку checkpoint, сохранённого на другой платформе.
    runner.load(str(checkpoint), map_location=device)
    return runner


def _override_cube_pos(state, cube_x: float | None, cube_y: float | None):
    """Изменяет только x/y freejoint куба; остальные данные состояния сохраняются."""
    qpos = state.data.qpos
    if cube_x is not None:
        qpos = qpos.at[..., 9].set(cube_x)
    if cube_y is not None:
        qpos = qpos.at[..., 10].set(cube_y)
    return state.replace(data=state.data.replace(qpos=qpos))


def _observation_tensor(state, is_dict_obs: bool, obs_noise: float) -> torch.Tensor:
    observation = state.obs["state"] if is_dict_obs else state.obs
    return _maybe_add_obs_noise(wrapper_torch._jax_to_torch(observation), obs_noise)


def _policy_action(policy, observation: torch.Tensor):
    with torch.no_grad():
        action = policy({"state": observation})
        return torch.clip(action, -1.0, 1.0)


def rollout_single_episode(
    env, policy, rng, episode_length: int, is_dict_obs: bool,
    jit_reset, jit_step, cube_x=None, cube_y=None, obs_noise=0.0,
):
    """Выполняет один эпизод и возвращает trajectory, reward и метрики."""
    state = jit_reset(rng)
    if cube_x is not None or cube_y is not None:
        state = _override_cube_pos(state, cube_x, cube_y)

    trajectory = [state]
    total_reward = 0.0
    max_cube_z = _cube_z(state)
    final_pos_err = _pos_err(state)

    for _ in range(episode_length):
        observation = _observation_tensor(state, is_dict_obs, obs_noise)
        action = _policy_action(policy, observation)
        state = jit_step(state, wrapper_torch._torch_to_jax(action.flatten()))
        trajectory.append(state)
        total_reward += float(state.reward)
        max_cube_z = max(max_cube_z, _cube_z(state))
        final_pos_err = _pos_err(state)
        if bool(state.done):
            break

    grasped = max_cube_z > GRASP_Z_THRESHOLD
    success = final_pos_err < SUCCESS_THRESHOLD
    return trajectory, total_reward, grasped, success, final_pos_err


def _print_episode(index: int, count: int, reward: float, grasped: bool, success: bool, error: float) -> None:
    print(
        f"  Эпизод {index}/{count}: reward = {reward:.2f}, "
        f"захват: {'✔' if grasped else '✘'}, успех: {'✔' if success else '✘'} "
        f"(расстояние до цели = {error:.3f} м, threshold = {SUCCESS_THRESHOLD:.2f} м)"
    )


def _print_summary(rewards: list[float], grasps: int, successes: int) -> None:
    if not rewards:
        print("Эпизоды не были выполнены.")
        return
    print(
        f"\nИтого: захватов {grasps}/{len(rewards)}, "
        f"success rate = {successes}/{len(rewards)}, "
        f"средняя награда {sum(rewards) / len(rewards):.2f}"
    )


def run_interactive(env, policy, args, env_cfg, is_dict_obs):
    """Показывает эпизоды в mujoco.viewer."""
    print("Запуск интерактивного просмотра через mujoco.viewer...")
    print("(в контейнере с VNC: http://localhost:6080/vnc.html)\n")
    jit_reset, jit_step = jax.jit(env.reset), jax.jit(env.step)
    mj_data = mujoco.MjData(env.mj_model)
    rewards: list[float] = []
    grasps = successes = 0

    with mujoco.viewer.launch_passive(env.mj_model, mj_data) as viewer:
        for episode in range(args.episodes):
            state = jit_reset(jax.random.PRNGKey(args.seed + episode))
            if args.cube_x is not None or args.cube_y is not None:
                state = _override_cube_pos(state, args.cube_x, args.cube_y)
            total_reward = 0.0
            max_cube_z = _cube_z(state)
            error = _pos_err(state)

            for _ in range(env_cfg.episode_length):
                if not viewer.is_running():
                    print("Viewer закрыт.")
                    _print_summary(rewards, grasps, successes)
                    return
                action = _policy_action(policy, _observation_tensor(state, is_dict_obs, args.obs_noise))
                state = jit_step(state, wrapper_torch._torch_to_jax(action.flatten()))
                total_reward += float(state.reward)
                max_cube_z = max(max_cube_z, _cube_z(state))
                error = _pos_err(state)

                mj_data.qpos[:] = np.asarray(state.data.qpos).flatten()
                mj_data.qvel[:] = np.asarray(state.data.qvel).flatten()
                mujoco.mj_forward(env.mj_model, mj_data)
                viewer.sync()
                time.sleep(env.dt)
                if bool(state.done):
                    break

            grasped, success = max_cube_z > GRASP_Z_THRESHOLD, error < SUCCESS_THRESHOLD
            rewards.append(total_reward)
            grasps += int(grasped)
            successes += int(success)
            _print_episode(episode + 1, args.episodes, total_reward, grasped, success, error)

    _print_summary(rewards, grasps, successes)


def run_record(env, policy, args, env_cfg, is_dict_obs, record_path: str):
    """Сохраняет последовательность рендеров в MP4."""
    import imageio.v3 as iio

    jit_reset, jit_step = jax.jit(env.reset), jax.jit(env.step)
    frames: list[np.ndarray] = []
    rewards: list[float] = []
    grasps = successes = 0
    fps = 1.0 / env.dt / RENDER_EVERY

    for episode in range(args.episodes):
        trajectory, reward, grasped, success, error = rollout_single_episode(
            env, policy, jax.random.PRNGKey(args.seed + episode),
            env_cfg.episode_length, is_dict_obs, jit_reset, jit_step,
            cube_x=args.cube_x, cube_y=args.cube_y, obs_noise=args.obs_noise,
        )
        rewards.append(reward)
        grasps += int(grasped)
        successes += int(success)
        _print_episode(episode + 1, args.episodes, reward, grasped, success, error)
        rendered = env.render(trajectory[::RENDER_EVERY], height=RENDER_HEIGHT, width=RENDER_WIDTH)
        frames.extend(np.asarray(frame) for frame in rendered)

    _print_summary(rewards, grasps, successes)
    if not frames:
        raise RuntimeError("MuJoCo не вернул кадров для записи видео")
    output = Path(record_path).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    print(f"\nСохранение видео: {output} ({len(frames)} кадров, {fps:.0f} fps)")
    iio.imwrite(str(output), np.stack(frames), fps=fps)
    print("Готово!")


def main() -> None:
    args = parse_args()
    if args.episodes < 1:
        raise SystemExit("--episodes должен быть не меньше 1")
    if args.obs_noise < 0:
        raise SystemExit("--obs_noise не может быть отрицательным")

    torch.manual_seed(args.seed)
    device = default_torch_device(args.device)
    print(f"Загрузка чекпоинта: {args.checkpoint}")
    runner = build_runner(args.checkpoint, device)
    policy = runner.get_inference_policy(device=device)

    env_cfg, raw_env, _ = create_inference_environment(device)
    is_dict_obs = isinstance(raw_env.observation_size, dict)
    print(f"Среда: {ENV_NAME}\nУстройство: {device}\nЭпизодов: {args.episodes}\n")
    if args.record:
        run_record(raw_env, policy, args, env_cfg, is_dict_obs, args.record)
    else:
        run_interactive(raw_env, policy, args, env_cfg, is_dict_obs)


if __name__ == "__main__":
    main()
