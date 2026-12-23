"""Общие настройки среды PandaPickCube и модели RSL-RL.

Конфигурация используется обучением и инференсом, чтобы обе части проекта
работали с одинаковой архитектурой политики.

Автор: Виталий Мальцев.
"""
from __future__ import annotations

from typing import Any

from mujoco_playground.config import manipulation_params

AUTHOR = "Виталий Мальцев"
ENV_NAME = "PandaPickCube"

ACTOR_HIDDEN_DIMS = [512, 256, 128]
CRITIC_HIDDEN_DIMS = [512, 256, 128]
ACTIVATION = "elu"
INIT_NOISE_STD = 1.0


def _build_network_config() -> tuple[dict[str, Any], dict[str, Any]]:
    """Формирует конфигурации актёра и критика."""
    actor = {
        "class_name": "rsl_rl.models.mlp_model.MLPModel",
        "hidden_dims": list(ACTOR_HIDDEN_DIMS),
        "activation": ACTIVATION,
        "distribution_cfg": {
            "class_name": "rsl_rl.modules.distribution.GaussianDistribution",
            "init_std": INIT_NOISE_STD,
        },
    }
    critic = {
        "class_name": "rsl_rl.models.mlp_model.MLPModel",
        "hidden_dims": list(CRITIC_HIDDEN_DIMS),
        "activation": ACTIVATION,
    }
    return actor, critic


def _configure_observation_groups(config: dict[str, Any], obs_size: Any) -> None:
    """Назначает группы наблюдений с учётом формата среды."""
    critic_group = "privileged_state" if isinstance(obs_size, dict) else "state"
    config["obs_groups"] = {
        "actor": ["state"],
        "critic": [critic_group],
    }


def build_runner_cfg(obs_size: Any) -> dict[str, Any]:
    """Строит словарь OnPolicyRunner для RSL-RL 3.x.

    Args:
        obs_size: raw_env.observation_size — целое число или словарь
            для среды с асимметричными наблюдениями.

    Returns:
        Конфигурация, совместимая с OnPolicyRunner.
    """
    config = manipulation_params.rsl_rl_config(ENV_NAME).to_dict()
    config.pop("policy", None)

    actor, critic = _build_network_config()
    config["actor"] = actor
    config["critic"] = critic
    _configure_observation_groups(config, obs_size)
    return config
