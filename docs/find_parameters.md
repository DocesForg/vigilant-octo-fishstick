# Практика урока 2: где живут параметры обучения

Таблица заполнена по коду репозитория `Practice_1` (`config.py`, `train.py`, `device_utils.py`) и исходникам `mujoco_playground==0.1.0`.

| Параметр | Файл / способ доступа | Имя ключа / флага | Значение по умолчанию |
|---|---|---|---|
| `num_envs` | `train.py` — аргумент командной строки (argparse); фактическое значение вычисляет `device_utils.default_num_envs()` (в Colab — переменная `NUM_ENVS` в ячейке настроек) | флаг `--num_envs` (`args.num_envs`) | `4096` на CUDA‑GPU, `64` на CPU/MPS (argparse: `default=None`) |
| `learning_rate` | `config.py` → `build_runner_cfg()` вызывает `mujoco_playground.config.manipulation_params.rsl_rl_config("PandaPickCube")` и копирует PPO‑конфиг в словарь `cfg_dict`; в Colab — через `cfg_dict["algorithm"]["learning_rate"]` | `cfg_dict["algorithm"]["learning_rate"]` | `1e-3` |
| `max_iters` | `train.py` — аргумент командной строки (argparse) (в Colab — переменная `MAX_ITERS` в ячейке настроек) | флаг `--max_iters` (`args.max_iters`) | `1001` |
| `gripper_box` | `mujoco_playground/_src/manipulation/franka_emika_panda/pick.py` → `default_config().reward_config.scales`; переопределяется в `train.py` до `registry.load(...)` строкой `env_cfg.reward_config.scales.gripper_box = <значение>` | `env_cfg.reward_config.scales.gripper_box` | `4.0` |

## Группы параметров

- `num_envs` — параметр среды: сколько параллельных копий среды собирают опыт за итерацию.
- `learning_rate`, `max_iters` — гиперпараметры алгоритма: шаг обновления весов PPO и длительность обучения.
- `gripper_box` (как и `box_target`, `no_floor_collision`, `robot_target_qpos`) — параметр задачи/награды: вес компоненты в `reward_config.scales`.

## Остальные веса награды PandaPickCube (для справки)

| Компонента | Значение по умолчанию | Что поощряет |
|---|---:|---|
| `gripper_box` | 4.0 | близость гриппера к кубу (активна всегда) |
| `box_target` | 8.0 | близость куба к цели (активна только после первого касания куба) |
| `no_floor_collision` | 0.25 | отсутствие касания пола рукой |
| `robot_target_qpos` | 0.3 | близость суставов руки к стартовой конфигурации |
