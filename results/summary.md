| Эксперимент | Изменения в коде | mean_reward | Δ mean_reward | SR | Δ SR | Время, мин |
|---|---|---:|---:|---:|---:|---:|
| baseline | — | 1367.65 | +0.00 | 10/10 | +0.00 | 75.1 |
| scale | MAX_ITERS = 500 (вместо 1001) | 1277.20 | -90.45 | 8/10 | -0.20 | 37.8 |
| box_target_strong | env_cfg.reward_config.scales.box_target = 40.0 | 700.74 | -666.91 | 0/10 | -1.00 | 73.4 |
| qpos_strong | env_cfg.reward_config.scales.robot_target_qpos = 30.0 | 4536.66 | +3169.02 | 0/10 | -1.00 | 63.9 |
| no_floor_strong | env_cfg.reward_config.scales.no_floor_collision = 2.5 | 1714.64 | +347.00 | 10/10 | +0.00 | 70.3 |
