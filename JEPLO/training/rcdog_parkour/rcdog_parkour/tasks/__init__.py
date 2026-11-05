"""Register the four independent RCDog stages without loading simulator assets eagerly."""

import gymnasium as gym


# The original ID remains a compatibility entry for the current precision preset.
_TASKS = (
    ("RCDog-Locomotion", "stage4_precision", "RCDogStage4Precision"),
    ("RCDog-Stage1-Flat", "stage1_flat", "RCDogStage1Flat"),
    ("RCDog-Stage2-BasicTerrain", "stage2_basic_terrain", "RCDogStage2BasicTerrain"),
    ("RCDog-Stage3-Obstacles", "stage3_obstacles", "RCDogStage3Obstacles"),
    ("RCDog-Stage4-Precision", "stage4_precision", "RCDogStage4Precision"),
)

for task_id, module, config in _TASKS:
    gym.register(
        id=task_id,
        entry_point=f"{__name__}.rcdog_loco_env:RCDogLocoEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.{module}:{config}EnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.{module}:{config}PPOCfg",
        },
    )
