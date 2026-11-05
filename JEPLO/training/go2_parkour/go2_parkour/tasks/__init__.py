"""Register the upstream task lazily so RCDog imports need no Go2 assets."""

import gymnasium as gym

gym.register(
    id="Unitree-Go2-Locomotion",
    entry_point=f"{__name__}.go2_loco_env:Go2LocoEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.go2_loco_env_cfg:Go2LocoEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.go2_loco_ppo_cfg:Go2LocoPPOCfg",
    },
)
