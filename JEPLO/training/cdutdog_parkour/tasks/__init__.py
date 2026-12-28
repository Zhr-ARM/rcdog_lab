"""导入本模块即可注册 CDUT 任务。仿真相关模块在创建环境时加载。"""

import gymnasium as gym

gym.register(
    id="cdutdog",
    entry_point=f"{__name__}.env:CdutDogEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:CdutDogEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.ppo_cfg:CdutDogPPOCfg",
    },
)
