"""Editable RCDog PPO and actor/critic settings.

These retain JEPLO's existing optimizer and network defaults.  The CTS runner
constructs its teacher/student policy using these settings; this file does not
switch the task back to a plain, proprioceptive PPO policy.
"""

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import (
    RslRlOnPolicyRunnerCfg,
    RslRlPpoActorCriticCfg,
    RslRlPpoAlgorithmCfg,
)


@configclass
class RCDogCTSAlgorithmCfg(RslRlPpoAlgorithmCfg):
    """JEPLO concurrent teacher/student parameters alongside PPO."""

    student_env_ratio: float = 0.25
    warmup_iters: tuple[int, int] = (0, 0)
    student_encoder_learning_rate: float = 2.0e-4
    student_encoder_loss_coef: float = 1.0


@configclass
class RCDogJepaCfg:
    """Sensor update and optimization; existing feature dimensions stay unchanged."""
    update_interval: int = 5  # five 50 Hz control steps = 10 Hz
    num_learning_epochs: int = 5
    num_mini_batches: int = 2
    learning_rate: float = 5.0e-4
    max_grad_norm: float = 10.0
    sigreg_coefficient: float = 0.1


@configclass
class RCDogLocoPPOCfg(RslRlOnPolicyRunnerCfg):
    seed = 42
    device = "cuda:0"
    num_steps_per_env = 24
    max_iterations = 10000
    stage_iterations: int | None = None
    save_interval = 500
    experiment_name = "rcdog_loco"
    logger = "wandb"  # JEPLO CTS logger; the RCDog launcher runs it offline.
    wandb_project = "rcdog_loco"
    run_name = ""
    stone_eval_interval: int = 0
    stone_eval_episodes: int = 32
    stone_eval_speed: float = 0.35
    stone_eval_control: str = "body_forward"
    stone_eval_branches: tuple[str, ...] = ("student", "teacher")
    empirical_normalization = False
    resume = False
    load_run = ".*"
    load_checkpoint = "model_.*.pt"
    jepa: RCDogJepaCfg = RCDogJepaCfg()

    policy = RslRlPpoActorCriticCfg(
        init_noise_std=1.0,
        noise_std_type="scalar",
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
    )
    algorithm = RCDogCTSAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=10,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        normalize_advantage_per_mini_batch=False,
        student_env_ratio=0.25,
        warmup_iters=(0, 0),
        student_encoder_learning_rate=2.0e-4,
        student_encoder_loss_coef=1.0,
    )
