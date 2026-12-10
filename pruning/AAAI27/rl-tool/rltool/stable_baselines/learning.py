import os

from rltool.stable_baselines.maskable_actor_critic_policy import CustomExtractor
from rltool.tamerlite_gym_environment import TamerliteGymEnvironment
from rltool.stable_baselines.maskable_actor_critic_policy import (
    MaskableActorCriticPolicy,
)
from rltool.configuration import Config

import stable_baselines3 as sb
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.vec_env import SubprocVecEnv

import warnings


def do_sb_learning(config, log_fname, out_dir):

    if config.reward_signal != "bin":
        raise ValueError(
            'reward signal must be set to "bin" when using stable baselines'
        )
    if config.residual != False:
        raise ValueError("residual must be false when using stable baselines")

    unnecessary_fields = [
        "min_epsilon",
        "max_epsilon",
        "layer_size",
        "bootstrap_trunc",
        "batch_size",
        "memory_size",
        "dump_traces",
    ]

    for u_f in unnecessary_fields:
        if hasattr(config, u_f):
            warnings.warn(
                f"{u_f} specified in config but not used by stable baselines learning algorithm"
            )

    if config.problem_filter:
        with open(config.problem_filter) as f:
            problems = [int(l.strip()) for l in f.readlines()]
    else:
        problems = None

    class MakeEnvs:
        def __init__(self, config, problems):
            self.config = config
            self.problems = problems

        def __call__(self):
            return TamerliteGymEnvironment(self.config)

    n_processes = 1
    if n_processes > 1:
        env = SubprocVecEnv(
            [MakeEnvs(config=config, problems=problems) for _ in range(n_processes)]
        )
    else:
        env = MakeEnvs(config=config, problems=problems)()
    assert isinstance(env, TamerliteGymEnvironment)

    features_extractor_instance = CustomExtractor(env.observation_space)

    model = sb.A2C(
        policy=MaskableActorCriticPolicy,
        policy_kwargs={"features_extractor_instance": features_extractor_instance},
        env=env,
        verbose=1,
        tensorboard_log="./test_tensorboard/",
        gamma=float(config.gamma),
        learning_rate=float(config.learning_rate),
    )
    model.learn(total_timesteps=(config.max_episodes * config.max_step))

    model.policy._domain = env.full_problem
    model.policy.gamma = config.gamma
    model.policy.zipsave(
        os.path.join(
            out_dir, "models", "model_" + str(config.max_episodes * config.max_step)
        )
    )
