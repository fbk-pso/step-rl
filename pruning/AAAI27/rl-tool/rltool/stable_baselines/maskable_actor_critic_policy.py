from typing import Optional, Tuple, cast, Any
import numpy as np
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.distributions import CategoricalDistribution
from stable_baselines3.common.type_aliases import PyTorchObs, Schedule
from gymnasium.spaces import Discrete
from gymnasium import spaces
import torch as th
from torch import nn
import math
import warnings
from stable_baselines3.common.torch_layers import (
    BaseFeaturesExtractor,
)
from stable_baselines3.common.distributions import make_proba_distribution
from gymnasium.spaces import Dict, Box
import collections
from unified_planning.io import ANMLWriter
import tempfile
import os
import zipfile
from pathlib import Path


class MaskableActorCriticPolicy(ActorCriticPolicy):
    def __init__(
        self,
        observation_space: spaces.Space,
        action_space: spaces.Space,
        lr_schedule: Schedule,
        net_arch: list[int] | dict[str, list[int]] | None = None,
        activation_fn: type[nn.Module] = nn.Tanh,
        ortho_init: bool = True,
        use_sde: bool = False,
        log_std_init: float = 0.0,
        full_std: bool = True,
        use_expln: bool = False,
        squash_output: bool = False,
        features_extractor_instance=None,
        share_features_extractor: bool = True,
        normalize_images: bool = True,
        optimizer_class: type[th.optim.Optimizer] = th.optim.Adam,
        optimizer_kwargs: dict[str, Any] | None = None,
    ):
        if optimizer_kwargs is None:
            optimizer_kwargs = {}
            # Small values to avoid NaN in Adam optimizer
            if optimizer_class == th.optim.Adam:
                optimizer_kwargs["eps"] = 1e-5

        if features_extractor_instance is None:
            raise ValueError("parameter features_extractor_instance can't be None")

        nn.Module.__init__(self)

        self.observation_space = observation_space
        self.action_space = action_space
        self.features_extractor = features_extractor_instance
        self.normalize_images = normalize_images

        self.optimizer_class = optimizer_class
        self.optimizer_kwargs = optimizer_kwargs

        if (
            isinstance(net_arch, list)
            and len(net_arch) > 0
            and isinstance(net_arch[0], dict)
        ):
            warnings.warn(
                (
                    "As shared layers in the mlp_extractor are removed since SB3 v1.8.0, "
                    "you should now pass directly a dictionary and not a list "
                    "(net_arch=dict(pi=..., vf=...) instead of net_arch=[dict(pi=..., vf=...)])"
                ),
            )
            net_arch = net_arch[0]

        # Default network architecture, from stable-baselines
        if net_arch is None:
            net_arch = dict(pi=[64, 64], vf=[64, 64])

        self.net_arch = net_arch
        self.activation_fn = activation_fn
        self.ortho_init = ortho_init

        self.share_features_extractor = share_features_extractor
        self.features_dim = self.features_extractor.features_dim
        self.pi_features_extractor = self.features_extractor
        self.vf_features_extractor = self.features_extractor

        self.log_std_init = log_std_init
        dist_kwargs = None

        assert not (
            squash_output and not use_sde
        ), "squash_output=True is only available when using gSDE (use_sde=True)"
        # Keyword arguments for gSDE distribution
        if use_sde:
            dist_kwargs = {
                "full_std": full_std,
                "squash_output": squash_output,
                "use_expln": use_expln,
                "learn_features": False,
            }

        self.use_sde = use_sde
        self.dist_kwargs = dist_kwargs

        # Action distribution
        self.action_dist = make_proba_distribution(
            action_space, use_sde=use_sde, dist_kwargs=dist_kwargs
        )

        self._build(lr_schedule)
        self._deltah_bin: Optional[int] = None
        self._gamma: Optional[float] = None

    def forward(self, obs: PyTorchObs, deterministic: bool = False) -> tuple[th.Tensor, th.Tensor, th.Tensor]:  # type: ignore[override]
        """
        Overrides the forward method to apply action masking.
        """
        if isinstance(obs, dict):
            action_mask_tensor = obs["action_mask"].bool()

            features = self.extract_features(obs)
            latent_pi, latent_vf = self.mlp_extractor(features)

            # Get the raw logits for discrete actions
            assert isinstance(self.action_dist, CategoricalDistribution)
            action_logits = self.action_net(latent_pi)

            # Apply the mask: set log-probabilities of invalid actions to a very small number
            # (effectively -infinity after softmax)
            masked_logits = action_logits.masked_fill(~action_mask_tensor, -1e18)

            # Set the logits of the distribution to the masked logits
            self.action_dist.proba_distribution(action_logits=masked_logits)

            # Get actions and log_prob from the masked distribution
            action = (
                self.action_dist.sample()
                if not deterministic
                else self.action_dist.mode()
            )
            log_prob = self.action_dist.log_prob(action)

            # Get value estimate from the critic network
            value = self.value_net(latent_vf)

            return action, value, log_prob
        else:
            return super().forward(obs, deterministic)

    def predict(  # type: ignore[override]
        self,
        obs: dict[str, np.ndarray] | np.ndarray,
        state: Optional[Tuple[np.ndarray, ...]] = None,
        episode_start: Optional[np.ndarray] = None,
        deterministic: bool = True,
        action_masks: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, Optional[Tuple[np.ndarray, ...]]]:
        """
        Overrides the predict method to incorporate action masking.


        :param obs: The observation from the environment.
        :param state: The last hidden states (for recurrent policies).
        :param episode_start: The last masks (for recurrent policies), indicates episode start.
        :param deterministic: Whether to return deterministic actions.
        :param action_masks: A boolean numpy array indicating valid actions (True for valid).
                             If None, no masking is applied (falls back to default behavior).
        :return: A tuple containing the chosen action(s) and the next states (if recurrent).
        """
        if isinstance(obs, np.ndarray):
            return super().predict(obs, state, episode_start, deterministic)
        else:
            if action_masks is not None:
                obs["action_mask"] = action_masks.astype(np.int8)
            elif "action_mask" not in obs:
                # If no action mask is provided, create a dummy mask (all actions valid)
                obs["action_mask"] = np.ones(
                    int(cast(Discrete, self.action_space).n), dtype=np.int8
                )
            tobs, _ = self.obs_to_tensor(obs)
            with th.no_grad():
                actions, value, log_prob = self.forward(
                    tobs, deterministic=deterministic
                )

            # Convert actions back to numpy and handle potential batching (if obs was batched)
            actions = actions.cpu().numpy()  # type: ignore
            return actions, state  # type: ignore

    def get_value(
        self,
        obs: dict[str, np.ndarray] | np.ndarray,
        state: Optional[Tuple[np.ndarray, ...]] = None,
        episode_start: Optional[np.ndarray] = None,
        deterministic: bool = True,
        action_masks: Optional[np.ndarray] = None,
    ):
        if isinstance(obs, th.Tensor):
            obs = obs.tolist()
        if isinstance(obs, list):
            new_obs = {}
            i_now = 0
            for key in ["fluents", "actions", "constants", "goals", "tn"]:
                if key in self.observation_space.spaces.keys():
                    new_obs[key] = obs[
                        int(i_now) : int(
                            i_now + self.observation_space.spaces[key].shape[0]
                        )
                    ]
                    i_now = i_now + self.observation_space[key].shape[0]

            obs = new_obs

        if isinstance(obs, np.ndarray):
            return super().predict(obs, state, episode_start, deterministic)
        else:
            assert isinstance(obs, dict)
            if action_masks is not None:
                obs["action_mask"] = action_masks.astype(np.int8)
            elif "action_mask" not in obs:
                # If no action mask is provided, create a dummy mask (all actions valid)
                obs["action_mask"] = np.ones(
                    int(cast(Discrete, self.action_space).n), dtype=np.int8
                )
            tobs, _ = self.obs_to_tensor(obs)
            with th.no_grad():
                # Call the overridden forward method that handles masking
                actions, value, log_prob = self.forward(
                    tobs, deterministic=deterministic
                )
            return value

    def get_heuristic(self, obss, h_list=None):
        res = []
        assert self._deltah_bin is not None
        assert self._gamma is not None
        for obs in obss:
            v = float(self.get_value(obs)[0])
            if v == 0:
                res.append(float(self._deltah_bin))
            elif v < 0:
                res.append(
                    float(
                        (2 * self._deltah_bin)
                        - min(self._deltah_bin, (math.log(min(1, -v), self._gamma)))
                    )
                )
            else:
                res.append(
                    float(min(self._deltah_bin, (math.log(min(1, v), self._gamma) + 1)))
                )
        return res

    def get_rank(self, obss, h_list=None):
        res = []
        for obs in obss:
            v = float(self.get_value(obs)[0])
            res.append(-v + 3.0)
        return res

    def zipsave(self, path):
        datadict: dict[str, Any] = {}
        aw = ANMLWriter(self._domain)
        anml_domain = aw.get_problem()
        datadict["ANMLdomain"] = anml_domain
        datadict["state_dict"] = self.state_dict()
        datadict["parameters"] = self._get_constructor_parameters()
        datadict["extractor_parameters"] = self.observation_space
        datadict["gamma"] = self._gamma

        with tempfile.TemporaryDirectory() as tmp_dir:
            extrasfile = os.path.join(tmp_dir, "model.pt")
            th.save(datadict, extrasfile)
            netfile = os.path.join(
                os.path.dirname(__file__), "maskable_actor_critic_policy.py"
            )
            creatorfile = os.path.join(os.path.dirname(__file__), "modelcreator.py")
            Path(path).mkdir(parents=True, exist_ok=True)
            modelzip = os.path.join(path, "model.zip")
            with zipfile.ZipFile(
                modelzip, mode="w", compression=zipfile.ZIP_DEFLATED
            ) as zf:
                zf.write(extrasfile, arcname="model.pt")
                zf.write(netfile, arcname="maskable_actor_critic_policy.py")
                zf.write(creatorfile, arcname="modelcreator.py")

    def _get_constructor_parameters(self) -> dict[str, Any]:
        data = {}

        data.update(
            dict(
                observation_space=self.observation_space,
                action_space=self.action_space,
                normalize_images=self.normalize_images,
            )
        )

        default_none_kwargs = self.dist_kwargs or collections.defaultdict(lambda: None)  # type: ignore[arg-type, return-value]

        data.update(
            dict(
                net_arch=self.net_arch,
                activation_fn=self.activation_fn,
                use_sde=self.use_sde,
                log_std_init=self.log_std_init,
                squash_output=default_none_kwargs["squash_output"],
                full_std=default_none_kwargs["full_std"],
                use_expln=default_none_kwargs["use_expln"],
                lr_schedule=self._dummy_schedule,  # dummy lr schedule, not needed for loading policy alone
                ortho_init=self.ortho_init,
                optimizer_class=self.optimizer_class,
                optimizer_kwargs=self.optimizer_kwargs,
                features_extractor_instance="placeholder",  # cannot be serialized straight away
            )
        )
        return data

    @property
    def deltah_bin(self):
        return self._deltah_bin

    @deltah_bin.setter
    def deltah_bin(self, new_deltah_bin: int):
        self._deltah_bin = new_deltah_bin

    @property
    def gamma(self):
        return self._gamma

    @gamma.setter
    def gamma(self, new_gamma: int):
        self._gamma = new_gamma


class CustomExtractor(BaseFeaturesExtractor):
    def __init__(self, observation_space: Dict):
        features_dim = 0
        self.observation_keys = list(
            k for k in observation_space.keys() if k != "action_mask"
        )  # Exclude action_mask
        features_dim = sum(
            cast(Box, observation_space[k]).shape[0] for k in self.observation_keys
        )
        super().__init__(observation_space=observation_space, features_dim=features_dim)

    def forward(self, observations: PyTorchObs) -> th.Tensor:
        if isinstance(observations, dict):
            l = [observations[x] for x in self.observation_keys]
            return th.cat(l, dim=1)
        else:
            return observations
