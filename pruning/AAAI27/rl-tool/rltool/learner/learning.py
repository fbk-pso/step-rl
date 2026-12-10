import math
import random
import numpy as np
from collections import deque
from rltool.utils import get_lower_hard, Memory
from rltool.learner.ptpolicy import Policy
from gymnasium import Env
from typing import List, Tuple, Dict, Optional
import torch
import warnings


class Learner:
    def __init__(self, policy, gym, pos_memory, neg_memory, config):
        self._policy: Policy = policy
        self._pos_memory = pos_memory
        self._neg_memory = neg_memory
        if config.reward_signal == "cnt":
            self._gamma = 1
        else:
            self._gamma = config.gamma
            if config.reward_signal == "bin" and self._gamma == 1:
                warnings.warn(
                    "gamma value is supposed to be <1 with bin reward signal, but is set to 1"
                )

        self._max_eps = config.max_epsilon
        self._min_eps = config.min_epsilon
        self._batch_size = config.batch_size
        self._deltah_cnt = config.deltah_cnt
        self._reward_signal = config.reward_signal
        self._bootstrap_trunc = config.bootstrap_trunc
        self._residual = config.residual
        self._cumulator: deque = deque(maxlen=100)
        self._episodes = 0
        self._kdecay = math.log(self._min_eps / self._max_eps) / config.max_episodes
        self.eps = self._max_eps
        self.last_reward = None
        assert isinstance(gym, Env)
        self._gym = gym
        if hasattr(self._gym, "n_problems"):
            n_problems = self._gym.n_problems
        else:
            n_problems = 1
        self.last_episodes: deque = deque(maxlen=max(n_problems, 100))

    def _update_epsilon(self):
        self.eps = self._max_eps * math.exp(self._kdecay * self._episodes)

    def run(self) -> Tuple[bool, List[str]]:
        """
        Do an episode of reinforcement learning on a given problem instance.
        The training step is done at the end of the episode.
        The episode terminates when a goal is reached, or a dead end is reached;
        it is truncated when the maximum number of steps has elapsed.

        :returns: True if the goal was reached in the episode
        """

        vstate, extras = self._gym.reset()
        h = extras["h"]

        tot_reward = 0.0
        goal_reached = False
        num_steps = 0
        trace = []
        actions_trace = []

        self._episodes += 1
        self._update_epsilon()

        next_steps = extras["transitions"]

        while True:
            num_steps += 1
            action = self.choose_action(next_steps)
            to_store = []
            actions_trace.append(action)
            for (
                next_pstate,
                reward,
                terminated,
                truncated,
                next_h,
            ) in next_steps.values():
                if terminated:
                    to_store.append((terminated, truncated, reward, None, None))
                elif truncated:
                    to_store.append((terminated, truncated, reward, None, next_h))
                else:
                    to_store.append(
                        (terminated, truncated, reward, next_pstate, next_h)
                    )
            trace.append((vstate, h, to_store))

            vstate, reward, terminated, truncated, extras = self._gym.step(
                action=action
            )

            h = extras["h"]
            tot_reward += float(reward)
            next_steps = extras["transitions"]

            # if the game is done, break the loop
            if terminated or truncated:
                goal_reached = extras["goal_reached"]
                if terminated and not goal_reached:
                    actions_trace = actions_trace[:-1]
                break
        if goal_reached:
            self._pos_memory.add_trace(trace)
        else:
            self._neg_memory.add_trace(trace)

        self.replay(self._pos_memory)
        self.replay(self._neg_memory)

        self.last_reward = tot_reward
        self.last_num_steps = num_steps
        self._cumulator.append(tot_reward)
        if goal_reached:
            self.last_episodes.append(1)
        else:
            self.last_episodes.append(0)
        return goal_reached, actions_trace

    def replay(self, memory: Memory):
        """
        Sample a minibatch from the replay memory and train the model on it.
        If the bootstrap parameter is set to 'const', when the episode is truncated the value of the next state is taken to be zero in the binary
        reward schema and -delta_h in the counting reward schema. If the parameter is set to 'sym', the value is set according to the symbolic heuristic.

        :param memory: an object of type rltool.utils.Memory, a sample from memory is a list of tuples whose first element is an encoded state,
                       second element is the heuristic in the state and third element is a list of tuples (reward, next_vstate) where
                       next_vstate is None if the episode is terminated or truncated
        """
        # arrays/tensors shape annotations:
        # N is the size of batch
        # K is the sum of the number of actions (excluded actions for which the next state need not be computed its value) for each state in the batch

        if not memory.empty():
            policy = self._policy
            batch = memory.sample(
                self._batch_size
            )  # batch is a python list of length N
            states = [x[0] for x in batch]
            hs = [x[1] for x in batch]
            next_states = []
            for x in batch:
                for terminated, truncated, _, next_vstate, _ in x[2]:
                    if not terminated and not truncated:
                        next_states.append(next_vstate)

            if self._residual:
                h_list = []
                for x in batch:
                    for terminated, truncated, _, _, next_h in x[2]:
                        if not terminated and not truncated:
                            h_list.append(next_h)
            else:
                h_list = None
            v_ns = policy.predict_batch(next_states, h_list)  # shape (K,1)
            v_ns_iter = iter(v_ns)

            # construct targets y
            y = np.zeros((len(batch), 1))  # shape (N,1)
            for i, (_, _, nexts) in enumerate(batch):
                max_v = None
                for terminated, truncated, reward, _, next_h in nexts:
                    current_v = self.get_action_value(
                        terminated, truncated, reward, v_ns_iter, next_h
                    )
                    if max_v is None or current_v > max_v:
                        max_v = current_v
                y[i] = max_v

            policy.train_batch(states, hs, y)  # compute the loss and backpropagate

    def get_action_value(
        self, terminated: bool, truncated: bool, reward: float, v_ns_iter, next_h
    ) -> float:
        """
        Compute the state-action value function given the reward and the state value function
        :param terminated: terminated
        :param truncated: truncated
        :param reward: reward obtained by applying the action
        :param v_ns_iter: an iterable from which to get the value of the next state
        :param next_h: symbolic heuristic in the next state (can be None if truncated or terminated)
        :returns: the state-action value
        """
        if terminated:
            v_next_state = 0.0
        elif not truncated:
            v_next_state = float(next(v_ns_iter)[0])
        elif self._bootstrap_trunc == "const":
            if self._reward_signal == "bin":
                v_next_state = 0
            else:
                v_next_state = -self._deltah_cnt
        elif self._bootstrap_trunc == "sym":
            if self._reward_signal == "bin":
                v_next_state = self._gamma ** (next_h - 1) if next_h is not None else -1
            else:
                v_next_state = -next_h if next_h is not None else -2 * self._deltah_cnt
        value = reward + self._gamma * v_next_state
        return value

    def choose_action(
        self, res: Dict[str, Tuple[Optional[Dict], float, bool, bool, Optional[float]]]
    ) -> str:
        """
        Select action using an epsilon-greedy policy.
        The behaviour policy with probability 1-epsilon selects the greedy action according to the current model
        and with probability epsilon randomly picks an action among the applicable actions with a probability inversely
        proportional to the heuristic value, excluding actions which bring to a state with h=None (if there are only
        such actions then it takes one at random).

        :param res: the dictionary found in extras["transitions"]
        :returns: the chosen action
        """
        # arrays/tensors shape annotations:
        # N is the number of actions leading to nonterminal and nontruncated states
        use_heuristic = random.random() < self.eps
        histogram = {}
        to_be_predicted = {}
        h_list = []
        for a, (next_pstate, reward, terminated, truncated, h) in res.items():
            if use_heuristic:
                if h is not None:
                    histogram[a] = h
            else:
                if not terminated and not truncated:
                    to_be_predicted[a] = next_pstate
                    h_list.append(h)
        if use_heuristic:
            if len(histogram) == 0:
                action = random.choice(list(res.keys()))
            elif len(histogram) == 1:
                action = list(histogram.keys())[0]
            else:
                action = get_lower_hard(histogram)
        else:
            if len(to_be_predicted) > 0:
                with torch.no_grad():
                    v_ns = self._policy.predict_batch(
                        np.array(list(to_be_predicted.values())), h_list
                    )
                v_ns_iter = iter(v_ns)
            else:
                v_ns_iter = None
            max_v = None
            argmax_v = None
            for a, (next_pstate, reward, terminated, truncated, h) in res.items():
                current_v = self.get_action_value(
                    terminated, truncated, reward, v_ns_iter, h
                )
                if argmax_v is None or max_v is None or current_v > max_v:
                    max_v = current_v
                    argmax_v = a
            assert argmax_v is not None
            action = argmax_v
        return action
