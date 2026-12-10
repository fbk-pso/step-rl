import torch
import torch.nn.functional as F
import math


class Net(torch.nn.Module):
    def __init__(self, state_geometry, config):
        super(Net, self).__init__()

        self._config = config

        self._residual = config.residual
        self._reward_signal = config.reward_signal
        self._deltah_cnt = config.deltah_cnt
        if hasattr(config, "deltah_bin"):
            self._deltah_bin = config.deltah_bin
        else:
            self._deltah_bin = None
        self._gamma = config.gamma

        self.state_geometry = state_geometry
        self.new_state_geometry = []
        self.final_activation = self.get_final_activation()

        self.inputs = []
        c = 0
        first_layer_size_per_input = config.layer_size
        second_layer_size = config.layer_size

        num_layers = getattr(config, "num_layers", 2)
        if num_layers < 1:
            raise ValueError("num_layers must be at least 1")

        if state_geometry.num_fluents > 0:
            self.dense_begin_fluents = torch.nn.Linear(
                state_geometry.num_fluents, first_layer_size_per_input
            )
            self.inputs.append(self.dense_begin_fluents)
            self.new_state_geometry.append(state_geometry.num_fluents)
            c += 1

        if state_geometry.num_actions > 0:
            self.dense_begin_actions = torch.nn.Linear(
                state_geometry.num_actions, first_layer_size_per_input
            )
            self.inputs.append(self.dense_begin_actions)
            self.new_state_geometry.append(state_geometry.num_actions)
            c += 1

        if state_geometry.num_constants > 0:
            self.dense_begin_constants = torch.nn.Linear(
                state_geometry.num_constants, first_layer_size_per_input
            )
            self.inputs.append(self.dense_begin_constants)
            self.new_state_geometry.append(state_geometry.num_constants)
            c += 1

        if state_geometry.num_goals > 0:
            self.dense_begin_goals = torch.nn.Linear(
                state_geometry.num_goals, first_layer_size_per_input
            )
            self.inputs.append(self.dense_begin_goals)
            self.new_state_geometry.append(state_geometry.num_goals)
            c += 1

        if state_geometry.tn_size > 0:
            self.dense_begin_tn = torch.nn.Linear(
                state_geometry.tn_size, first_layer_size_per_input
            )
            self.inputs.append(self.dense_begin_tn)
            self.new_state_geometry.append(state_geometry.tn_size)
            c += 1

        concatenated_size = first_layer_size_per_input * c
        if num_layers > 1:
            self.dense_queue = torch.nn.Linear(concatenated_size, second_layer_size)
            self.hidden_layers = torch.nn.ModuleList(
                torch.nn.Linear(second_layer_size, second_layer_size)
                for _ in range(num_layers - 2)
            )
            final_input_size = second_layer_size
        else:
            self.hidden_layers = torch.nn.ModuleList()
            final_input_size = concatenated_size
        self.dense_final = torch.nn.Linear(final_input_size, 1)

    def load_state_dict(self, state_dict, strict=True, assign=False):
        return super().load_state_dict(state_dict, strict, assign)

    def get_final_activation(self):
        if self._reward_signal == "bin":
            if self._residual:
                # output is between -2 and +1
                activation = lambda x: F.softsign(x) * 3 / 2 - 0.5
            else:
                # output is between -1 and +1
                activation = F.softsign
        else:
            if self._residual:
                # output is between -3*delta_h and +delta_h
                activation = lambda x: ((F.softsign(x) * 2) - 1) * self._deltah_cnt
            else:
                # output is between -3*delta_h and 0
                activation = lambda x: (F.softsign(x) - 1) * self._deltah_cnt / 2 * 3
        return activation

    def compute_parameterized_part(self, x) -> torch.Tensor:
        # Two call sites with different input shapes:
        #   - planning side passes a single concatenated (B, D) tensor,
        #     so split it back into per-head sub-tensors here;
        #   - learning side passes the per-head list already prepared
        #     by the FloatVecAdapter.
        if isinstance(x, torch.Tensor):
            xs = list(torch.split(x, self.new_state_geometry, dim=1))
        else:
            xs = x
        for i, l in enumerate(self.inputs):
            xs[i] = F.relu(l(xs[i]))
        x = torch.cat(xs, dim=1)
        if hasattr(self, "dense_queue"):
            x = F.relu(self.dense_queue(x))
            for layer in self.hidden_layers:
                x = F.relu(layer(x))
        x = self.dense_final(x)
        x = self.final_activation(x)
        return x

    def forward(self, x, h_list=None) -> torch.Tensor:
        """
        Compute the value function by doing the neural network forward and combining with the symbolic part in case of residual learning.

        :param x: torch tensor or numpy array of encoded states
        :param h: python list of symbolic heuristic computed in the states, same dimension as x
        """
        nn_output = self.compute_parameterized_part(x)
        if self._residual:
            if self._reward_signal == "cnt":
                phi_list = [
                    -h if h is not None else -2 * self._deltah_cnt for h in h_list
                ]
            else:
                phi_list = [
                    self._gamma ** (h - 1) if h is not None else -1 for h in h_list
                ]

            phi_tensor = torch.tensor(phi_list).unsqueeze(1)

            v = phi_tensor + nn_output
        else:
            v = nn_output
        return v

    def get_heuristic(self, x, h_list=None):
        """
        Same signature as forward() but returns a heuristic value instead of the value function.
        """
        vs = self(x, h_list).detach()  # calls forward
        res = []
        for v in vs:
            v = float(v[0])
            if self._reward_signal == "bin":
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
                        float(
                            min(
                                self._deltah_bin, (math.log(min(1, v), self._gamma) + 1)
                            )
                        )
                    )
            else:
                res.append(max(0.000001, -v))
        return res

    def get_rank(self, x, h_list=None):
        """
        Same signature as forward() but returns a rank instead of the value function.
        """
        vs = self(x, h_list).detach()  # calls forward
        res = []
        for v in vs:
            v = float(v[0])
            if self._residual and self._reward_signal == "cnt":
                v -= 3 * self._deltah_cnt
            res.append(-v + 3.0)
        return res

    @property
    def deltah_bin(self):
        return self._deltah_bin

    @deltah_bin.setter
    def deltah_bin(self, new_deltah_bin: int):
        self._deltah_bin = new_deltah_bin
