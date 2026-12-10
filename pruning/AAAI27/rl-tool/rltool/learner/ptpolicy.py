import os
import math

from typing import Optional, Any, Dict

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import torch

from unified_planning.io.anml_writer import ANMLWriter

from rltool.encoding import get_spec
from rltool.encoding.registry import EncodingSpec

import zipfile
import tempfile


class Policy:
    """Unified value-function policy parameterised by an EncodingSpec.

    The encoding plugin owns three things:
      * ``network_cls`` — the matching torch module
      * ``adapter``     — IR -> batched-tensor conversion
      * ``obs_handler`` — gym obs dict -> IR

    The policy itself is encoding-agnostic. It composes ``obs_handler``
    and ``adapter`` to turn lists of obs dicts into the input the
    network expects for forward/backward.
    """

    def __init__(
        self,
        state_geometry,
        config,
        domain,
        spec: Optional[EncodingSpec] = None,
    ):
        if spec is None:
            spec = get_spec(getattr(config, "encoding", "floatvec"))
        self._spec = spec
        self._state_geometry = state_geometry
        self._model = spec.network_cls(state_geometry, config)
        self._criterion = torch.nn.MSELoss()
        self._optimizer = torch.optim.Adam(
            self._model.parameters(), lr=config.learning_rate
        )
        self._train_device = torch.device("cpu")
        self._learning_heuristic = config.learning_heuristic
        self._domain = domain

    def predict_one(self, single_input, h: Optional[Any]):
        return self.predict_batch([single_input], None if h is None else [h])[0]

    def predict_batch(self, input_batch, h_list) -> torch.Tensor:
        """
        Predict values for a batch of obs dicts.

        :param input_batch: encoded states (type depends on encoding)
        :param h_list: python list of the symbolic heuristic computed in the states of input_batch
        :returns: torch tensor of the value function computed in the states
        """
        model_input = self._prepare_input(input_batch)
        with torch.no_grad():
            return self._model(model_input, h_list).detach()

    def train_batch(self, input_batch, input_h, output_batch):
        """
        One SGD (stochastic gradient descent) step on a batch of obs dicts and target values.

        :param input_batch: encoded states (type depends on encoding)
        :param input_h: python list of the symbolic heuristic computed in current states
        :param output_batch: numpy array with the targets for the value function update
        """
        self._optimizer.zero_grad()
        model_input = self._prepare_input(input_batch)
        pred_output = self._model(model_input, input_h).to(self._train_device)
        loss = self._criterion(
            pred_output,
            torch.from_numpy(output_batch).float().to(self._train_device),
        )
        loss.backward()
        self._optimizer.step()

    def save(self, path):
        from tamerlite4rl.planning_registry import get_spec as get_planning_spec

        datadict: Dict[str, Any] = {}
        datadict["learning_heuristic"] = self._learning_heuristic
        aw = ANMLWriter(self._domain)
        anml_domain = aw.get_problem()
        datadict["ANMLdomain"] = anml_domain
        datadict["config"] = self._model._config
        datadict["state_dict"] = self._model.state_dict()
        datadict["state_geometry"] = self._state_geometry

        pspec = get_planning_spec(self._spec.name)
        extras = pspec.bundle_artifacts(self) if pspec.bundle_artifacts else {}

        with tempfile.TemporaryDirectory() as tmp_dir:
            modelfile = os.path.join(tmp_dir, "model.pt")
            torch.save(datadict, modelfile)
            netfile = os.path.join(os.path.dirname(__file__), "net.py")
            creatorfile = os.path.join(os.path.dirname(__file__), "modelcreator.py")
            modelzip = os.path.join(path, "model.zip")
            with zipfile.ZipFile(
                modelzip, mode="w", compression=zipfile.ZIP_DEFLATED
            ) as zf:
                zf.write(modelfile, arcname="model.pt")
                zf.write(netfile, arcname="net.py")
                zf.write(creatorfile, arcname="modelcreator.py")
                for arcname, src in extras.items():
                    if isinstance(src, (bytes, bytearray)):
                        zf.writestr(arcname, bytes(src))
                    else:
                        zf.write(src, arcname=arcname)

    def _prepare_input(self, input_batch):
        irs = [self._spec.obs_handler.obs_to_ir(item) for item in input_batch]
        return self._spec.adapter.to_batch(irs)
