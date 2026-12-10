import os
import importlib
import sys
import torch
import unified_planning as up
from unified_planning.environment import get_environment
from types import SimpleNamespace


def get_model(env=None):
    if env is None:
        env = get_environment()

    dir_path = os.path.dirname(os.path.realpath(__file__))
    spec = importlib.util.spec_from_file_location(
        "netclass", os.path.join(dir_path, "net.py")
    )
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    assert module is not None
    sys.modules["netclass"] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)
    model_info = torch.load(os.path.join(dir_path, "model.pt"), weights_only=False)

    # Pick the matching network class for the encoding. The name is
    # resolved through the tamerlite4rl planning registry so it stays in sync
    # with the encoding plugins used at planning time.
    from tamerlite4rl.planning_registry import get_spec

    encoding = getattr(model_info["config"], "encoding", None) or "floatvec"
    pspec = get_spec(encoding)
    netclass = getattr(module, pspec.net_attr)

    model = netclass(model_info["state_geometry"], model_info["config"])

    model.load_state_dict(model_info["state_dict"])

    reader = up.io.anml_reader.ANMLReader(env=env)
    domain = reader.parse_problem_string(model_info["ANMLdomain"])

    extras = SimpleNamespace()
    extras.residual = model_info["config"].residual
    extras.heuristic = model_info["config"].learning_heuristic
    if hasattr(model_info["config"], "encoding"):
        extras.encoding = model_info["config"].encoding

    return model, domain, extras
