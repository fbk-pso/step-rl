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
        "netclass", os.path.join(dir_path, "maskable_actor_critic_policy.py")
    )
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    assert module is not None
    sys.modules["netclass"] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)

    model_info = torch.load(os.path.join(dir_path, "model.pt"), weights_only=False)

    netclass = module.MaskableActorCriticPolicy
    extractorclass = module.CustomExtractor

    extractor = extractorclass(model_info["extractor_parameters"])
    model_info["parameters"]["features_extractor_instance"] = extractor

    model = netclass(**model_info["parameters"])
    model.load_state_dict(model_info["state_dict"])

    reader = up.io.anml_reader.ANMLReader(env=env)
    domain = reader.parse_problem_string(model_info["ANMLdomain"])

    extras = SimpleNamespace()
    extras.residual = False
    extras.heuristic = None
    extras.encoding = "floatvec"
    model.gamma = model_info["gamma"]

    return model, domain, extras
