import torch
import unified_planning
from unified_planning import Environment
from unified_planning.model import AbstractProblem
from typing import Optional, Tuple, Dict


class NetBase:
    @property
    def deltah_bin(self):
        raise NotImplementedError

    @deltah_bin.setter
    def deltah_bin(self, new_deltah_bin: int):
        raise NotImplementedError

    def get_heuristic(self, x, h_list=None):
        raise NotImplementedError

    def get_rank(self, x, h_list=None):
        raise NotImplementedError

    def eval(self):
        # NOTE this should be the base torch.nn eval function if your class extends that, equivalent or just pass otherwise
        raise NotImplementedError


def get_model(
    env: Optional[Environment] = None,
) -> Tuple[NetBase, AbstractProblem, Dict]:
    raise NotImplementedError
