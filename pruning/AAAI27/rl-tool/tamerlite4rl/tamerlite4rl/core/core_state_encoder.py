from typing import Tuple, Dict, List
from collections import defaultdict

from tamerlite.core.search_space import State


class CoreStateEncoder:
    def __init__(
        self,
        num_actions: int,
        tn_size: int,
        fluents: List[Tuple[str, bool, Tuple[float, float]]],
        actions_pos: Dict[int, int],
        tn_actions_pos: Dict[int, int],
        objects: Dict[str, float],
        events_count: Dict[int, int],
    ) -> None:
        self._num_actions = num_actions
        self._tn_size = tn_size
        self._fluents = fluents
        self._actions_pos = actions_pos
        self._tn_actions_pos = tn_actions_pos
        self._objects = objects
        self._events_count = events_count

    def get_tn_action_pos(self, action_id: int) -> int:
        return self._tn_actions_pos[action_id]

    def get_fluents_as_vector(self, state: State) -> List[float]:
        res = []
        for sfe, is_bool, (lb, ub) in self._fluents:
            v = state.get_value(sfe)
            if isinstance(v, str):
                v = self._objects[v]
            elif is_bool:
                v = 1.0 if v else 0.0
            else:
                if lb is None or ub is None:
                    v = float(v)
                else:
                    v = (float(v) - lb) / (ub - lb)
            res.append(v)
        return res

    def get_running_actions_as_vector(self, state: State) -> List[float]:
        actions = [0.0 for _ in range(self._num_actions)]
        # Project state.todo to an idx-keyed view to avoid depending on the
        # Action class identity (which can drift across importlib.reload).
        todo_by_idx = {a.idx: v for a, v in state.todo.items()}
        for a_idx, i in self._actions_pos.items():
            x, _ = todo_by_idx.get(a_idx, (0, 0))
            if x > 0:
                v = self._events_count[a_idx] - x
            else:
                v = 0
            actions[i] = float(v)
        return actions

    def get_tn_as_vector(self, state: State, search_space) -> List[float]:
        if state.temporal_network is None:
            return []
        sol = state.temporal_network.distances
        last = -sol[state.path[-1]] if len(state.path) > 0 else -1
        m = {}
        se = defaultdict(int)
        ee = defaultdict(int)
        sa = {}
        for e, t in state.temporal_network.distances.items():
            if -t > last:
                continue
            if not isinstance(e[1], bool):
                ev = (e[0], e[1])
                v = m.get(ev, None)
                if v is None or -t > v:
                    m[ev] = -t
            else:
                oe = (e[0], not e[1], e[2])
                if state.temporal_network.distances[oe] == t:
                    if e[1]:
                        se[-t] += 0
                        ee[-t] += 0
                        sa.setdefault(-t, []).append(e[0])
                elif e[1]:
                    se[-t] += 1
                    sa.setdefault(-t, []).append(e[0])
                else:
                    se[-t] += 0
                    ee[-t] += 1
        t_safe = 0
        c = 0
        actions = []
        for t, nsa in sorted(se.items()):
            if t == last:
                actions.extend(sa.get(t, []))
                break
            nea = ee[t]
            c -= nea
            if c == 0:
                t_safe = t
                actions = []
            c += nsa
            actions.extend(sa.get(t, []))

        # In the events dict built by tamerlite.Encoder, the invariants
        # `Event.action == <key action>` and `Event.pos == <list index>`
        # always hold (see tamerlite/encoder.py::_build_events), so the
        # per-event lookup key `(e.action, e.pos)` is equivalent to
        # `(a, i)`. That lets us iterate over event positions without
        # holding onto the full events dict — only the per-action count.

        tn = [0.0 for _ in range(self._tn_size)]
        for a in actions:
            n = self._events_count[a.idx]
            p = self._tn_actions_pos[a.idx]
            for i in range(n):
                v = m.get((a, i), None)
                if v is None or v - t_safe <= 0:
                    continue
                tn[p + i] = float(v - t_safe + 1)
        return tn
