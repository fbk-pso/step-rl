import torch
from tamerlite.core.heuristics import Heuristic

class RLHeuristicBase(Heuristic):
    def __init__(
        self,
        state_encoder,
        model_instance,
        residual,
        sym_h,
        cache_value_in_state: bool = False,
    ):
        super().__init__(cache_value_in_state)
        from tamerlite4rl.encoding.adapters import (
            FloatVecAdapter,
        )

        self._state_encoder = state_encoder

        self._model = model_instance

        _adapter_cls = {}
        encoding = getattr(model_instance, "encoding", None)
        self._adapter = _adapter_cls.get(encoding, FloatVecAdapter)()
        self._residual = residual

        self._model.eval()
        self._sym_h = sym_h

    def _eval(self, state, ss):
        if ss.goal_reached(state):
            return 0
        state_ir = self._state_encoder.encode(state)
        if self._residual:
            sym_h = self._sym_h.eval(state, ss)
            if sym_h is None:
                return None
        else:
            sym_h = -1
        return self.eval_state_vec(state_ir, sym_h)

    def eval_state_vec(self, state_vec, sym_h):
        return self.eval_state_vecs([state_vec], [sym_h])[0]

    def eval_state_vecs(self, states_vectors, sym_hs):
        raise NotImplementedError("This method should be overridden by subclasses.")

    def eval_gen(self, states_generator, ss):
        cached = []
        states_to_eval = []
        vectors_to_eval = []
        sym_heuristics_to_eval = []
        for i, state in enumerate(states_generator):
            h = state.heuristic_cache.get(self.name, -1)
            if h == -1:
                if self._residual:
                    sym_h = self._sym_h.eval(state, ss)
                    if sym_h is None:
                        cached.append((i, state, None))
                        continue
                else:
                    sym_h = -1

                if ss.goal_reached(state):
                    cached.append((i, state, 0))
                else:
                    states_to_eval.append((i, state))
                    vectors_to_eval.append(self._state_encoder.encode(state))
                    sym_heuristics_to_eval.append(sym_h)
            else:
                cached.append((i, state, h))

        cached_idx = 0
        if len(states_to_eval) > 0:
            rs = self.eval_state_vecs(vectors_to_eval, sym_heuristics_to_eval)
            for (i, s), res in zip(states_to_eval, rs, strict=True):
                # Yield cached states (if any) with index < i
                while cached_idx < len(cached) and cached[cached_idx][0] < i:
                    yield cached[cached_idx][1], cached[cached_idx][2]
                    cached_idx += 1

                # Yield current state
                yield s, res

        # Yield remaining cached states (if any)
        while cached_idx < len(cached):
            yield cached[cached_idx][1], cached[cached_idx][2]
            cached_idx += 1


class RLRank(RLHeuristicBase):
    @property
    def name(self):
        return "rlrank"

    def eval_state_vecs(self, states_vectors, sym_hs):
        if len(states_vectors) == 0:
            return []
        return self._model.get_rank(self._adapter.to_batch(states_vectors), sym_hs)


class RLHeuristic(RLHeuristicBase):
    @property
    def name(self):
        return "rlh"

    def eval_state_vecs(self, states_vectors, sym_hs):
        if len(states_vectors) == 0:
            return []
        return self._model.get_heuristic(self._adapter.to_batch(states_vectors), sym_hs)
