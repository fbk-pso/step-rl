from tamerlite.core import use_rustamer



if use_rustamer:
    from rustamer4rl import Heuristic, CoreStateEncoder
    import tamerlite4rl.core.rl_heuristics as rl_heuristics

    def _build_hrl(h, state_encoder, encoding, sym_h, cache_value_in_state):

        if encoding == "floatvec":
            return Heuristic.hrl(
                h.name,
                state_encoder._general_state_encoder._cse,
                state_encoder._goals_vec,
                state_encoder._constants_vec,
                h.eval_state_vecs,
                sym_h,
                cache_value_in_state,
            )
        return Heuristic.hrl(
            h.name,
            state_encoder._general_state_encoder._cse,
            [],
            [],
            h.eval_state_vecs,
            sym_h,
            cache_value_in_state,
            state_encoder.encode,
        )


    def RLRank(
        state_encoder, model_instance, residual, sym_h, cache_value_in_state
    ):
        h = rl_heuristics.RLRank(
            state_encoder, model_instance, residual, sym_h, cache_value_in_state
        )
        return _build_hrl(h, state_encoder, "floatvec", sym_h, cache_value_in_state)

    def RLHeuristic(
        state_encoder, model_instance, residual, sym_h, cache_value_in_state
    ):
        h = rl_heuristics.RLHeuristic(
            state_encoder, model_instance, residual, sym_h, cache_value_in_state
        )
        return _build_hrl(h, state_encoder, "floatvec", sym_h, cache_value_in_state)

else:
    from tamerlite4rl.core.rl_heuristics import RLRank, RLHeuristic
    from tamerlite4rl.core.core_state_encoder import CoreStateEncoder
