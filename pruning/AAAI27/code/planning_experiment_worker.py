#!/usr/bin/env python3
import argparse
import json
import math
import os
import sys
import time
import types
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent

for candidate in (
    REPO_ROOT / "AALpy",
    REPO_ROOT.parent / "aalpy" / "AALpy",
    REPO_ROOT / "src",
    REPO_ROOT / "src" / "trace_preprocessing",
):
    if candidate.exists() and str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))
if str(REPO_ROOT / "tamerlite") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "tamerlite"))

os.environ.setdefault("DISABLE_RUSTAMER", "1")

try:
    import pydot  # noqa: F401
except ModuleNotFoundError:
    pydot = types.ModuleType("pydot")

    class _PydotStub:
        def __init__(self, *args, **kwargs):
            pass

        def add_node(self, *args, **kwargs):
            pass

        def add_edge(self, *args, **kwargs):
            pass

        def write(self, *args, **kwargs):
            pass

        def to_string(self):
            return ""

    pydot.Dot = _PydotStub
    pydot.Node = _PydotStub
    pydot.Edge = _PydotStub
    sys.modules["pydot"] = pydot

from unified_planning.io import ANMLReader, PDDLReader
from unified_planning.shortcuts import OneshotPlanner, get_environment

from tamerlite import MultiAutomatonPruningModel, SearchParams
from tamerlite.pruning_automata import DfaPruningModel


def _serialize_plan(plan):
    if plan is None:
        return None, None
    if hasattr(plan, "actions"):
        actions = [str(action_instance) for action_instance in plan.actions]
        return actions, "\n".join(actions)
    if hasattr(plan, "timed_actions"):
        actions = [
            {
                "start": str(start),
                "action": str(action_instance),
                "duration": None if duration is None else str(duration),
            }
            for start, action_instance, duration in plan.timed_actions
        ]
        return actions, "\n".join(
            f"{entry['start']}: {entry['action']}"
            + ("" if entry["duration"] is None else f" [{entry['duration']}]")
            for entry in actions
        )
    return None, str(plan)

def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--instance", type=Path, required=True)
    parser.add_argument("--method-label", required=True)
    parser.add_argument("--heuristic", choices=("hadd",), required=True)
    parser.add_argument("--search", default="wastar")
    parser.add_argument("--weight", type=float, default=0.8)
    parser.add_argument("--timeout", type=float, default=None)
    parser.add_argument(
        "--max-len",
        type=float,
        default=None,
        help=(
            "Enable anytime weighted A* and collect plans no longer than this value. "
            "Use 'inf' to accept the first plan length as the subsequent bound."
        ),
    )
    parser.add_argument("--dot-path", type=Path, default=None)
    parser.add_argument("--summary-path", type=Path, default=None)
    parser.add_argument("--automata-root", type=Path, default=None)
    parser.add_argument("--domain-file", type=Path, default=None)
    parser.add_argument(
        "--disable-monitor-on-demand",
        action="store_true",
        help=(
            "For multi-automata pruning only: disable an active monitor after a relevant abstract trace token "
            "has no outgoing transition from its current automaton state."
        ),
    )
    parser.add_argument("--debug-prunes-limit", type=int, default=0)
    parser.add_argument("--debug-prunes-path", type=Path, default=None)
    parser.add_argument("--search-trace-path", type=Path, default=None)
    return parser


def solve_problem(problem, params, timeout: float | None):
    with OneshotPlanner(name="tamerlite", params={"search": params}) as planner:
        return planner.solve(problem, timeout=timeout)


def solve_problem_fast_downward(problem, timeout: float | None):
    with OneshotPlanner(name="fast-downward") as planner:
        return planner.solve(problem, timeout=timeout)


def infer_method_kind(method_label: str) -> str:
    if method_label == "baseline":
        return "baseline"
    if method_label == "baseline_fd":
        return "baseline_fd"
    if method_label.startswith("single:"):
        return "single_dfa"
    if method_label.startswith("multi:"):
        return "multi_dfa"
    raise ValueError(
        f"Unsupported method label '{method_label}'. Expected 'baseline', 'baseline_fd', 'single:...' or 'multi:...'."
    )


def load_pruning_model(args, method_kind: str):
    if method_kind in {"baseline", "baseline_fd"}:
        return None
    if method_kind == "single_dfa":
        if args.dot_path is None:
            raise ValueError("--dot-path is required for single labels.")
        return DfaPruningModel.from_automaton_files(args.dot_path)
    if method_kind == "multi_dfa":
        if args.summary_path is not None:
            return MultiAutomatonPruningModel.from_summary_file(
                args.summary_path,
                disable_monitor_on_demand=args.disable_monitor_on_demand,
            )
        if args.automata_root is not None:
            return MultiAutomatonPruningModel.from_automata_root(
                args.automata_root,
                disable_monitor_on_demand=args.disable_monitor_on_demand,
            )
        raise ValueError("--summary-path or --automata-root is required for multi labels.")
    raise ValueError(f"Unsupported method kind {method_kind}")


def main():
    args = build_parser().parse_args()
    if args.debug_prunes_limit > 0:
        os.environ["TAMERLITE_DEBUG_PRUNES"] = str(args.debug_prunes_limit)
    if args.search_trace_path is not None:
        os.environ["TAMERLITE_TRACE_SEARCH"] = "1"
    method_kind = infer_method_kind(args.method_label)
    env = get_environment()
    env.credits_stream = None
    env.factory.add_engine("tamerlite", "tamerlite.engine", "TamerLite")

    if method_kind == "baseline_fd":
        if args.domain_file is None:
            raise ValueError("--domain-file is required for baseline_fd.")
        problem = PDDLReader().parse_problem(str(args.domain_file), str(args.instance))
    else:
        problem = ANMLReader().parse_problem(str(args.instance))
    pruning_model = load_pruning_model(args, method_kind)
    params = SearchParams(
        search=args.search,
        heuristic=args.heuristic,
        weight=args.weight,
        dfa=pruning_model,
        max_len=args.max_len,
    )
    started_at = time.perf_counter()
    raw_status = None
    metrics = {}
    solved = False
    timed_out = False
    serialized_plan_actions = None
    serialized_plan_text = None
    try:
        if method_kind == "baseline_fd":
            result = solve_problem_fast_downward(problem, args.timeout)
        else:
            result = solve_problem(problem, params, args.timeout)
        metrics = dict(result.metrics or {})
        raw_status = str(result.status)
        solved = raw_status == "PlanGenerationResultStatus.SOLVED_SATISFICING"
        timed_out = "TIMEOUT" in raw_status
        serialized_plan_actions, serialized_plan_text = _serialize_plan(result.plan)
    except KeyboardInterrupt:
        raw_status = "INTERRUPTED"
        timed_out = True
    except Exception as exc:
        raw_status = f"ERROR:{type(exc).__name__}"
    elapsed = time.perf_counter() - started_at
    plans = metrics.get("plans", [])
    solved = solved or bool(plans)
    if plans:
        status = (
            f"timeout ({args.timeout}s), {len(plans)} plan(s) found"
            if timed_out and args.timeout is not None
            else f"{len(plans)} plan(s) found"
        )
    elif timed_out and args.timeout is not None:
        status = f"timeout ({args.timeout}s)"
    elif timed_out:
        status = "timeout"
    elif solved:
        status = "solved"
    else:
        status = "not solved"
    serialized_max_len = (
        "inf" if args.max_len is not None and math.isinf(args.max_len) else args.max_len
    )
    payload = {
        "instance": args.instance.name,
        "method": args.method_label,
        "kind": method_kind,
        "heuristic": args.heuristic,
        "status": status,
        "timeout_limit_seconds": args.timeout,
        "solve_wall_clock_seconds": elapsed,
        "solved_wall_clock_seconds": elapsed if solved else None,
        "solved": solved,
        "expanded_states": int(metrics.get("expanded_states", 0)),
        "pruned_states": int(metrics.get("pruned_states", 0)),
        "pruned_states_by_label": json.loads(metrics["pruned_states_by_label"])
        if "pruned_states_by_label" in metrics
        else {},
        "pruned_debug_records": json.loads(metrics["pruned_debug_records"])
        if "pruned_debug_records" in metrics
        else [],
        "search_trace": json.loads(metrics["search_trace"])
        if "search_trace" in metrics
        else [],
        "goal_depth": int(metrics.get("goal_depth", 0)) if "goal_depth" in metrics else None,
        "max_len": serialized_max_len,
        "plans_found": len(plans),
        "plans": plans,
        "plan_actions": serialized_plan_actions,
        "plan_text": serialized_plan_text,
        "raw_status": raw_status,
    }
    if args.debug_prunes_path is not None:
        args.debug_prunes_path.parent.mkdir(parents=True, exist_ok=True)
        args.debug_prunes_path.write_text(
            json.dumps(payload.get("pruned_debug_records", []), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    if args.search_trace_path is not None:
        args.search_trace_path.parent.mkdir(parents=True, exist_ok=True)
        args.search_trace_path.write_text(
            json.dumps(payload.get("search_trace", []), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    print(json.dumps(payload, sort_keys=True))


if __name__ == "__main__":
    main()
