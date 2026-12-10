#!/usr/bin/env python3
"""Smoke-test the isolated RL Tool environment and bundled Rust planners."""

from __future__ import annotations

from importlib import import_module
from importlib.metadata import version

from unified_planning.engines import PlanGenerationResultStatus
from unified_planning.model import Fluent, InstantaneousAction, Problem

from tamerlite.engine import SearchParams as TamerLiteSearchParams
from tamerlite.engine import TamerLite
from tamerlite4rl.engine import SearchParams as TamerLite4RLSearchParams
from tamerlite4rl.engine import TamerLite4RL


REQUIRED_MODULES = (
    "ConfigSpace",
    "gymnasium",
    "jsonargparse",
    "matplotlib",
    "numpy",
    "pandas",
    "rltool",
    "rustamer",
    "rustamer4rl",
    "stable_baselines3",
    "tamerlite",
    "tamerlite4rl",
    "tensorboard",
    "torch",
    "unified_planning",
    "upbm",
)


def tiny_problem() -> Problem:
    problem = Problem("rltool_environment_smoke")
    done = Fluent("done")
    finish = InstantaneousAction("finish")
    finish.add_precondition(~done)
    finish.add_effect(done, True)
    problem.add_fluent(done, default_initial_value=False)
    problem.add_action(finish)
    problem.add_goal(done)
    return problem


def verify_planner(name: str, planner: object) -> None:
    result = planner.solve(tiny_problem(), timeout=10)
    if result.status not in {
        PlanGenerationResultStatus.SOLVED_SATISFICING,
        PlanGenerationResultStatus.SOLVED_OPTIMALLY,
    }:
        raise RuntimeError(f"{name} smoke solve failed: {result.status}")
    print(f"[OK] {name}: {result.status.name}")


def main() -> None:
    for module_name in REQUIRED_MODULES:
        import_module(module_name)
    print(f"[OK] imported {len(REQUIRED_MODULES)} required modules")
    for distribution in (
        "rltool",
        "rustamer",
        "rustamer4rl",
        "tamerlite",
        "tamerlite4rl",
        "torch",
        "unified-planning",
    ):
        print(f"[OK] {distribution}=={version(distribution)}")

    verify_planner(
        "TamerLite",
        TamerLite(
            TamerLiteSearchParams(search="wastar", heuristic="hadd")
        ),
    )
    verify_planner(
        "TamerLite4RL",
        TamerLite4RL(
            TamerLite4RLSearchParams(search="wastar", heuristic="hadd")
        ),
    )


if __name__ == "__main__":
    main()
