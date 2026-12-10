#!/usr/bin/env python3

import argparse
import signal
import sys
import os
import random
import time

import numpy as np
import torch

from rltool.utils import Memory

# from rltool.tfpolicy import Policy
from rltool.learner.ptpolicy import Policy
from rltool.learner.learning import Learner
from rltool.tamerlite_gym_environment import TamerliteGymEnvironment
from rltool.configuration import Config

from typing import Optional, List


from torch.utils.tensorboard import SummaryWriter
from rltool.stable_baselines.learning import do_sb_learning


FILE_PATH = os.path.dirname(os.path.abspath(__file__))


def fix_random_seed(myseed):
    np.random.seed(myseed)
    random.seed(myseed)
    torch.manual_seed(myseed)
    torch.cuda.manual_seed(myseed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def signal_handler(sig, frame):
    sys.exit(0)


def parse_cl():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("command", type=str, choices=["learn", "sblearn"])
    parser.add_argument(
        "-f",
        required=True,
        type=str,
        help="The learning.json file with the configurations of the learning phases",
    )
    parser.add_argument(
        "-o",
        required=True,
        type=str,
        help="A folder where to write the resulting models and data",
    )

    args, _ = parser.parse_known_args()
    return args


def get_config(args):
    return Config.learning_args_from_json(args.f)


def log(
    logfile,
    cnt,
    iid,
    learner,
    last_solved,
    elapsed_time,
    solved,
    unsolved_instances,
    n_problems,
    pos_mem,
    neg_mem,
    do_print=False,
):
    logfile.write(
        "{}, {}, {}, {}, {}, {}, {}\n".format(
            cnt,
            iid,
            learner.last_reward,
            learner.last_num_steps,
            learner.eps,
            last_solved,
            elapsed_time,
        )
    )
    logfile.flush()

    if do_print:
        print("Episodes {}".format(cnt))
        print("Last reward {}".format(learner.last_reward))
        print(
            "Last solved = {} / {}  -  Tot. solved = {}".format(
                sum(learner.last_episodes), len(learner.last_episodes), solved
            )
        )
        print(
            "Unsolved instances = {} / {}".format(len(unsolved_instances), n_problems)
        )
        print(
            "Pos_mem_size: {}, Neg_mem_size: {}".format(pos_mem.size(), neg_mem.size())
        )
        print("Episodes/s: %.3f" % (cnt / elapsed_time))
        print("-" * 50)


def execute_learning(
    config,
    learner,
    policy,
    pos_mem,
    neg_mem,
    problems,
    n_problems,
    out_dir,
    logfile,
    datafile,
):
    if datafile is not None:
        datafile.write("episode, problem_id, solved, trace\n")

    cnt = 0
    solved = 0
    unsolved_instances = set(problems)
    solved_instances = {i: 0 for i in unsolved_instances}
    print("Start learning ({} instances)".format(n_problems))
    start_time = time.time()
    print(out_dir)

    run_name = (
        str(out_dir).replace(str(os.environ.get("HOME", "placeholder")), "")
    ).replace("/", "_")

    with SummaryWriter(
        log_dir=os.path.join(os.path.abspath("runs"), run_name)
    ) as swriter:
        while cnt < config.max_episodes:
            cnt += 1

            last_solved = False
            sol, actions_trace = learner.run()

            if sol:
                last_solved = True
                solved += 1
                solved_instances[learner._gym.current_problem_id] += 1
                if learner._gym.current_problem_id in unsolved_instances:
                    unsolved_instances.remove(learner._gym.current_problem_id)

            elapsed_time = time.time() - start_time

            if datafile is not None:
                trace_str = "|".join(actions_trace)
                datafile.write(
                    "{}, {}, {}, {}\n".format(
                        cnt, learner._gym.current_problem_id, last_solved, trace_str
                    )
                )

            if cnt % 50 == 0:
                swriter.add_scalar(
                    "unsolved_instances", len(unsolved_instances) / n_problems, cnt
                )
                swriter.add_scalar(
                    "last_solved",
                    sum(learner.last_episodes) / len(learner.last_episodes),
                    cnt,
                )
                swriter.add_scalar("epsilon", learner.eps, cnt)
                swriter.add_text(
                    "progress", f"{cnt} out of {config.max_episodes} episodes completed"
                )

            log(
                logfile,
                cnt,
                learner._gym.current_problem_id,
                learner,
                last_solved,
                elapsed_time,
                solved,
                unsolved_instances,
                n_problems,
                pos_mem,
                neg_mem,
                do_print=cnt % 50 == 0,
            )

            if cnt % 25000 == 0:
                network_dir = os.path.join(out_dir, "models", "model_{}".format(cnt))
                os.makedirs(network_dir)
                policy.save(network_dir)

    return cnt


def do_learning(config, log_fname, out_dir):
    problems: Optional[List[int]]
    if config.problem_filter:
        with open(config.problem_filter) as f:
            problems = [int(l.strip()) for l in f.readlines()]

    else:
        problems = None
    gym = TamerliteGymEnvironment(config=config)
    if problems is None:
        problems = list(range(gym.n_problems))
    n_problems = len(problems)

    state_geometry = gym.state_geometry
    policy = Policy(state_geometry, config, gym.full_problem)

    pos_mem = Memory(config.memory_size)
    neg_mem = Memory(config.memory_size)

    learner = Learner(policy, gym, pos_mem, neg_mem, config)

    with open(log_fname, "wt") as logfile:
        logfile.write("episode, problem_id, reward, num_steps, epsilon, solved, time\n")

        if config.dump_traces:
            with open(os.path.join(out_dir, "database_traces.csv"), "wt") as datafile:
                cnt = execute_learning(
                    config,
                    learner,
                    policy,
                    pos_mem,
                    neg_mem,
                    problems,
                    n_problems,
                    out_dir,
                    logfile,
                    datafile,
                )
        else:
            cnt = execute_learning(
                config,
                learner,
                policy,
                pos_mem,
                neg_mem,
                problems,
                n_problems,
                out_dir,
                logfile,
                datafile=None,
            )

    network_dir = os.path.join(out_dir, "models", "model_{}".format(cnt))
    if not os.path.isdir(network_dir):
        os.makedirs(network_dir)
    policy.save(network_dir)


def main():
    signal.signal(signal.SIGINT, signal_handler)
    args = parse_cl()
    config = get_config(args)

    log_fname = os.path.join(args.o, "episodes.log.csv")

    if args.command == "learn":
        do_learning(config, log_fname, out_dir=args.o)
    elif args.command == "sblearn":
        do_sb_learning(config, log_fname, out_dir=args.o)


if __name__ == "__main__":
    main()
