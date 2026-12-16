import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import argparse
import re
import json
from collections import deque
import os
from os import listdir
from os.path import join, abspath
from typing import Dict, Any

MAX_CHARS = 30


def do_plot(input, json_file, plot_name, config_id, run_id, skip=False):
    title = "config {}, run {}".format(config_id, run_id)
    with open(json_file) as f:
        data = json.load(f)
        desc_lines = []
        for line in ("{}={}".format(k, v) for k, v in data.items()):
            if len(line) > MAX_CHARS:
                line = line[: MAX_CHARS - 3] + "..."
            if line.startswith("problem"):
                continue
            desc_lines.append(line)
        desc = "\n".join(desc_lines)
        output_line = "{}, {}, {}, {}".format(
            config_id, run_id, data["max_episodes"], data["max_epsilon"]
        )

    episodes = []
    histogram = {}
    with open(input) as f:
        lines = f.readlines()[1:]
        for l in lines:
            c = re.split(r"\s*,\s*", l)
            instance_id = int(c[1])
            if c[5] == "True":
                episodes.append(1)
                if instance_id not in histogram:
                    histogram[instance_id] = 0
                histogram[instance_id] += 1
            else:
                episodes.append(0)
        last_line = lines[-1]
        c = re.split(r"\s*,\s*", l)

    tot_episodes = len(episodes)
    tot_solved = 0
    tot_instances_solved = 0
    for k, v in histogram.items():
        if v > 0:
            tot_instances_solved += 1
        tot_solved += v

    output_line += ", {}, {}, {}\n".format(
        tot_episodes, tot_solved, tot_instances_solved
    )
    if not skip:
        plt.figure(figsize=(40, 10))
        plt.clf()
        cumulator: deque = deque(maxlen=1000)
        y = []
        for e in episodes:
            cumulator.append(e)
            y.append(sum(cumulator) / len(cumulator))
        plt.subplot(2, 1, 1)
        plt.xlabel("Episode")
        plt.ylabel("Solving Rates")
        plt.ylim(0, 1)
        plt.tick_params(labelright=True)
        plt.plot(list(range(len(y))), y, color="b")

        plt.subplot(2, 1, 2)
        plt.xlabel("Instance ID")
        plt.ylabel("Solved")
        plt.bar(list(histogram.keys()), list(histogram.values()), color="r")

        plt.suptitle(title, size=24)
        plt.gcf().text(0.01, 0.5, desc, va="center", ha="left", fontsize=18)

        plt.savefig(plot_name, dpi=100)

    return output_line


def do_plot_all(args_i, out_dir):

    confs: Dict[str, Any] = {}

    confs_info = {}

    for s in listdir(join(args_i, "instances_sets")):
        set_path = abspath(join(args_i, "instances_sets", s))
        for c in listdir(join(set_path, "learning_configurations")):
            config_path = join(set_path, "learning_configurations", c)
            if str(c) not in confs.keys():
                confs[str(c)] = []
                json_file = join(config_path, "learning.json")

                with open(json_file) as f:
                    data = json.load(f)
                    desc_lines = []
                    for line in ("{}={}".format(k, v) for k, v in data.items()):
                        if len(line) > MAX_CHARS:
                            line = line[: MAX_CHARS - 3] + "..."
                        if line.startswith("problem"):
                            continue
                        desc_lines.append(line)
                    desc = "\n".join(desc_lines)
                    confs_info[str(c)] = desc

            for r in listdir(join(config_path, "runs")):
                run_path = join(config_path, "runs", r)
                episodes_f = join(run_path, "episodes.log.csv")
                confs[str(c)].append(episodes_f)

    for c, episodes_files in confs.items():
        n_episodes_f = float("inf")
        episodes_list = []
        max_n_eps = 0
        for episodes_file in episodes_files:
            episodes = []
            with open(episodes_file) as f:
                lines = f.readlines()[1:]
                for l in lines:
                    v = re.split(r"\s*,\s*", l)
                    if v[5] == "True":
                        episodes.append(1)
                    else:
                        episodes.append(0)
            n_episodes = int(min(n_episodes_f, len(episodes)))
            episodes_list.append(episodes)
            max_n_eps = max(max_n_eps, n_episodes)

        plt.figure(figsize=(25, 10))
        plt.rcParams.update({"font.size": 32})
        plt.clf()
        plt.xlabel("Episodes")
        plt.ylabel("Solving Rate")
        plt.ylim(0, 1)
        plt.xlim(0, max_n_eps)
        plt.gca().yaxis.set_major_formatter(PercentFormatter(1))

        plt.subplots_adjust(left=0.25)

        plt.gcf().text(0.01, 0.5, confs_info[c], va="center", ha="left", fontsize=18)
        y_sum = [0 for x in range(max_n_eps)]
        min_n = float("inf")

        for episodes in episodes_list:
            n_eps_here = len(episodes)

            cumulator: deque = deque(maxlen=1000)
            y = []
            for e in episodes:
                cumulator.append(e)
                y.append(sum(cumulator) / len(cumulator))
            y = [y[i] for i in range(0, n_eps_here, 100)] + [y[-1]]
            plt.plot(
                list(range(1, n_eps_here + 1, 100)) + [n_eps_here], y, color="lightblue"
            )
            y_sum = [sum(x) for x in zip(y_sum, y)]
            min_n = min(min_n, n_eps_here)
        y = [x / len(episodes_list) for x in y_sum]

        plt.plot(list(range(1, int(min_n) + 1, 100)) + [min_n], y, color="b")

        plt.savefig(join(out_dir, f"learning_{c}.png"), dpi=100)


def main():
    """
    This function also creates plots and csv files to present the learning results.
    """
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("-i", required=True, type=str)
    parser.add_argument("--skip-file-write", action="store_true")
    parser.add_argument("--skip-plots", action="store_true")
    parser.add_argument("--skip-terminal-output", action="store_true")

    args, _ = parser.parse_known_args()

    out_dir = os.path.join(args.i, "learning_plots")
    if not os.path.isdir(out_dir):
        os.makedirs(out_dir)

    summary_file_path = join(args.i, "learning_summary_res.csv")

    if not args.skip_file_write:
        with open(summary_file_path, "w") as f:
            f.write(
                "set_id, config_id, run_id, max_episodes, max_epsilon, tot_episodes, tot_solved, tot_instances_solved\n"
            )

    for s in listdir(join(args.i, "instances_sets")):
        set_path = abspath(join(args.i, "instances_sets", s))
        if not args.skip_file_write:
            with open(join(set_path, "res.csv"), "w") as f:
                f.write(
                    "config_id, run_id, max_episodes, max_epsilon, tot_episodes, tot_solved, tot_instances_solved\n"
                )
        for c in listdir(join(set_path, "learning_configurations")):
            config_path = join(set_path, "learning_configurations", c)
            learning = join(config_path, "learning.json")
            for r in listdir(join(config_path, "runs")):
                run_path = join(config_path, "runs", r)
                episodes = join(run_path, "episodes.log.csv")
                current_name = f"{c}_{s}_{r}"
                plot = join(out_dir, f"{current_name}.png")
                res = do_plot(episodes, learning, plot, c, r, args.skip_plots)
                if not args.skip_file_write:
                    with open(join(set_path, "res.csv"), "a") as f:
                        f.write(res)
                    with open(summary_file_path, "a") as f:
                        f.write(f"{str(s)}, {res}")
                reslist = res.split(",")
                if not args.skip_terminal_output:
                    print(current_name)
                    print(f"\nmax_episodes: {reslist[2]}")
                    print(f"max_epsilon: {reslist[3]}")
                    print(f"tot_episodes: {reslist[4]}")
                    print(f"tot_solved: {reslist[5]}")
                    print(f"tot_instances_solved: {reslist[6]}\n")

    if not args.skip_plots:
        do_plot_all(args.i, out_dir)


if __name__ == "__main__":
    main()
