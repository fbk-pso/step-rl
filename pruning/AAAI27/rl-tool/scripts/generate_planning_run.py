import os
from importlib import util as importlib_util
import sys
import argparse

SCRIPTDIR = os.path.dirname(os.path.realpath(__file__))

EXECUTABLE = os.path.join(SCRIPTDIR, "planner.sh")

template = """
[group_test_{}]
num_cores = {}
wctime_limit = {}
rssmem_limit = {}
executable = {}
parameters = {}
basedir = {}
instances_file = {}
tarball = {}
"""

retrive_res = "python3 ~/benchtools/exec/notifier.py --db sqlite:///db --group test_{name} --tarball $1/{name}.tar.bz2\n"


def generate_conf(
    basedir, cluster, get_sym, get_rl, queue, slurm_args, base_timeout, base_mem, cpus
):
    """
    param basedir: input directory
    param cluster: a boolean specifying if the experiment is to be run in local or on cluster with slurm
    """

    if cluster:
        env = """[environment]
db_uri=db
create_db=True
scheduler = slurm
slurm_queue = {}
slurm_resources = {}
dump_scheduler_script={}/dbgscript.txt
slurm_keep_job_output = false
        """
    else:
        env = """[environment]
db_uri=db
create_db=True
scheduler = make
dump_scheduler_script={}/dbgscript.txt
        """

    timeout = str(int(base_timeout) + 60)
    memory_limit = str(int(base_mem) + 1024 * 1024)

    res_dir = os.path.join(basedir, "planning_res")
    if not os.path.exists(res_dir):
        os.makedirs(res_dir)
    with open(os.path.join(basedir, "test.conf"), "w") as f0, open(
        os.path.join(basedir, "retrive_res.sh"), "w"
    ) as f1:
        if cluster:
            f0.write(env.format(queue, slurm_args, basedir))
        else:
            f0.write(env.format(basedir))
        f1.write("#!/bin/sh\n\n")
        f1.write(
            'if [ -z $1 ]; then\n    echo 1>&2 "$0: an argument is needed"\n    exit 2\nfi\n'
        )
        f1.write(f"cd {basedir}\n")
        f1.write(f"mkdir $1\n\n")
        for s in os.listdir(os.path.join(basedir, "instances_sets")):
            set_path = os.path.abspath(os.path.join(basedir, "instances_sets", s))
            instances_dir = os.path.join(set_path, "testing_set")
            instances = os.path.join(set_path, "testing_set.txt")
            with open(instances, "w") as f2:
                for i in os.listdir(instances_dir):
                    f2.write(i + "\n")
            for name, parameters in get_sym():
                f0.write(
                    template.format(
                        f"{s}_{name}",
                        cpus,
                        timeout,
                        memory_limit,
                        EXECUTABLE,
                        parameters,
                        instances_dir,
                        instances,
                        os.path.join(res_dir, f"{s}_{name}.tar.bz2"),
                    )
                )
                f1.write(retrive_res.format(name=f"{s}_{name}"))
            for c in os.listdir(os.path.join(set_path, "learning_configurations")):
                config_path = os.path.join(set_path, "learning_configurations", c)
                for r in os.listdir(os.path.join(config_path, "runs")):
                    run_path = os.path.join(
                        set_path, "learning_configurations", c, "runs", r
                    )
                    for name, parameters in get_rl(run_path):
                        f0.write(
                            template.format(
                                f"{s}_{c}_{r}_{name}",
                                cpus,
                                timeout,
                                memory_limit,
                                EXECUTABLE,
                                parameters,
                                instances_dir,
                                instances,
                                os.path.join(res_dir, f"{s}_{c}_{r}_{name}.tar.bz2"),
                            )
                        )
                        f1.write(retrive_res.format(name=f"{s}_{c}_{r}_{name}"))
        f1.write(f"\npython3 {SCRIPTDIR}/analyze_planning.py -i {basedir} -d $1\n\n")
        f1.write(f"rm -r $1\n")


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("-i", required=True, type=str)
    parser.add_argument("-c", action="store_true")
    parser.add_argument("-p", "--partition", type=str)
    parser.add_argument("--mem", type=str, default="20000")
    parser.add_argument("--timeout", type=str, default="600")
    parser.add_argument("--cpus-per-task", type=str, default="4")
    args, slurm_args = parser.parse_known_args()

    slurm_args_string = " ".join(slurm_args)

    queue = None

    print("preparing planning run:")

    if args.c:
        if args.partition is None:
            raise AttributeError("partition is required if using cluster")
        queue = args.partition
        print(f"on cluster, partition '{queue}'")
        if len(slurm_args_string) > 0:
            print(f"extra arguments: {slurm_args_string}")
    else:
        print("local")

    print(f"basedir: {os.path.abspath(args.i)}")

    spec = importlib_util.spec_from_file_location(
        "getparameters", os.path.join(os.path.abspath(args.i), "planning_parameters.py")
    )
    assert spec is not None
    module = importlib_util.module_from_spec(spec)
    assert module is not None
    sys.modules["getparameters"] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)

    generate_conf(
        os.path.abspath(args.i),
        args.c,
        module.get_symbolic_parameters,
        module.get_rl_parameters,
        queue,
        slurm_args_string,
        int(args.timeout),
        int(args.mem) * 1000,
        int(args.cpus_per_task),
    )


if __name__ == "__main__":
    main()
