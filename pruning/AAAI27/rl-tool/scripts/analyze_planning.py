import tarfile
import re
import os
import csv
import argparse

import pandas as pd
import sys

from io import StringIO


KEYS = ["solved", "overall_time", "expanded_states", "plan_size"]

# Function to extract tarballs and read files
def extract_tarballs_and_read(directory):
    instances = {}
    for filename in os.listdir(directory):
        if filename.endswith(".tar.bz2"):
            filepath = os.path.join(directory, filename)
            with tarfile.open(filepath, "r:bz2") as tar:
                tar.extractall(path=directory)
                for member in tar.getmembers():
                    if member.isfile() and (
                        member.name.endswith(".stats")
                        or member.name.endswith(".stderr")
                        or member.name.endswith(".stdout")
                    ):
                        instance_name = os.path.splitext(member.name)[0]
                        if not instance_name.endswith(".anml"):
                            continue
                        if instance_name not in instances:
                            group = instance_name.split(os.sep)[0]
                            set_part = re.search(r"(set_[^_]+)", group)
                            config_part = re.search(r"(config_[^_]+)", group)
                            run_part = re.search(r"(run_[^_]+)", group)
                            set = set_part.group(1) if set_part else None
                            config = config_part.group(1) if config_part else None
                            run = run_part.group(1) if run_part else None
                            instance_info = group.split("_")
                            if len(instance_info) == 2:
                                set = instance_info
                            instances[instance_name] = {
                                "instance": instance_name.split(os.sep)[-1],
                                "group": group,
                                "set": set,
                                "config": config,
                                "run": run,
                                "memory-out": False,
                                "timeout": False,
                                "solved": False,
                            }
                        with open(os.path.join(directory, member.name), "r") as file:
                            content = file.read()

                        # Parsing key-value pairs and adding them to instances
                        lines = content.splitlines()
                        for line in lines:
                            if ": " in line:
                                key, value = line.split(": ", 1)
                                if key in KEYS:
                                    instances[instance_name][key] = value
                            if "out of memory" in line:
                                instances[instance_name]["memory-out"] = True
                            if "out of time" in line:
                                instances[instance_name]["timeout"] = True
                            if "wall-clock time " in line:
                                instances[instance_name]["wc-time"] = line[16:]
                            if "retval " in line:
                                instances[instance_name]["retval"] = line[7:]
                            if "maximum resident set size " in line:
                                instances[instance_name]["memory"] = line[26:]

    return instances


# Function to write instances to a CSV string and file
def write_instances_to_csv(instances, output_csv):
    # Get the header from the first instance (unique keys from all instances)
    headers_set = set()
    for instance in instances.values():
        headers_set.update(instance.keys())
    headers = list(headers_set)

    csvstr = ",".join(sorted(headers))

    for instance in instances.values():
        vals = []
        for k in sorted(headers):
            if k in instance:
                vals.append(str(instance[k]))
            else:
                vals.append("")
        row = ",".join(vals)
        csvstr = csvstr + "\n" + row

    if output_csv is not None:
        with open(output_csv, "w", newline="") as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=sorted(headers))
            writer.writeheader()
            for instance in instances.values():
                writer.writerow(instance)

    return csvstr


def analyze_csv_pandas(csv_content):
    """Analyze CSV using pandas for optimal performance."""
    # Read CSV with pandas (much faster than standard library for large files)
    df = pd.read_csv(StringIO(csv_content))

    # Filter out rows with empty groups or sets
    df = df[
        df["group"].notna()
        & (df["group"] != "")
        & df["set"].notna()
        & (df["set"] != "")
    ]

    # Group by both group and set columns and calculate statistics in one operation
    results = (
        df.groupby(["group", "set"])
        .agg({"solved": ["sum", "count"]})  # sum gives solved count, count gives total
        .round(1)
    )

    # Flatten column names
    results.columns = ["solved", "total"]

    # Convert boolean solved column to int (True=1, False=0)
    # This handles the case where 'solved' column contains boolean values
    if df["solved"].dtype == "bool":
        results["solved"] = df.groupby(["group", "set"])["solved"].sum()
    else:
        # If it's string 'True'/'False', convert first
        df["solved_bool"] = df["solved"].str.lower() == "true"
        results["solved"] = df.groupby(["group", "set"])["solved_bool"].sum()

    return results


def write_analysis_pandas(results, out):
    out.write("Group-Set Pair Analysis (Pandas):\n")
    out.write("-" * 60 + "\n")

    total_solved = total_instances = 0

    for (group, set_name), row in results.iterrows():
        solved = int(row["solved"])
        total = int(row["total"])
        rate = (solved / total * 100) if total > 0 else 0

        out.write(f"{group} : {solved}/{total} ({rate:.1f}%)\n")
        total_solved += solved
        total_instances += total

    out.write("-" * 60 + "\n")


# Main function
def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("-i", type=str, required=True)
    parser.add_argument("-d", type=str, default="planning_res")

    parser.add_argument("--skip-file-write", action="store_true")
    parser.add_argument("--skip-terminal-output", action="store_true")

    args = parser.parse_args()

    instances = extract_tarballs_and_read(os.path.join(args.i, args.d))
    target_file = None
    if not args.skip_file_write:
        target_file = os.path.join(args.i, f"{args.d}.csv")

    csvstr = write_instances_to_csv(instances, target_file)

    res = analyze_csv_pandas(csvstr)

    if not args.skip_terminal_output:
        write_analysis_pandas(res, sys.stdout)
    if not args.skip_file_write:
        with open(os.path.join(args.i, "planning_summary.txt"), "w") as f:
            write_analysis_pandas(res, f)


if __name__ == "__main__":
    main()
