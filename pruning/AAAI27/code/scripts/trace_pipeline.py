#!/usr/bin/env python3
import argparse
import csv
from pathlib import Path
import sys

father_folder = Path(__file__).resolve().parent.parent
sys.path.append(str(father_folder))
import trace_preprocessing as tp
from utils import save_dataset_to_json, valid_path


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--path_to_configuration_file",
        type=valid_path,
        required=True,
        help="path to the configuration file",
    )

    parser.add_argument(
        "--path_to_dataset_traces",
        type=valid_path,
        required=True,
        help="path to the set of traces",
    )

    parser.add_argument(
        "--path_where_save_refined_dataset",
        type=Path,
        required=True,
        help="path where to save the refined dataSet in .json format ",
    )

    parser.add_argument(
        "--path_where_save_stats",
        type=Path,
        required=True,
        help="path where to save the stats about traces in .csv format ",
    )

    parser.add_argument(
        "--timeout",
        type=int,
        default=180,
        help="Maximum time in second for the planner (default: 180)",
    )

    parser.add_argument(
        "--problem_id_tsb",
        type=int,
        required=False,
        default=None,
        help="An optional training instance ID used to specify which RL traces should be sanitized",
    )

    parser.add_argument(
        "--refinement_pipeline",
        nargs="+",
        type=str,
        required=False,
        default=[],
        help="",
    )

    return parser.parse_args()


def save_stats_to_csv(
    trace_sanitizer: tp.AbstractTraceSanitizer,
    path_to_save_stats: Path,
):
    try:
        stats = trace_sanitizer._stats
        headers = [trace_info for trace_info in stats]
        with open(path_to_save_stats, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(headers)
            writer.writerow(stats.values())
    except Exception as e:
        print(f"Error while exporting traces statistics to CSV: {e}")


def main():
    args = parse_args()
    prob_id = args.problem_id_tsb
    traces_loader = tp.TracesLoader(args.path_to_dataset_traces)
    factory = tp.TraceSanitizerFactory(traces_loader)

    trace_sanitizer = factory.build_sanitizer_from_pipeline(
        refinement_pipeline=args.refinement_pipeline,
        base_strategy="WithPrefixes",
        config_path=args.path_to_configuration_file,
        problem_id_tsb=prob_id,
        timeout=args.timeout,
    )

    data = tp.build_dataset(trace_sanitizer)
    if prob_id is not None:
        path_to_save_json = args.path_where_save_refined_dataset / f"dataset_{prob_id}.json"
        path_to_save_csv = args.path_where_save_stats / f"stats_{prob_id}.csv"
    else:
        path_to_save_json = args.path_where_save_refined_dataset / f"dataset.json"
        path_to_save_csv = args.path_where_save_stats / f"stats.csv"

    save_dataset_to_json(
        dataset=data,
        path_to_save=path_to_save_json,
    )
    save_stats_to_csv(
        trace_sanitizer=trace_sanitizer,
        path_to_save_stats=path_to_save_csv,
    )


if __name__ == "__main__":
    main()
