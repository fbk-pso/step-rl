#!/usr/bin/env python3
from itertools import chain
import json
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

from utils import find_project_root
from .abstract_trace_sanitizer import AbstractTraceSanitizer, InMemoryTraceSanitizer
from .trace_sanitizer_decorator import TraceSanitizerConflictResolution


def build_dataset(trace_sanitizer: AbstractTraceSanitizer):
    s_lex_key = lambda t: (len(t), t)
    positive_traces_sorted = sorted(trace_sanitizer.all_positive_traces, key=s_lex_key)
    negative_traces_sorted = sorted(trace_sanitizer.negative_traces, key=s_lex_key)

    print(f"Total positive traces: {len(positive_traces_sorted)}")
    print(f"Total negative traces: {len(negative_traces_sorted)}")

    return list(
        chain(((t, False) for t in positive_traces_sorted),
              ((t, True) for t in negative_traces_sorted)))


@dataclass
class DataSetCompiler:
    folder_name_datasets: str = 'resulting_datasets'

    @cached_property
    def training_dataset(self):
        folder_path = find_project_root() / self.folder_name_datasets

        if not folder_path.exists():
            raise FileNotFoundError(f"Folder {folder_path} does not exist.")

        final_dataset = []

        for json_file in folder_path.glob("*.json"):
            final_dataset.extend(self._process_single_dataset(json_file))

        print(f"DataSets Merge completed!")

        in_memory_ts = InMemoryTraceSanitizer(final_dataset)
        return build_dataset(TraceSanitizerConflictResolution(in_memory_ts))

    def _process_single_dataset(self, file_path: Path) -> list[tuple[int, tuple, bool]]:
        dataset_content = self._safe_read_json(file_path)
        if not dataset_content:
            return []

        instance_id = self._extract_id_from_filename(file_path.stem)
        if instance_id is None:
            return []

        return self._extract_and_validate_traces(dataset_content, instance_id, file_path.name)

    def _safe_read_json(self, file_path: Path) -> list | None:
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                dataset = json.load(f)

            if not isinstance(dataset, list):
                print(f"Expected a list in {file_path.name}, found {type(dataset).__name__}.")
                return None
            return dataset

        except OSError as e:
            print(f"[ERROR I/O] Impossible to read {file_path.name}: {e}")
        except json.JSONDecodeError as e:
            print(f"[SYNTAX ERROR] {file_path.name} contains invalid JSON: {e}")

        return None

    def _extract_id_from_filename(self, filename_stem: str) -> int | None:
        id_str = filename_stem.lower().removeprefix("dataset_")
        try:
            return int(id_str)
        except ValueError:
            print(f"Impossible to extract ID from filename: {filename_stem}")
            return None

    def _extract_and_validate_traces(self, dataset: list, instance_id: int,
                                     filename: str) -> list[tuple]:
        valid_traces = []

        for idx, trace in enumerate(dataset):
            if not isinstance(trace, list) or len(trace) != 2:
                raise ValueError(f"Corrupted structure in '{filename}' at index {idx}. "
                                 "Expected pair: [list, boolean].")

            actions, label = trace

            if not isinstance(actions, list):
                raise ValueError(f"Error in '{filename}' at index {idx}: actions must be a list.")

            valid_traces.append((instance_id, tuple(actions), bool(label)))

        return valid_traces
