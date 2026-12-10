import argparse
from collections.abc import Iterable
import json
from pathlib import Path
import warnings
import functools


def save_dataset_to_json(
    dataset: list[tuple[tuple[str, ...], bool]],
    path_to_save: Path,
):
    try:
        with open(path_to_save, 'w', encoding='utf-8') as f:
            json.dump(dataset, f, indent=None)
        print(f" Dataset saved successfully : {path_to_save}")
    except Exception as e:
        print(f" Error saving JSON: {e}")


def valid_path(path_str: str):
    p = Path(path_str)
    if not p.exists():
        raise argparse.ArgumentTypeError(f"the path '{path_str}' does not exists.")
    return p


def validate_and_get_subclass(cls: type, module_name: str, sub_class_name: str) -> type:
    try:
        candidate_class = getattr(module_name, sub_class_name, None)

        if candidate_class is None:
            raise ValueError(f" class '{sub_class_name}' does not exists in the module.")

        if not isinstance(candidate_class, type):
            raise TypeError(
                f"'{sub_class_name}' exists, but it's not a Python class (it's {type(candidate_class).__name__})."
            )

        if not issubclass(candidate_class, cls):
            valid_options = ", ".join(
                f"'{sub_classes.__name__}'" for sub_classes in cls.__subclasses__())
            raise TypeError(
                f" class '{sub_class_name}' exists but does not inherit from {cls.__name__}. "
                f"available options: [{valid_options}]")

        return candidate_class

    except ModuleNotFoundError:
        raise ImportError("cannot find module '{module_name.__name__}'.")


def get_prefixes_traces(traces: Iterable[tuple[str, ...]]):
    for trace in traces:
        for prefix_length in range(1, len(trace)):
            yield (trace[:prefix_length])


def is_prefix_of(prefix: tuple[str, ...], trace: tuple[str, ...]):
    return trace[:len(prefix)] == prefix


def fetch_config(config_path):
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not Found: {config_path}")
    with open(config_path, 'r') as f:
        return json.load(f)


def deprecated(new_func):

    def decorator(func):

        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            warnings.warn(
                f"'{func.__name__}' is deprecated. Use '{new_func.__name__}'.",
                DeprecationWarning,
                stacklevel=2,
            )
            return new_func(*args, **kwargs)

        return wrapper

    return decorator


def find_project_root(marker=".git") -> Path:
    current = Path(__file__).resolve()
    for parent in current.parents:
        if (parent / marker).exists():
            return parent
    raise FileNotFoundError(f"Project root not found (looking for '{marker}')")


def get_grid_size_interval(path_config_file: Path):
    try:
        grid_dimensions: int | list[int] = fetch_config(
            path_config_file)["problems_config"]["problem_params"][0]
        print(grid_dimensions)
        min_grid_size = grid_dimensions[0] if isinstance(grid_dimensions, list) else grid_dimensions
        max_grid_size = grid_dimensions[1] if isinstance(grid_dimensions, list) else grid_dimensions
        return min_grid_size, max_grid_size
    except (KeyError, IndexError) as e:
        raise ValueError(f"JSON not valid: the n_problems field is missing. Error: {e}")
