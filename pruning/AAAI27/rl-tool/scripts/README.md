# RL-TOOL Scripts


First remember to:

```
. env_setup.sh
```

This is required to setup the pythonpath for the experiments.

## Create and run a learning experiment

A `configurations.json` file to generate the runs must be present in the folder.

Here is an example of the configurations file:

```json
{
    "learning_config" : {
        "max_episodes": [25000, 100000],
        "max_epsilon": [0.5],
        "min_epsilon": [0.001],
        "batch_size": [1000],
        "memory_size": [50000],
        "learning_rate": [0.0001],
        "max_step": [200],
        "reward_crumb": [0.00001],
        "bootstrap_trunc": ["const"],
        "dump_traces": [false],
        "gamma": [0.99],
        "layer_size": [100],
        "reward_signal": ["bin"],
        "deltah_cnt": [0],
        "residual": [false, true],
        "learning_heuristic": ["hff_no_numbers"]
    },

    "problems_config" : {
        "problem_package": "examples.majsp",
        "problem_class": "MaJSPGenerator",
        "problem_params": [[1,4], [1,4], [1,3], 6],
        "k-fold_cross-validation" : true,
        "k" : 5
    },
    "runs" : 2
}
```

Most values here are the same found in the learning configuration described in the repository's root README. Please refer to that for more information.

The learning related values are placed in the `learning_config` field and are specified as lists. If lists with more than one value are specified, a learning configuration will be generated for each of the combinations of the various options.

The values in the `problem_config` fields are related to the generation of the problems dataset.

In the above example 4 learning configurations will be created, with the combinations of [25000, 100000] episodes and residual [false, true].

The new fields present only here are:


| Field | Type | Description |
|-------|------|-------------|
| k-fold_cross_validation | bool | Specifies wether or not we want to do k fold cross validation. |
| k | int | The number of folds. |
| runs | int | The number of runs we want to do with the same configurations. Note that this one is placed outside of the problems_config field. Each individual run will have a different random seed. |

### generate_learning_run.py

To generate the learning part of the experiment, run:

```
python3 scripts/generate_learning_run.py -i path/to/folder/
```

Additional arguments:
- `--force` if you want to overwrite data from a previous run in the same folder

This script will set up the folder to run the learning process, based on the configurations.json file found there. A file called `run_learning.sh` will be created in the folder to make it easier to launch all the learning processes from a single entrypoint.

```
bash path/to/folder/run_learning.sh
```

While the experiment is running, you can monitor the progress and metrics of all the runs with tensorboard:

```
tensorboard --logdir runs --port 6006
```


### analyze_learning.py

After the learning experiment is completed, you can analyze the results with:

```
python3 scripts/analyze_learning.py -i path/to/folder/
```

Optional arguments:
- `--skip-terminal-output` in case we do not want the script to print learning information in the terminal output
- `--skip-plots` in case we do not want the plots to be generated
- `--skip-file-write` in case we do not want csv files with the results to be created

This will generate files containing information about the learning runs. Look for `learning_summary_res.csv` in the base folder for a summary of all the configs/sets/runs, and in the `learning_plots` folder for graph plots regarding the learning runs.

More detailed information can be found by navigating in the specific runs folders: `.../instances_sets/set_x/learning_configurations/config_y/runs/run_z/`.

## Create and run a planning experiment

After a learning run, you can use the generated artifacts to run a planning experiment.

In addition to the outputs from the learning experiment, a python file called `planning_parameters.py` that implements the `get_symbolic_parameters` and `get_rl_parameters` functions must be present in the folder in order to run this.

`get_symbolic_parameters` takes nothing as argument and returns an iterable object of tuples: every tuple is a pair (`heuristic_name`, `parameters_for_planner_call`)
`get_rl_parameters` takes as input the run path where model folders with model.zip files are located and returns an iterable object of tuples (`name`, `parameters_for_planner`).

Here are some examples of the methods:

```python
def get_symbolic_parameters():
    return [("hff_no_numbers", "solvehsym --heuristic hff_no_numbers --weight 0.8")]


def get_rl_parameters(run_path):
    all_models = os.listdir(os.path.join(run_path, "models"))
    m = max(all_models, key=lambda x: int(x.split("_")[1]))  # latest model
    model = os.path.join(run_path, "models", m, "model.zip")
    yield (m + "_rlh", f"solverlh --model {model} --deltah-bin 600 --weight 0.8")
    yield (
        m + "_rlrank",
        f"solverlrank --model {model} --weight 0.8 --heuristic hff_no_numbers",
    )
```

## analyze_planning.py

After the experiment is completed you can analyze the results:

```
python3 scripts/analyze_planning.py -i path/to/folder/
```

Optional arguments:
- `--skip-terminal-output` in case we do not want anything to be written in the terminal
- `--skip-file-write` in case we do not want the result files to be created

This writes the results of all the planning jobs in the `planning_res.csv` file. A shorter summary is also outputted in the stdout and the `planning_summary.txt` file and in the terminal output.
