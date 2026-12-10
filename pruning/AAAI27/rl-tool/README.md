# RL Tool for Synthesis of Search Heuristics for Temporal Planning

RL Tool is a reinforcement learning tool for the automatic synthesis of search guidance systems for a specific planning domain.

## Setup

RL Tool is developed mainly for Linux systems and tested with python 3.12.

Some parts of the submodules of the project are written in Rust, so the Rust toolchain is required to install them (see: https://rust-lang.org/tools/install/).

### Main dependencies

- [Unified Planning](https://github.com/aiplan4eu/unified-planning) - We will use this library's formats and interfaces to define problems and do planning. Some types from this library that are used here are: `FNode`, `Problem`, `Object`.
- TamerLite and TamerLite4RL (included as the `tamerlite` and `tamerlite4rl` submodules) - TamerLite is a temporal planner. Its extended version for reinforcement learning, TamerLite4RL, offers features used in RL Tool in order to run the learning algorithm.

### Isolated installation

RL Tool uses a separate Python environment and its own Rust-based TamerLite
implementations. Do not install it into the main AAAI27 environment. From this
directory, create and verify the complete local environment with:

```bash
./setup_environment.sh
```

This creates `.venv/`, `.cargo/`, and `.rustup/` inside `rl-tool/`, installs
the exact external versions in `requirements.lock`, builds both bundled Rust
extensions, installs
TamerLite, TamerLite4RL, and RL Tool from the local sources, runs `pip check`,
and solves a tiny problem with both planners.

```bash
source env_setup.sh
python verify_environment.py
```

The local environment directories and Rust build targets are intentionally
ignored and should not be included in the release archive.

The standard AAAI27 benchmark workflow does not use problem scramblers. The
external `scramblers` extension is therefore optional: RL Tool starts and runs
normally without it, and reports a clear error if a configuration explicitly
requests a scrambler that is not installed.

The packaged lock was verified on Linux x86_64 with Python 3.14.4, Rust
1.97.1, and Cargo 1.97.1. `requirements.txt` remains the concise list of direct
dependencies; `requirements.lock` is the release input used by the setup
script.

## Usage

### Learning

#### Problem generator and parameters

First, you need to create the problem generator class for the domain you want to learn.

The problem generator implements the methods in the base class found in `examples/__init__.py`.

This class implements methods to create the problems that are used as learning set.

The problem generator class is initialised by passing it the `problem_params` that will be set in a configuration file.

The required methods are:
- `domain` - returns the domain `Problem`, which is the `Problem` with all the objects/fluents/actions that will ever be encountered in all the learning set problems
- `size` - returns the size of the learning set
- `get_problems` - returns an iterator that yields a tuple cointaining, for each problem of the learning set:
    - the initial values (a dictionary of `FNode` to `FNode`)
    - the active objects (a list of `Object`s)
    - the goal (a list of `FNode`s)

#### Configuration file

To run the learning part, we need a learning configuration file.
The configuration file is a json with the following fields:

| Field | Type | Description |
|-------|------|-------------|
| `max_episdes` | `int` | The number of episodes we want the learning process to run for. |
| `max_epsilon` | `float` | Maximum value for epsilon (rate at which we choose exploration rather than exploitation). |
| `min_epsilon` | `float` | Minimum value for epsilon. |
| `batch_size` | `int` | Size of the batches that are used during learning steps. |
| `memory_size` | `int` | The maximum size of data that is kept from which to sample in order to do learning steps. |
| `learning_rate` | `float` | The learning rate of the neural network. |
| `max_step` | `int` | The maximum number of steps that can be taken during the exploration step. |
| `reward_crumb` | `float` | The smaller reward given when reaching a subgoal. |
| `bootstrap_trunc` | `str` | Parameter used during the calculation of the state-action value, either `const` or `sym`. |
| `dump_traces` | `bool` | If true outputs the traces explored during the process in a log file named `database_traces.csv`. |
| `gamma` | `float` | Parameter used during the calculation of the state-action value. |
| `layer_size` | `int` | Size of the intermediate layer and of each of the input layers. |
| `reward_signal` | `str` | The reward signal for the network, either `bin` or `cnt`. |
| `deltah_cnt` | `int` | Parameter used during calculation of the reward if it is cnt. |
| `residual` | `bool` | Indicates wether or not we want to learn the heuristic from scratch or just a residual over the already existing learning heuristic. |
| `learning_heuristic` | `str` | The name of the heuristic we want to use as exploration tactic, choose from [`hadd`, `hff`]. |
| `problem_package` | `str` | The path to the python file with the generator for the problem (without .py). |
| `problem_class` | `str` | The name of the class of the generator. |
| `problem_params` | `List` | The parameters for the generator to generate the set of problem instances. |
| `problem_filter` | `str` | The path to an (optional) problem filter, a txt file with one integer per line in case we want to use it as allow list of problems to consider. |

#### Example configuration file


```json
{
    "max_episodes": 1000,
    "max_epsilon": 0.8,
    "min_epsilon": 0.01,
    "batch_size": 200,
    "memory_size": 20000,
    "learning_rate": 1e-05,
    "max_step": 100,
    "reward_crumb": 1e-05,
    "bootstrap_trunc": "sym",
    "dump_traces": false,
    "gamma": 0.99,
    "layer_size": 100,
    "reward_signal": "cnt",
    "deltah_cnt": 1200,
    "residual": true,
    "learning_heuristic": "hff",
    "problem_package": "examples.majsp",
    "problem_class": "MaJSPGenerator",
    "problem_params": [1, 1, 2, 10]
}
```


#### Run the learning part:

```
python3 main.py -f path/to/config/learning.json -o path/to/output/folder/ learn
```

Every 25 thousand episodes or after the last episode, a `model.zip` file is saved in `path/to/output/folder/models/model_*n_episodes*/`
This archive contains a file with the definition of the network class and another file with the various parameters to recreate the network and the weights we just learned.

The learning process is tracked with [TensorBoard](https://www.tensorflow.org/tensorboard) compatible logs. If you want to monitor the process during learning or visualize what happened after the learning process finished, install TensorBoard and run:

```
tensorboard --logdir=runs
```

Currently only the evolution of the espilon hyperparameter, the total unsolved problems ratio and the ratio of problems solved in the last episode are tracked.

### Planning

The `model.zip` created by the learning part can be used with compatible planners, such as TamerLite4RL.

This can be done in two different ways:

Use the newly created `model.zip` to solve a problem with Tamerlite4RL as a heuristic:


```python
import unified_planning as up
from unified_planning.shortcuts import OneshotPlanner, get_environment

from tamerlite4rl.engine import SearchParams

get_environment().factory.add_engine("tamerlite4rl", "tamerlite4rl.engine", "TamerLite4RL")

problem = ...

# NOTE if using binary reward during learning, specify a deltah_bin value
sparams = SearchParams(search="wastar", heuristic="rl_heuristic", weight=0.8, model="path/to/model/zip", deltah_bin=None)

with OneshotPlanner(name="tamerlite4rl", params={"search": sparams}) as planner:
    res = planner.solve(problem)
    print (res)
```

Use the newly created `model.zip` to solve a problem with Tamerlite4RL with a multiqueue as a ranking function, associated with another heuristic:


```python
import unified_planning as up
from unified_planning.shortcuts import OneshotPlanner, get_environment

from tamerlite4rl.engine import HeuristicParams, MultiqueueParams

get_environment().factory.add_engine("tamerlite4rl", "tamerlite4rl.engine", "TamerLite4RL")

problem = ...

params_1 = HeuristicParams(heuristic="hff", weight=0.8)
params_2 = HeuristicParams(heuristic="rl_rank", weight=1, model="path/to/model/zip")

mq_params = MultiqueueParams([params_1, params_2])
with OneshotPlanner(name="tamerlite4rl", params={"search": mq_params}) as planner:
    res = planner.solve(problem)
    print (res)
```


#### Search Parameters

HeuristicParams and SearchParams from TamerLite have been extended in TamerLite4RL to add some fields related to the RL part.


| Field        | Type            | Description                                                                |
|--------------|-----------------|----------------------------------------------------------------------------|
| `model`      | `Optional[str]` | The path to the model zip file.                                            |
| `deltah_bin` | `Optional[int]` | Used to calculate the heuristic value if `reward_signal` was set to `bin`. |
