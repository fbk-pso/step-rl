use super::heuristic::Heuristic;
use pyo3::prelude::*;
use rustamer_base;
use rustamer_base::Action;
use rustc_hash::FxHashMap;

#[pyfunction]
#[pyo3(signature = (ss, timeout=None, early_termination=false))]
pub fn bfs_search(
    ss: &rustamer_base::SearchSpace,
    timeout: Option<f32>,
    early_termination: bool,
) -> PyResult<(Option<Vec<Action>>, FxHashMap<String, String>)> {
    rustamer_base::bfs_search(ss, timeout, early_termination)
}

#[pyfunction]
#[pyo3(signature = (ss, timeout=None, early_termination=false))]
pub fn dfs_search(
    ss: &rustamer_base::SearchSpace,
    timeout: Option<f32>,
    early_termination: bool,
) -> PyResult<(Option<Vec<Action>>, FxHashMap<String, String>)> {
    rustamer_base::dfs_search(ss, timeout, early_termination)
}

#[pyfunction]
#[pyo3(signature = (ss, heuristic, timeout=None, early_termination=false, weak_equality=false))]
pub fn ehc_search(
    ss: &rustamer_base::SearchSpace,
    heuristic: &Heuristic,
    timeout: Option<f32>,
    early_termination: bool,
    weak_equality: bool,
) -> PyResult<(Option<Vec<Action>>, FxHashMap<String, String>)> {
    rustamer_base::ehc_search(ss, heuristic, timeout, early_termination, weak_equality)
}

#[pyfunction]
#[pyo3(signature = (ss, heuristic, weight, timeout=None, early_termination=false, weak_equality=false))]
pub fn wastar_search(
    ss: &rustamer_base::SearchSpace,
    heuristic: &Heuristic,
    weight: f64,
    timeout: Option<f32>,
    early_termination: bool,
    weak_equality: bool,
) -> PyResult<(Option<Vec<Action>>, FxHashMap<String, String>)> {
    rustamer_base::wastar_search(
        ss,
        heuristic,
        weight,
        timeout,
        early_termination,
        weak_equality,
    )
}

#[pyfunction]
#[pyo3(signature = (ss, heuristic, timeout=None, early_termination=false, weak_equality=false))]
pub fn astar_search(
    ss: &rustamer_base::SearchSpace,
    heuristic: &Heuristic,
    timeout: Option<f32>,
    early_termination: bool,
    weak_equality: bool,
) -> PyResult<(Option<Vec<Action>>, FxHashMap<String, String>)> {
    wastar_search(
        ss,
        heuristic,
        0.5,
        timeout,
        early_termination,
        weak_equality,
    )
}

#[pyfunction]
#[pyo3(signature = (ss, heuristic, timeout=None, early_termination=false, weak_equality=false))]
pub fn gbfs_search(
    ss: &rustamer_base::SearchSpace,
    heuristic: &Heuristic,
    timeout: Option<f32>,
    early_termination: bool,
    weak_equality: bool,
) -> PyResult<(Option<Vec<Action>>, FxHashMap<String, String>)> {
    wastar_search(
        ss,
        heuristic,
        1.0,
        timeout,
        early_termination,
        weak_equality,
    )
}

#[pyfunction]
#[pyo3(signature = (ss, heuristics, timeout=None, early_termination=false, weak_equality=false))]
pub fn multiqueue_search(
    ss: &rustamer_base::SearchSpace,
    heuristics: Vec<(Heuristic, f64)>,
    timeout: Option<f32>,
    early_termination: bool,
    weak_equality: bool,
) -> PyResult<(Option<Vec<Action>>, FxHashMap<String, String>)> {
    rustamer_base::multiqueue_search(ss, heuristics, timeout, early_termination, weak_equality)
}
