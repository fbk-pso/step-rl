mod heuristic;
mod search;
mod state_encoder;
mod utils;

use pyo3::prelude::*;
use pyo3::types::PyModule;

use heuristic::*;
use rustamer_base;
use search::*;
use state_encoder::CoreStateEncoder;

/// A Python module implemented in Rust.
#[pymodule]
fn rustamer4rl(_py: Python, m: Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<rustamer_base::PyExpressionNode>()?;
    m.add_class::<rustamer_base::Effect>()?;
    m.add_class::<rustamer_base::Timing>()?;
    m.add_class::<rustamer_base::Event>()?;
    m.add_class::<rustamer_base::Action>()?;
    m.add_class::<rustamer_base::SearchSpace>()?;
    m.add_class::<rustamer_base::State>()?;
    m.add_class::<Heuristic>()?;
    m.add_class::<CoreStateEncoder>()?;

    m.add_function(wrap_pyfunction!(rustamer_base::make_operator_node, &m)?)?;
    m.add_function(wrap_pyfunction!(
        rustamer_base::make_bool_constant_node,
        &m
    )?)?;
    m.add_function(wrap_pyfunction!(rustamer_base::make_int_constant_node, &m)?)?;
    m.add_function(wrap_pyfunction!(
        rustamer_base::make_rational_constant_node,
        &m
    )?)?;
    m.add_function(wrap_pyfunction!(rustamer_base::make_object_node, &m)?)?;
    m.add_function(wrap_pyfunction!(rustamer_base::make_fluent_node, &m)?)?;
    m.add_function(wrap_pyfunction!(rustamer_base::py_shift_expression, &m)?)?;
    m.add_function(wrap_pyfunction!(multiqueue_search, &m)?)?;
    m.add_function(wrap_pyfunction!(wastar_search, &m)?)?;
    m.add_function(wrap_pyfunction!(astar_search, &m)?)?;
    m.add_function(wrap_pyfunction!(gbfs_search, &m)?)?;
    m.add_function(wrap_pyfunction!(ehc_search, &m)?)?;
    m.add_function(wrap_pyfunction!(bfs_search, &m)?)?;
    m.add_function(wrap_pyfunction!(dfs_search, &m)?)?;
    m.add_function(wrap_pyfunction!(rustamer_base::evaluate, &m)?)?;
    m.add_function(wrap_pyfunction!(rustamer_base::simplify, &m)?)?;

    Ok(())
}
