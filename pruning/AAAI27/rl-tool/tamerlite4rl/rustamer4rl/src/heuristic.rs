use crate::state_encoder::CoreStateEncoder;
use itertools::Itertools;
use pyo3::prelude::*;
use pyo3::types::PyTuple;
use rustamer_base::*;
use rustc_hash::FxHashMap;
use std::rc::Rc;
use std::sync::Arc;
use std::vec::Vec;

#[pyclass(frozen)]
#[derive(Clone)]
pub struct Heuristic {
    hdr: Option<DeleteRelaxationHeuristic>,
    hmax: Option<HMaxExplicit>,
    hcustom: Option<CustomHeuristic>,
    hrl: Option<HRL>,
    cache_value_in_state: bool,
}

pub struct HRL {
    ss: CoreStateEncoder,
    goals_vec: Vec<f64>,
    constants_vec: Vec<f64>,
    h_sym: Arc<Option<Heuristic>>,
    callable: Py<PyAny>,
    encode: Option<Py<PyAny>>,
    name: String,
}

impl HRL {
    fn new(
        ss: &CoreStateEncoder,
        goals_vec: Vec<f64>,
        constants_vec: Vec<f64>,
        callable: Py<PyAny>,
        h_sym: Option<Heuristic>,
        name: &str,
        encode: Option<Py<PyAny>>,
    ) -> PyResult<Self> {
        Ok(HRL {
            ss: ss.clone(),
            goals_vec,
            constants_vec,
            h_sym: Arc::new(h_sym),
            callable,
            encode,
            name: String::from(name),
        })
    }

    fn eval_hsym<S: SearchSpaceTrait>(&self, state: &State, ss: &S) -> PyResult<Option<f64>> {
        if let Some(h) = self.h_sym.as_ref() {
            h.eval(state, ss)
        } else {
            Ok(Some(-1.0))
        }
    }

    pub fn eval<S: SearchSpaceTrait>(&self, state: &State, ss: &S) -> PyResult<Option<f64>> {
        if ss.goal_reached(&state, None)? {
            return Ok(Some(0.0));
        }
        let h_val = match self.eval_hsym(state, ss)? {
            Some(v) => v,
            None => {
                return Ok(None);
            }
        };
        let vec_res = Python::attach(|py| -> PyResult<Vec<f64>> {
            let enc = self.get_state_repr(py, state, ss)?;
            self.eval_reprs(py, vec![enc], vec![h_val])
        })?;
        if vec_res.len() == 1 {
            return Ok(Some(vec_res[0]));
        } else {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                "Expected 1 value, got {}",
                vec_res.len()
            )));
        }
    }

    fn get_vector<S: SearchSpaceTrait>(&self, state: &State, ss: &S) -> Result<Vec<f64>, PyErr> {
        let mut enc: Vec<f64> = Vec::new();
        enc.extend(self.ss.get_fluents_as_vector(state)?);
        enc.extend(self.ss.get_running_actions_as_vector(state)?);
        enc.extend(self.constants_vec.iter());
        enc.extend(self.goals_vec.iter());
        enc.extend(self.ss.get_tn_as_vector(state, ss)?);
        Ok(enc)
    }

    fn get_state_repr<S: SearchSpaceTrait>(
        &self,
        py: Python<'_>,
        state: &State,
        ss: &S,
    ) -> PyResult<Py<PyAny>> {
        if let Some(encode) = &self.encode {
            let args = PyTuple::new(py, &[state.full_clone().into_pyobject(py)?])?;
            encode.call(py, args, None)
        } else {
            let v = self.get_vector(state, ss)?;
            Ok(v.into_pyobject(py)?.into_any().unbind())
        }
    }

    pub fn eval_reprs(
        &self,
        py: Python<'_>,
        reprs_to_eval: Vec<Py<PyAny>>,
        sym_heuristics_to_eval: Vec<f64>,
    ) -> PyResult<Vec<f64>> {
        if reprs_to_eval.is_empty() {
            Ok(vec![])
        } else {
            let args = PyTuple::new(
                py,
                &[
                    reprs_to_eval.into_pyobject(py)?,
                    sym_heuristics_to_eval.into_pyobject(py)?,
                ],
            )?;
            let r = self.callable.call(py, args, None)?;
            Ok(r.extract(py)?)
        }
    }

    pub fn name(&self) -> String {
        self.name.clone()
    }
}

impl Clone for HRL {
    fn clone(&self) -> Self {
        Python::attach(|py| HRL {
            ss: self.ss.clone(),
            goals_vec: self.goals_vec.clone(),
            constants_vec: self.constants_vec.clone(),
            h_sym: self.h_sym.clone(),
            callable: self.callable.clone_ref(py),
            encode: self.encode.as_ref().map(|e| e.clone_ref(py)),
            name: self.name.clone(),
        })
    }
}

#[pymethods]
impl Heuristic {
    #[staticmethod]
    pub fn custom(callable: Py<PyAny>, cache_value_in_state: bool) -> PyResult<Self> {
        Ok(Heuristic {
            hdr: None,
            hmax: None,
            hrl: None,
            hcustom: Some(CustomHeuristic::new(callable)?),
            cache_value_in_state: cache_value_in_state,
        })
    }

    #[staticmethod]
    #[pyo3(signature = (actions, fluent_types, objects, events, goals, internal_caching, cache_value_in_state, disable_numeric_reasoning=false))]
    pub fn hff(
        actions: Vec<Action>,
        fluent_types: Vec<String>,
        objects: FxHashMap<String, Vec<String>>,
        events: FxHashMap<Action, Vec<(Timing, Event)>>,
        goals: Vec<PyExpressionNode>,
        internal_caching: bool,
        cache_value_in_state: bool,
        disable_numeric_reasoning: bool,
    ) -> PyResult<Self> {
        Ok(Heuristic {
            hdr: Some(DeleteRelaxationHeuristic::new(
                actions,
                fluent_types,
                objects,
                events,
                goals,
                HeuristicKind::HFF,
                internal_caching,
                disable_numeric_reasoning
            )?),
            hmax: None,
            hrl: None,
            hcustom: None,
            cache_value_in_state: cache_value_in_state,
        })
    }

    #[staticmethod]
    #[pyo3(signature = (actions, fluent_types, objects, events, goals, internal_caching, cache_value_in_state, disable_numeric_reasoning=false))]
    pub fn hadd(
        actions: Vec<Action>,
        fluent_types: Vec<String>,
        objects: FxHashMap<String, Vec<String>>,
        events: FxHashMap<Action, Vec<(Timing, Event)>>,
        goals: Vec<PyExpressionNode>,
        internal_caching: bool,
        cache_value_in_state: bool,
        disable_numeric_reasoning: bool,
    ) -> PyResult<Self> {
        Ok(Heuristic {
            hdr: Some(DeleteRelaxationHeuristic::new(
                actions,
                fluent_types,
                objects,
                events,
                goals,
                HeuristicKind::HADD,
                internal_caching,
                disable_numeric_reasoning,
            )?),
            hmax: None,
            hrl: None,
            hcustom: None,
            cache_value_in_state: cache_value_in_state,
        })
    }

    #[staticmethod]
    #[pyo3(signature = (actions, fluent_types, objects, events, goals, internal_caching, cache_value_in_state, disable_numeric_reasoning=false))]
    pub fn hmax(
        actions: Vec<Action>,
        fluent_types: Vec<String>,
        objects: FxHashMap<String, Vec<String>>,
        events: FxHashMap<Action, Vec<(Timing, Event)>>,
        goals: Vec<PyExpressionNode>,
        internal_caching: bool,
        cache_value_in_state: bool,
        disable_numeric_reasoning: bool,
    ) -> PyResult<Self> {
        Ok(Heuristic {
            hdr: Some(DeleteRelaxationHeuristic::new(
                actions,
                fluent_types,
                objects,
                events,
                goals,
                HeuristicKind::HMAX,
                internal_caching,
                disable_numeric_reasoning,
            )?),
            hmax: None,
            hrl: None,
            hcustom: None,
            cache_value_in_state: cache_value_in_state,
        })
    }

    #[staticmethod]
    pub fn hmax_explicit(
        actions: Vec<Action>,
        fluent_types: Vec<String>,
        _objects: FxHashMap<String, Vec<String>>,
        events: FxHashMap<Action, Vec<(Timing, Event)>>,
        goals: Vec<PyExpressionNode>,
        internal_caching: bool,
        cache_value_in_state: bool,
    ) -> PyResult<Self> {
        Ok(Heuristic {
            hdr: None,
            hmax: Some(HMaxExplicit::new(
                actions,
                fluent_types,
                events,
                goals,
                internal_caching,
            )?),
            hrl: None,
            hcustom: None,
            cache_value_in_state: cache_value_in_state,
        })
    }

    #[staticmethod]
    #[pyo3(signature = (name, ss, goals_vec, constants_vec, callable, h_sym=None, cache_value_in_state=false, encode=None))]
    pub fn hrl(
        name: &str,
        ss: &CoreStateEncoder,
        goals_vec: Vec<f64>,
        constants_vec: Vec<f64>,
        callable: Py<PyAny>,
        h_sym: Option<Heuristic>,
        cache_value_in_state: bool,
        encode: Option<Py<PyAny>>,
    ) -> PyResult<Self> {
        Ok(Heuristic {
            hdr: None,
            hmax: None,
            hrl: Some(HRL::new(
                ss,
                goals_vec,
                constants_vec,
                callable,
                h_sym,
                name,
                encode,
            )?),
            hcustom: None,
            cache_value_in_state: cache_value_in_state,
        })
    }

    pub fn name(&self) -> String {
        if self.hdr.is_some() {
            let h = self.hdr.as_ref().unwrap();
            h.name()
        } else if self.hmax.is_some() {
            let h = self.hmax.as_ref().unwrap();
            h.name()
        } else if self.hcustom.is_some() {
            let h = self.hcustom.as_ref().unwrap();
            h.name()
        } else if self.hrl.is_some() {
            let h = self.hrl.as_ref().unwrap();
            h.name()
        } else {
            String::from("")
        }
    }

    #[pyo3(name = "eval")]
    pub fn py_eval(&self, state: &State, ss: &SearchSpace) -> PyResult<Option<f64>> {
        self.eval(state, ss)
    }
}

impl Heuristic {
    /// Creates a StateMode for the given state, possibly extending the
    /// vectors_to_eval and sym_heuristics_to_eval in case an evaluation of the
    /// state is needed
    fn mk_state_mode<S: SearchSpaceTrait>(
        &self,
        py: Python<'_>,
        ss: &S,
        state: &State,
        reprs_to_eval: &mut Vec<Py<PyAny>>,
        sym_heuristics_to_eval: &mut Vec<f64>,
    ) -> StateMode {
        if self.cache_value_in_state {
            let heuristic_cache = state.heuristic_cache.lock().unwrap();
            if let Some(h_value) = heuristic_cache.get(&self.name()) {
                return StateMode::Cached(*h_value);
            }
        }

        match ss.goal_reached(state, None) {
            Ok(true) => {
                return StateMode::Cached(Some(0.0));
            }
            Ok(false) => {
                let h_value = self.hrl.as_ref().unwrap().eval_hsym(state, ss);
                match h_value {
                    Ok(x) => {
                        if let Some(hval) = x {
                            let rv = self.hrl.as_ref().unwrap().get_state_repr(py, state, ss);
                            match rv {
                                Ok(v) => {
                                    reprs_to_eval.push(v);
                                    sym_heuristics_to_eval.push(hval);
                                    return StateMode::ToEval(reprs_to_eval.len() - 1);
                                }
                                Err(e) => {
                                    return StateMode::Error(e);
                                }
                            }
                        } else {
                            return StateMode::Cached(None);
                        }
                    }
                    Err(e) => {
                        return StateMode::Error(e);
                    }
                }
            }
            Err(e) => {
                return StateMode::Error(e);
            }
        }
    }
}

// Auxiliary enum used to transform iterators of states into vectors amenable for
// vectorized evaluation
enum StateMode {
    Cached(Option<f64>),
    Error(PyErr),
    ToEval(usize),
    Unknown,
}

// Function to create a vector of StateMode of length l pre-initialized with Unknown
fn mk_unknown_state_mode_vec(l: usize) -> Vec<StateMode> {
    let mut states_mapping: Vec<StateMode> = Vec::new();
    for _i in 0..l {
        states_mapping.push(StateMode::Unknown);
    }
    states_mapping
}

impl HeuristicTrait for Heuristic {
    fn eval<S: SearchSpaceTrait>(&self, state: &State, ss: &S) -> PyResult<Option<f64>> {
        if self.cache_value_in_state {
            let heuristic_cache = state.heuristic_cache.lock().unwrap();
            if let Some(h_value) = heuristic_cache.get(&self.name()) {
                return Ok(*h_value);
            }
        }
        let h_value = {
            if self.hdr.is_some() {
                let h = self.hdr.as_ref().unwrap();
                h.eval(state)
            } else if self.hmax.is_some() {
                let h = self.hmax.as_ref().unwrap();
                h.eval(state)
            } else if self.hcustom.is_some() {
                let h = self.hcustom.as_ref().unwrap();
                h.eval(state)
            } else if self.hrl.is_some() {
                let h = self.hrl.as_ref().unwrap();
                h.eval(state, ss)
            } else {
                Ok(Some(0.0))
            }
        };
        if self.cache_value_in_state {
            let mut heuristic_cache = state.heuristic_cache.lock().unwrap();
            if let Ok(h_value) = h_value {
                heuristic_cache.insert(self.name().to_string(), h_value);
            }
        }
        return h_value;
    }

    /// Evaluates the heuristic for a given state, returning an iterator over the results.
    /// This method is used in non-multiqueue search algorithms
    /// If the heuristic is an HRL, it collects states to evaluate in batches.
    fn eval_gen<'a, I, S: SearchSpaceTrait>(
        &'a self,
        states_iter: I,
        ss: &'a S,
    ) -> PyResult<Box < dyn Iterator<Item = PyResult<(Rc<State>, Option<f64>)>> + 'a>>
    where
        I: Iterator<Item = PyResult<Rc<State>>> + 'a,
    {
        if self.hrl.is_some() {
            let states = states_iter.collect_vec();
            let mut states_mapping = mk_unknown_state_mode_vec(states.len());
            let computed_heuristics = Python::attach(|py| -> PyResult<Vec<f64>> {
                let mut reprs_to_eval: Vec<Py<PyAny>> = Vec::new();
                let mut sym_heuristics_to_eval: Vec<f64> = Vec::new();
                for (i, rstate) in states.iter().enumerate() {
                    if let Ok(state) = rstate {
                        states_mapping[i] = self.mk_state_mode(
                            py,
                            ss,
                            state,
                            &mut reprs_to_eval,
                            &mut sym_heuristics_to_eval,
                        );
                    }
                    // No need to consider the Err case, it is handled in the final
                    // iterator which re-consider the `states` vector
                }
                self.hrl
                    .as_ref()
                    .unwrap()
                    .eval_reprs(py, reprs_to_eval, sym_heuristics_to_eval)
            });
            match computed_heuristics {
                Ok(vc) => Ok(Box::new(
                    states
                        .into_iter()
                        .zip_eq(states_mapping.into_iter())
                        .map(move |(rs, case)| match rs {
                            Ok(state) => match case {
                                StateMode::Cached(x) => Ok((state, x)),
                                StateMode::Error(x) => Err(x),
                                StateMode::ToEval(idx) => Ok((state, Some(vc[idx]))),
                                StateMode::Unknown => {
                                    panic!("This should never happen");
                                }
                            },
                            Err(e) => Err(e),
                        }),
                )),
                Err(e) => Err(e),
            }
        } else {
            return Ok(Box::new(states_iter.map(|state| {
                let state = state?;
                let h_value = self.eval(&state, ss)?;
                Ok((state, h_value))
            })));
        }
    }

    /// Evaluates the heuristic for a given state, returning an iterator over the results.
    /// This method is used in multiqueue search algorithms
    /// If the heuristic is an HRL, it collects states to evaluate in batches.
    fn eval_gen_container<'a, S: SearchSpaceTrait>(
        &'a self,
        states: &'a Vec<StateContainer>,
        ss: &'a S,
    ) -> PyResult<Box < dyn Iterator<Item = PyResult<(usize, Option<f64>)>> + 'a>> {
        if self.hrl.is_some() {
            let mut states_mapping = mk_unknown_state_mode_vec(states.len());
            let computed_heuristics = Python::attach(|py| -> PyResult<Vec<f64>> {
                let mut reprs_to_eval: Vec<Py<PyAny>> = Vec::new();
                let mut sym_heuristics_to_eval: Vec<f64> = Vec::new();
                for (i, cstate) in states.iter().enumerate() {
                    let state = &(cstate.state);
                    states_mapping[i] = self.mk_state_mode(
                        py,
                        ss,
                        state,
                        &mut reprs_to_eval,
                        &mut sym_heuristics_to_eval,
                    );
                }
                self.hrl
                    .as_ref()
                    .unwrap()
                    .eval_reprs(py, reprs_to_eval, sym_heuristics_to_eval)
            });
            match computed_heuristics {
                Ok(vc) => {
                    let mut final_res = Vec::new();
                    for (i, case) in states_mapping.into_iter().enumerate() {
                        match case {
                            StateMode::Cached(x) => final_res.push(Ok((i, x))),
                            StateMode::Error(x) => final_res.push(Err(x)),
                            StateMode::ToEval(idx) => final_res.push(Ok((i, Some(vc[idx])))),
                            StateMode::Unknown => {
                                panic!("This should never happen");
                            }
                        }
                    }
                    Ok(Box::new(final_res.into_iter()))
                }
                Err(e) => Err(e),
            }
        } else {
            return Ok(Box::new(states.iter().enumerate().map(|(i, sc)| {
                let h_value = self.eval(&sc.state, ss)?;
                Ok((i, h_value))
            })));
        }
    }
}
