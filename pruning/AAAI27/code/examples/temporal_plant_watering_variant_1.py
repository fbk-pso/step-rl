from examples import ProblemGenerator
from typing import Iterator, Optional, Tuple, Dict, List, Union
import unified_planning as up
from unified_planning.shortcuts import (
    Problem,
    UserType,
    Object,
    BoolType,
    Fluent,
    IntType,
    DurativeAction,
    InstantaneousAction,
    GT,
    LE,
    GE,
    StartTiming,
    EndTiming,
    Equals,
    FluentExp,
    Int
)
from unified_planning.model.walkers import AnyChecker


def distribute(n_plants, pour, k):
    # Plants alternate between a "top" side and a "bottom" side (see
    # get_variant_two_initial_positions). When n_plants is odd, one side
    # has one more plant than the other. Every pump gets enough water to
    # single-handedly water all the plants on the larger side, so that
    # either side can be fully watered regardless of which pump serves it.
    plants_per_side = -(-n_plants // 2)  # ceil(n_plants / 2)
    amount = pour * plants_per_side

    return [amount] * k

class TemporalPlantWateringGenerator(ProblemGenerator):
	def __init__(self, n_agents: Union[int,Tuple[int,int]], n_pumps: Union[int,Tuple[int,int]], n_plants: Union[int,Tuple[int,int]], grid_size: Union[int,Tuple[int,int]], pour = Union[int,Tuple[int,int]]) -> None:
		super().__init__()
		self._min_n_agents = n_agents[0] if isinstance(n_agents, tuple) else 2
		self._max_n_agents = n_agents[1] if isinstance(n_agents, tuple) else n_agents
		self._min_n_pumps = n_pumps[0] if isinstance(n_pumps, tuple) else 1
		self._max_n_pumps = n_pumps[1] if isinstance(n_pumps, tuple) else n_pumps
		self._min_n_plants = n_plants[0] if isinstance(n_plants, tuple) else 1
		self._max_n_plants = n_plants[1] if isinstance(n_plants, tuple) else n_plants
		self._min_grid_size = grid_size[0] if isinstance(grid_size, tuple) else 5
		self._max_grid_size = grid_size[1] if isinstance(grid_size, tuple) else grid_size
		self._min_pour = pour[0] if isinstance(pour, tuple) else 1
		self._max_pour = pour[1] if isinstance(pour, tuple) else pour

		assert self._max_n_agents <= self._min_grid_size**2, "Too many agents for the grid size"
		assert self._max_n_pumps <= (self._min_grid_size-3)*4, "Too many pumps for the grid size"
		assert self._max_n_plants <= self._min_grid_size**2, "Too many plants for the grid size"

		self._max_water_reserve = max(1, self._max_pour*self._max_n_plants)
		self._domain = self._build_domain()

	def _build_domain(self) -> up.model.Problem:
		domain = Problem("TemporalPlantWatering")

		#Setting up Types
		Agent = UserType("Agent")
		Pump = UserType("Pump")
		Plant = UserType("Plant")

		# boolean fluents
		handfree = Fluent("handfree", BoolType(), a=Agent)
		agent_has = Fluent("agent_has", a=Agent, t=Pump)
		used = Fluent("used", BoolType(), t=Pump)
		free = Fluent("free", BoolType(), t=Pump)
		pump_opened = Fluent("pump_opened", BoolType(), t=Pump)
		pump_closed = Fluent("pump_closed", BoolType(), t=Pump)
		# numeric fluents
		agent_x = Fluent("agent_x", IntType(1, self._max_grid_size), a=Agent) # x coordinates of the location for agent
		agent_y = Fluent("agent_y", IntType(1, self._max_grid_size), a=Agent) # y coordinates of the location for agent
		plant_x = Fluent("plant_x", IntType(1, self._max_grid_size), p=Plant) # x coordinate of the location for plant
		plant_y = Fluent("plant_y", IntType(1, self._max_grid_size), p=Plant) # x coordinate of the location for plant
		tap_x = Fluent("tap_x", IntType(1, self._max_grid_size), t=Pump) # x coordinate of the location for pump
		tap_y = Fluent("tap_y", IntType(1, self._max_grid_size), t=Pump) # y coordinate of the location for pump
		poured = Fluent("poured", IntType(0, self._max_pour), p=Plant) # The amount of water poured to the plant so far
		water_reserve = Fluent("water_reserve", IntType(0, self._max_water_reserve), t=Pump) # The amount of water available in the pump
		# constants
		maxx = Fluent("maxx", IntType(1, self._max_grid_size))
		minx = Fluent("minx", IntType(1, self._max_grid_size))
		maxy = Fluent("maxy", IntType(1, self._max_grid_size))
		miny = Fluent("miny", IntType(1, self._max_grid_size))

		domain.add_fluent(handfree, default_initial_value=True)
		domain.add_fluent(agent_has, default_initial_value=False)
		domain.add_fluent(used, default_initial_value=False)
		domain.add_fluent(free, default_initial_value=True)
		domain.add_fluent(pump_opened, default_initial_value=False)
		domain.add_fluent(pump_closed, default_initial_value=True)
		domain.add_fluent(agent_x, default_initial_value=1)
		domain.add_fluent(agent_y, default_initial_value=1)
		domain.add_fluent(plant_x, default_initial_value=1)
		domain.add_fluent(plant_y, default_initial_value=self._max_grid_size)
		domain.add_fluent(tap_x, default_initial_value=1)
		domain.add_fluent(tap_y, default_initial_value=1)
		domain.add_fluent(maxx, default_initial_value=self._max_grid_size)
		domain.add_fluent(minx, default_initial_value=1)
		domain.add_fluent(maxy, default_initial_value=self._max_grid_size)
		domain.add_fluent(miny, default_initial_value=1)
		domain.add_fluent(poured, default_initial_value=0)
		domain.add_fluent(water_reserve, default_initial_value=0)

		# Move an agent to a neighboring location
		move_right = InstantaneousAction('move_right', a=Agent)
		a = move_right.parameter('a')
		move_right.add_precondition(handfree(a))
		move_right.add_precondition(LE(agent_x(a) + 1, maxx)) 
		move_right.add_increase_effect(agent_x(a), 1)

		move_left = InstantaneousAction('move_left', a=Agent)
		a = move_left.parameter('a')
		move_left.add_precondition(handfree(a))
		move_left.add_precondition(GE(agent_x(a) - 1, minx))
		move_left.add_decrease_effect(agent_x(a), 1)

		move_up = InstantaneousAction('move_up', a=Agent)
		a = move_up.parameter('a')
		move_up.add_precondition(handfree(a))
		move_up.add_precondition(LE(agent_y(a) + 1, maxy))
		move_up.add_increase_effect(agent_y(a), 1)

		move_down = InstantaneousAction('move_down', a=Agent)
		a = move_down.parameter('a')
		move_down.add_precondition(handfree(a))
		move_down.add_precondition(GE(agent_y(a) - 1, miny))
		move_down.add_decrease_effect(agent_y(a), 1)

		move_right_with_pump = InstantaneousAction('move_right_with_pump', a=Agent, t=Pump)
		a = move_right_with_pump.parameter('a')
		t = move_right_with_pump.parameter('t')
		move_right_with_pump.add_precondition(agent_has(a,t))
		move_right_with_pump.add_precondition(pump_closed(t))
		move_right_with_pump.add_precondition(LE(agent_x(a) + 1, maxx)) 
		move_right_with_pump.add_increase_effect(agent_x(a), 1)

		move_left_with_pump = InstantaneousAction('move_left_with_pump', a=Agent, t=Pump)
		a = move_left_with_pump.parameter('a')
		t = move_left_with_pump.parameter('t')
		move_left_with_pump.add_precondition(agent_has(a,t))
		move_left_with_pump.add_precondition(pump_closed(t))
		move_left_with_pump.add_precondition(GE(agent_x(a) - 1, minx))
		move_left_with_pump.add_decrease_effect(agent_x(a), 1)

		move_up_with_pump = InstantaneousAction('move_up_with_pump', a=Agent, t=Pump)
		a = move_up_with_pump.parameter('a')
		t = move_up_with_pump.parameter('t')
		move_up_with_pump.add_precondition(agent_has(a,t))
		move_up_with_pump.add_precondition(pump_closed(t))
		move_up_with_pump.add_precondition(LE(agent_y(a) + 1, maxy))
		move_up_with_pump.add_increase_effect(agent_y(a), 1)

		move_down_with_pump = InstantaneousAction('move_down_with_pump', a=Agent, t=Pump)
		a = move_down_with_pump.parameter('a')
		t = move_down_with_pump.parameter('t')
		move_down_with_pump.add_precondition(agent_has(a,t))
		move_down_with_pump.add_precondition(pump_closed(t))
		move_down_with_pump.add_precondition(GE(agent_y(a) - 1, miny))
		move_down_with_pump.add_decrease_effect(agent_y(a), 1)

		# Take the water pump
		take_pump = InstantaneousAction('take_pump', a=Agent, t=Pump)
		a = take_pump.parameter('a')
		t = take_pump.parameter('t')
		take_pump.add_precondition(handfree(a))
		take_pump.add_precondition(free(t))
		take_pump.add_precondition(Equals(tap_x(t), agent_x(a)))
		take_pump.add_precondition(Equals(tap_y(t), agent_y(a)))
		take_pump.add_effect(agent_has(a,t), True)
		take_pump.add_effect(handfree(a), False)
		take_pump.add_effect(free(t), False)
		take_pump.add_effect(used(t), True)

		# Drop the water pump
		drop_pump = InstantaneousAction('drop_pump', a=Agent, t=Pump)
		a = drop_pump.parameter('a')
		t = drop_pump.parameter('t')
		drop_pump.add_precondition(agent_has(a,t))
		drop_pump.add_precondition(Equals(tap_x(t), agent_x(a)))
		drop_pump.add_precondition(Equals(tap_y(t), agent_y(a)))
		drop_pump.add_effect(agent_has(a,t), False)
		drop_pump.add_effect(handfree(a), True)
		drop_pump.add_effect(free(t), True)
		drop_pump.add_effect(used(t), False)

		# Open the water pump
		open_water_pump = DurativeAction('open_water_pump', a=Agent, t=Pump)
		a = open_water_pump.parameter('a')
		t = open_water_pump.parameter('t')
		open_water_pump.set_fixed_duration(10)
		open_water_pump.add_condition(StartTiming(), Equals(tap_x(t), agent_x(a)))
		open_water_pump.add_condition(StartTiming(), Equals(tap_y(t), agent_y(a)))
		open_water_pump.add_condition(StartTiming(), handfree(a))
		open_water_pump.add_condition(StartTiming(), used(t))
		open_water_pump.add_effect(StartTiming(), pump_opened(t), True)
		open_water_pump.add_effect(StartTiming(), pump_closed(t), False)
		open_water_pump.add_effect(StartTiming(), handfree(a), False)
		open_water_pump.add_effect(EndTiming(), pump_opened(t), False)
		open_water_pump.add_effect(EndTiming(), pump_closed(t), True)
		open_water_pump.add_effect(EndTiming(), handfree(a), True)

		# Pour one unit of water
		pour = InstantaneousAction('pour', a=Agent, t=Pump, p=Plant)
		a = pour.parameter('a')
		t = pour.parameter('t')
		p = pour.parameter('p')
		pour.add_precondition(pump_opened(t))
		pour.add_precondition(Equals(plant_x(p), agent_x(a)))
		pour.add_precondition(Equals(plant_y(p), agent_y(a)))
		pour.add_precondition(GT(water_reserve(t), 0))
		pour.add_precondition(agent_has(a,t))
		pour.add_increase_effect(poured(p), 1)
		pour.add_decrease_effect(water_reserve(t), 1)

		domain.add_actions([move_right, move_left, move_up, move_down, move_right_with_pump, move_left_with_pump, move_up_with_pump, move_down_with_pump, take_pump, drop_pump, open_water_pump, pour])

		for i in range(self._max_n_agents):
				a = Object(f"a{i}", Agent)
				domain.add_object(a)
		for i in range(self._max_n_pumps):
				t = Object(f"t{i}", Pump)
				domain.add_object(t)
		for i in range(self._max_n_plants):
				p = Object(f"p{i}", Plant)
				domain.add_object(p)
		
		return domain

	def domain(self) -> up.model.Problem:
		return self._domain

	def size(self) -> Optional[int]:
		size = 0
		for grid_size in range(self._min_grid_size, self._max_grid_size+1):
			for n_agents in range(self._min_n_agents, self._max_n_agents+1):
				for n_pumps in range(self._min_n_pumps, self._max_n_pumps+1):
					for n_plants in range(self._min_n_plants, self._max_n_plants+1):
						for pour in range(self._min_pour, self._max_pour+1):
							size += 1
		return size
	
	def get_standard_initial_positions(self, grid_size, agents, pumps, plants): # standard positions refer to benchmark of Micheli et al. (ICAPS 2026)
		initial_positions = {}
		agent_x = self._domain.fluent("agent_x")
		agent_y = self._domain.fluent("agent_y")
		tap_x = self._domain.fluent("tap_x")
		tap_y = self._domain.fluent("tap_y")
		plant_x = self._domain.fluent("plant_x")
		plant_y = self._domain.fluent("plant_y")

		for i, a in enumerate(agents): # from bottom-left to top-left, then to the next column, and so on
			initial_positions[agent_x(a)] = Int(i // grid_size + 1)
			initial_positions[agent_y(a)] = Int(i % grid_size + 1)
		for i, p in enumerate(plants): # from top-left to top-right, then to the next column, and so on
			initial_positions[plant_x(p)] = Int(i % grid_size + 1)
			initial_positions[plant_y(p)] = Int(grid_size - (i // grid_size))
		for i,t in enumerate(pumps): # from position (3,3) to the right, then from (3,2) to the right, and so on (bottom-right corner)
			initial_positions[tap_x(t)] = Int(i % (grid_size-2) + 3)
			initial_positions[tap_y(t)] = Int(3 - (i // (grid_size-2)))
		return initial_positions

	def get_variant_one_initial_positions(self, grid_size, agents, pumps, plants):
		# Same as get_standard_initial_positions, except for plant placement.
		# Plants alternate between two growing sequences instead of filling
		# the grid one-after-the-other from the top-left:
		#   - even-indexed plants (0, 2, 4, ...) grow from the top-left
		#     corner, exactly like the standard layout;
		#   - odd-indexed plants (1, 3, 5, ...) grow from the bottom-right
		#     corner, mirroring (specularly) the position of the plant that
		#     came two slots before it.
		# So: plant 0 is top-left, plant 1 is bottom-right, plant 2 sits next
		# to plant 0, plant 3 sits next to plant 1 (specularly), and so on.
		initial_positions = {}
		agent_x = self._domain.fluent("agent_x")
		agent_y = self._domain.fluent("agent_y")
		tap_x = self._domain.fluent("tap_x")
		tap_y = self._domain.fluent("tap_y")
		plant_x = self._domain.fluent("plant_x")
		plant_y = self._domain.fluent("plant_y")

		for i, a in enumerate(agents): # from bottom-left to top-left, then to the next column, and so on
			initial_positions[agent_x(a)] = Int(1)
			initial_positions[agent_y(a)] = Int(1)
		for i, p in enumerate(plants):
			j = i // 2
			if i % 2 == 0:
				# grows from the top-left corner, same as the standard layout
				x = j % grid_size + 1
				y = grid_size - (j // grid_size)
			else:
				# grows from the bottom-right corner, specular to the
				# top-left sequence at the same slot j
				x = grid_size - (j % grid_size)
				y = 1 + (j // grid_size)
			initial_positions[plant_x(p)] = Int(x)
			initial_positions[plant_y(p)] = Int(y)
		for i,t in enumerate(pumps): # from position (4,4) to the right, then from (4,3) to the right, and so on (bottom-right corner)
			initial_positions[tap_x(t)] = Int(i % (grid_size-3) + 4)
			initial_positions[tap_y(t)] = Int(4 - (i // (grid_size-3)))
		return initial_positions

	def _get_problem_items(self, grid_size, n_agents, n_pumps, n_plants, pour) -> Tuple[Dict["up.model.FNode", "up.model.FNode"], List["up.model.Object"], List["up.model.FNode"]]:
		poured = self._domain.fluent("poured")
		water_reserve = self._domain.fluent("water_reserve")
		maxx = self._domain.fluent("maxx")
		maxy = self._domain.fluent("maxy")

		agents_objects = [self._domain.object(f"a{i}") for i in range(n_agents)]
		pumps_objects = [self._domain.object(f"t{i}") for i in range(n_pumps)]
		plants_objects = [self._domain.object(f"p{i}") for i in range(n_plants)]
		objects = agents_objects + pumps_objects + plants_objects

		goals = []
		for i in range(n_plants):
			goals.append(Equals(poured(self._domain.object(f"p{i}")), pour))

		initial_values = {}
		c = AnyChecker(lambda x: x.is_object_exp() and x.object() not in objects)
		for k, v in self._domain.initial_values.items():
			if c.any(k):
				continue
			initial_values[k] = v
		initial_values[FluentExp(maxx)] = Int(grid_size)
		initial_values[FluentExp(maxy)] = Int(grid_size)
		distributed_water_reserve = distribute(n_plants, pour, n_pumps)
		for i in range(n_pumps):
			o = self._domain.object(f"t{i}")
			initial_values[water_reserve(o)] = Int(distributed_water_reserve[i])
		initial_positions = self.get_variant_one_initial_positions(grid_size, agents_objects, pumps_objects, plants_objects)	
		# initial_positions = self.get_standard_initial_positions(grid_size, agents_objects, pumps_objects, plants_objects)	

		initial_values = {**initial_values, **initial_positions}

		return initial_values, objects, goals

	def get_problems(self) -> Iterator[Tuple[Dict["up.model.FNode", "up.model.FNode"], List["up.model.Object"], List["up.model.FNode"]]]:		
		for grid_size in range(self._min_grid_size, self._max_grid_size+1):
			for n_agents in range(self._min_n_agents, self._max_n_agents+1):
				for n_pumps in range(self._min_n_pumps, self._max_n_pumps+1):
					for n_plants in range(self._min_n_plants, self._max_n_plants+1):
						for pour in range(self._min_pour, self._max_pour+1):
							yield self._get_problem_items(grid_size, n_agents, n_pumps, n_plants, pour)

	def get_problem(self, grid_size, n_agents, n_pumps, n_plants, pour) -> Problem:
		problem = self.domain().clone()
		problem.all_objects.clear()
		init, objects, goals = self._get_problem_items(grid_size, n_agents, n_pumps, n_plants, pour)
		for o in objects:
			problem.add_object(o)
		for k, v in init.items():
			problem.set_initial_value(k, v)
		for g in goals:
			problem.add_goal(g)
		
		return problem

	def dump_problem_params(self, filename: str):
		with open(filename, "w") as f:
			for grid_size in range(self._min_grid_size, self._max_grid_size+1):
				for n_agents in range(self._min_n_agents, self._max_n_agents+1):
					for n_pumps in range(self._min_n_pumps, self._max_n_pumps+1):
						for n_plants in range(self._min_n_plants, self._max_n_plants+1):
							for pour in range(self._min_pour, self._max_pour+1):
								f.write(f"{grid_size}, {n_agents}, {n_pumps}, {n_plants}, {pour}\n")

# problem.add_quality_metric(up.model.metrics.MinimizeSequentialPlanLength()) # shortest possible plan
# generator = TemporalPlantWateringGenerator((2,2), (1,1), (1,5), (10,15), (1,5))

# def generate_problem(grid_size, n_agents, n_pumps, n_plants, pour, water_reserve):
#     return generator.get_problem(grid_size, n_agents, n_pumps, n_plants, pour, water_reserve)