# Reactive Flows On Graphs — POC

A Julia framework for simulating **reactive flow systems on graphs**: species (particles, cells, continuous concentrations) flow between compartments (states) and undergo reactions governed by configurable rules.

---

## Concepts

The simulation follows a three-step loop each timestep:

1. **Allocate** — distribute species from pools to rules, respecting stoichiometry and priority weights.
2. **Apply** — execute each rule against its allocated species, computing what is produced and consumed.
3. **Transition** — redistribute species between states according to a transition matrix.

### Species

A species is a named entity with an associated numeric type:

| Type constant | Julia type | Meaning |
|---|---|---|
| `Continuous` | `Float64` | Continuous concentration |
| `Discrete` | `Int64` | Integer particle count |
| `MassActionContinuous` | `<: Real` | Continuous mass-action kinetics |
| `MemoryInt` | `Integer` | Discrete with carry-over memory |
| `Agents` | `Vector{AbstractAgent}` | Individual agent objects |

### Pools and MultiPools

A `Pool{T,N}` holds an `N`-dimensional array of type `T` for a single species type.

A **MultiPool** (`ArrayPartition` of pools) groups all pools for a location. The simulation maintains a vector of MultiPools — one per state.

### States

A `StateDesc` records for each compartment:
- which MultiPools it can draw from and produce into (`multi_pools`)
- which rules act on it (`rules`) and their allocation strategies
- per-rule priority weights for allocation and production

### Rules

Rules model reactions or transformations. The main hierarchy:

| Type | Description |
|---|---|
| `ReactiveRule{Continuous}` | Proportional (linear flow) rule |
| `ReactiveRule{MassActionContinuous}` | Mass-action kinetics: rate ∝ ∏ concentrationsˢᵗᵒⁱᶜʰ |
| `ReactiveRule{Integer}` | Discrete reaction with a time-delay queue |
| `ReactiveRule{MemoryInt}` | Discrete with accumulated carry-over |
| `GeneralReactiveRule{T, Function}` | Arbitrary function as rate/effect |
| `ReactiveRuleGroup` | A group of rules applied together |
| `TimeDelayedRule` | Wraps another rule; uses historical allocations |

Every rule has `input` and `output` fields (stoichiometry as `ArrayPartition`) plus a rate `k`.

### System

```
System
 ├── multi_pools  — current state of all pools
 ├── rules        — list of AbstractRule
 ├── species      — list of Species
 ├── states       — list of StateDesc
 ├── transitions  — function (system, dt) → transition matrix
 └── cache        — pre-computed data from init_system!
```

A `SystemOfSystems` wraps multiple `System` objects that share a common pool array.

---

## Source Files

### Core engine

| File | Purpose |
|---|---|
| [src/rf.jl](src/rf.jl) | Entry point; loads all modules in order |
| [src/rf_types.jl](src/rf_types.jl) | All abstract and concrete type definitions |
| [src/rf_preproc.jl](src/rf_preproc.jl) | Pre-processing: builds stoichiometry matrices, weight tables, masks |
| [src/rf_alloc.jl](src/rf_alloc.jl) | Allocation: distributes pool contents to rules; strategies `:prealloc_min`, `:prealloc_all`, `:alloc_all` |
| [src/rf_rules.jl](src/rf_rules.jl) | Rule application: computes produced/used from allocated; implements mass-action, discrete queue, time-delay |
| [src/rf_trans.jl](src/rf_trans.jl) | Transition: moves species between states via a probability matrix; handles continuous, discrete, and agent pools |
| [src/rf_init.jl](src/rf_init.jl) | `init_system!`: populates system cache from type definitions |
| [src/rf_utils.jl](src/rf_utils.jl) | `rf_step!` (one simulation step), helper constructors (`make_rule`, `make_trans_mtx`, …) |
| [src/rf_solver.jl](src/rf_solver.jl) | Two solvers: `:simple` (fixed-Δt loop) and `:advanced` (ODE via DifferentialEquations.jl) |

### DSL

| File | Purpose |
|---|---|
| [src/rf_pi_dsl.jl](src/rf_pi_dsl.jl) | Declarative model-building DSL (`def_species`, `def_multi_pools`, `def_rule`, `apply_rule`, `def_state`, `def_transition`, `def_system`, `make_systems`) and a pattern/mask matching mini-language |

### Rule library

| File | Purpose |
|---|---|
| [src/rf_rule_lib.jl](src/rf_rule_lib.jl) | Ready-made rules: `rule_tensor_diffuse`, `rule_tensor_reactive_kinetics`, `rule_hill_dynamic`, `rule_inject`, `rule_const_prod`, `rule_cond_action_args`, pool-copy and pool-operation rules |

### Agents

| File | Purpose |
|---|---|
| [src/rf_agents.jl](src/rf_agents.jl) | Agent-based extensions: `SphereShape`, `AgentWithSystemAndShape`, movement rules (`agent_move`), contact-based signaling (`agent_gather_exposed_spec`), event system |

### Math and utilities

| File | Purpose |
|---|---|
| [src/rf_math.jl](src/rf_math.jl) | Math helpers: `sigmoid`, Hill kinetics (`hill_act`, `hill_inh`), vector/column normalization, `CartesianIndex` arithmetic, spatial clipping |
| [src/rf_func.jl](src/rf_func.jl) | Functional utilities: `partial`, `reduced`, `select_keys`, `as_func` |
| [src/rf_filters.jl](src/rf_filters.jl) | Spatial filter helpers (Laplacian, `mask_smooth!` for diffusion) |
| [src/big_array_partition.jl](src/big_array_partition.jl) | `BigArrayPartition` — an `ArrayPartition` variant for large pool counts (≥ 500 pools) |

### Probabilistic inference

| File | Purpose |
|---|---|
| [src/rf_prob.jl](src/rf_prob.jl) | Gen.jl integration: `rf_prob_model` (generative model over simulation trajectories), `do_inference_agent_model` (importance resampling) |

### Cellular Potts Model (CPM)

| File | Purpose |
|---|---|
| [src/rf_cpm.jl](src/rf_cpm.jl) | CPM integration: `CPMShape`, `rule_agent_cpm_iterate`, bridges between agent shapes and CPM grid |
| [src/rf_cpm/](src/rf_cpm/) | CPM sub-modules: `DiceSets`, `Grids`, `GridModels`, `Constraints`, `Stats`, `Vizs` |

### Visualization

| File | Purpose |
|---|---|
| [src/rf_plot.jl](src/rf_plot.jl) | Plotting helpers (GLMakie-based) |

### Optimization

| File | Purpose |
|---|---|
| [src/rf_optimize.jl](src/rf_optimize.jl) | `minimize_shapes_intersections`: resolves overlapping agent shapes using a potential-energy minimization (Optim.jl) |

---

## Models

### [models/h-model.jl](models/h-model.jl)

A Cellular Potts Model simulation of cells with receptor dynamics. Each `Cell` carries receptors and a state dictionary. Concentration fields (`vaxes`) are stored as `Grid{Float64, N}`. Reactions are defined as matrices mapping reactants/products to concentration grids. The model uses GLMakie for live visualization.

---

## Simulation Flow

```
init_system!(system)           # build cache (reqs, weights, masks, rule states)

sol = init_solver(Val{:simple},
        system = system,
        tspan  = (0., 10.),
        ts     = 0.1)

solve!(sol)                    # runs rf_step! for each timestep:
                               #   allocate(...)   → allocated, allocated_per_mpool
                               #   apply!(...)     → updates multi_pools in place
                               #   transition!(...)→ moves species between states
```

### Solvers

**`:simple`** — constant-Δt stepping; stores snapshots of pools at each timestep.

**`:advanced`** — identifies continuous-valued pools, wraps the system derivative in an `ODEProblem`, and integrates using `AutoTsit5(Rosenbrock23())` (or any user-supplied algorithm). Discrete/agent pools are still stepped manually.

---

## DSL Quick Example

```julia
include("src/rf.jl")

new_ctx()

# Define species
def_species(type = Continuous, names = [:S, :E, :I, :R])

# Define spatial pools (compartments)
def_multi_pools(names = [(:place, 1), (:place, 2)])

# Define reactions
def_rule(ns = :SE_to_E, params = [1,:S, 1,:I, (:->, 0.9), 1,:E])
def_rule(ns = :E_to_I,  params = [1,:E,            (:->, 0.3), 1,:I])
def_rule(ns = :I_to_R,  params = [1,:I,            (:->, 0.03), 1,:R])

# Create states and attach rules
def_state(ns = :s1, alloc_prod_multi_pools = [(:place, 1)])
def_state(ns = :s2, alloc_prod_multi_pools = [(:place, 2)])

apply_rules(rules = [:SE_to_E, :E_to_I, :I_to_R], states = [(rep_any,)])

# Constant transition matrix (no movement between states)
def_trans_mtx(trans_mtx = [])
def_transition(args = [(rep_any,) => :default])

def_system()

systems_info = make_systems(CUR_CTX)
system = get_system(systems_info, :default)

# Set initial conditions and solve
sol = init_solver(Val{:simple}, system = system, tspan = (0., 100.), ts = 0.5)
solve!(sol)
```

---

## Dependencies

- `DifferentialEquations.jl` — ODE integration (`:advanced` solver)
- `RecursiveArrayTools.jl` — `ArrayPartition` for heterogeneous pool arrays
- `SparseArrays`, `LinearAlgebra`, `StaticArrays` — numerical foundations
- `Distributions.jl` — stochastic transitions (Multinomial sampling)
- `Lazy.jl` — lazy sequences used in the DSL
- `Chain.jl` — pipeline operator
- `NearestNeighbors.jl` — spatial search for agent interactions
- `Optim.jl` — shape intersection minimization
- `Gen.jl` *(optional)* — probabilistic inference (`rf_prob.jl`)
- `GLMakie.jl` *(optional)* — visualization (`rf_plot.jl`, model scripts)
- `LocalFilters.jl` *(optional)* — Laplacian convolution for diffusion rules
