# MULTI-DRONE AREA COVERAGE

Elia Mirafiori VR537643

[elia.mirafiori@studenti.univr.it](mailto:elia.mirafiori@studenti.univr.it)

## INTRODUCTION

This project tries to compare different approaches with multiple drones to cover area in a defined region. The main goal is to verify if it is possible to implement an advanced approach, like Ergodic and MARL, and make them perform better than a heuristic method such as Voronoi. Another important task that I wanted to cover is Battery Management, this is a real-world problem that has to be defined and scoped; with this project I've tried to implement a Battery Management Policy to see how each method differ to the others in a battery drain scenario.
Due to hardware limitations, I had to build a Light Simulation Engine, based on `MuJoCo`, that allowed me to test and verify existing coverage methods.
This Light Simulation Engine has been developed with the use of Generative AI, meanwhile the approaches tested have been implemented taking as a reference their online explanations.

## LIGHT SIMULATION ENGINE

The Light Simulation Engine uses the `MuJoCo` physics engine and allows me to focus on the world settings.
In this way, I've been able to tune different parameters such as the drone's tech specifications (dimension, weight, etc.), sensors equipped by the drone and its specs (stereo camera, FOV, etc.), battery usage (idle battery drain, movement battery drain, recharging time, etc.).
Fine tuning these parameters allowed me to verify and test different hypotheses that arose during the development of coverage approaches. An example: In the Battery Management Scenario I've noticed that the approaches that did not manage the battery were performing better compared to ones managing it, so I fine tuned the world parameters to adjust this behavior and make it as realistic as possible.

## CODEBASE

The overall codebase is distributed across four files, the logic behind it is to allow researchers to focus just on the coverage algorithms instead of the simulation engine, and to allow them to fine tune world parameters for different tests.
Since I work on different PCs, I decided to make this project as portable as possible across different Operative Systems. To do so, I developed a `Dockerfile` and set up a few commands to run it on any PC that has Docker installed and a GPU.

## SCENARIOS

In order to see how different algorithms behave in different conditions, I prepared two different scenarios:

1. `NORMAL`: in this scenario there is no battery drain, so Battery Management is not necessary. It's used to see how the algorithms cover the area in a region, how much time do they take, and how they distribute workload between drones.
2. `BATTERY`: in this scenario there is battery drain, so Battery Management is necessary. Here the maps present two docking pads, where drones must fly over and park in order to charge their batteries. Here the algorithms are wrapped by a Battery Management Policy, this policy is the same for each algorithm, in this way there are no bias caused by it and the performance is bounded to the algorithm itself.

## MAPS

To test the performance of every approach, different maps are needed. In the codebase there is a utility function that allows researchers to generate N maps with different shapes and save them locally. These maps have also M obstacles, this modifier allows researchers to see how an algorithm behaves with obstacles.

## ALGORITHMS

The implemented approaches are now explained below. It's important to know that the Light Simulation Engine hosts the `Uncertainty Map`. This is the belief map that drones share when they are near enough to each other, they share what they have explored, what they are somehow sure to have seen, and what they are missing to explore. Then, a max pool operation is performed and that is the resulting `Uncertainty Map` at each simulation step.

**NOTE**: for each cell a value between `1` and `0` is assigned, `1` if it is completely unexplored, `0` if it is surely explored.

### PATROL

The Patrol algorithm uses a very simple logic.
A drone that uses this approach, keeps the previous assigned target by checking the following conditions:

- The current target is far enough to not be within the drone's camera FOV
- The nearest cell from the drone to reach the target is free from other drones
- The uncertainty of the nearest cell is above the 0.25 threshold, meaning it has not been visited before by any drone

Otherwise, the drone updates its target by following logic:

- It searches from all the cells the ones that have not been visited, these cells become the candidates cells
- It computes the distances from its position to the candidates cells
- If there are cells with the same distances, a tie breaker is used to select one of them in order to not stall
- It computes the distance from its position to the other drones in range
- Both of the computed distances are used to compute a score assigned to the candidates
- The candidates with the higher score is then selected as the new target

### VORONOI

The Voronoi algorithm applies the Voronoi diagram to the map. Each region is assigned to a drone and computed at every step, in this way it's possible to distribute the workload in an efficient way if an event (a drone fails, a drone drains its battery, etc.) occurs during the area coverage.

A drone using this approach follows this logic:

- It computes the distance from its position to all the map cells
- It computes the distance from its position to all the other drones
- It takes both the previous distances to define its coverage zone in the map by comparing the cells distances with the drones distances
- After defining its coverage zone, it computes the centroid of the zone and applies a small hysteresis
- All of these data are then used to compute the sweep points to cover, like an oscillation to cover the area around a target cell.

### FRONTIER

The Frontier algorithm is an attempt to apply Information Gain to the Area Coverage task. It's one of the best performing algorithms among the one tested in this project.

A drone using this approach follows this sequence of steps:

- It retrieves the unexplored cells by keeping the cells with an uncertainty above the 0.25 threshold
- It retrieves the unexplored cells by keeping the cells with an uncertainty above the 0.25 threshold
- It extracts the indices of the unvisited cells and, when more than 80 exist, applies a small seeded jitter to break uncertainty ties across the arena and subsamples the top 80 candidates to keep the subsequent distance computations lightweight
- It computes the distances from the candidates cells to the free cells
- It computes the distances from the candidates cells to the free cells
- It computes the Information Gain value from the distances cells and the free unexplored cells
- It computes the distances from the drone to the candidates cells
- It computes a momentum taking into account the distances from the candidates cells to the target cell
- It computes a penalty based on the distance from the drone to the other drones
- In the end, it computes a utility value that expresses how useful is taking a specific target by combining all the previous data

### ERGODIC

The Ergodic algorithm is one of the most complex ones, since it uses Advanced Information Gain methods. The one used in this project computes the next 3D waypoint using Spectral Multiscale Coverage.

A drone using this approach does:

- It computes the arena bounding box to normalize coordinates into [0, 1]^2
- It builds target probability distribution from unvisited cells
- It projects the target density onto the Fourier basis to get the target coefficients
- It updates drones' trajectory statistics
- It computes the spatial gradient of the ergodic metric at the drone's position
- It computes the safe waypoint that is the step along the negative gradient to reduce the ergodic metric

### CTDE MAPPO (RL)

The Centralized Training - Decentralized Execution Multi-Agent Proximal Policy Optimization algorithm leverages Reinforcement Learning to address the Area Coverage task with multiple drones. Unlike the heuristic approaches, which rely on fixed rules and an external Battery Management wrapper, MAPPO trains a single neural policy capable of jointly handling area exploration, inter-drone coordination, and charging station contention. During training, a Centralized Critic accesses the full global state of the swarm to accurately evaluate multi-agent credit assignment. During execution, each drone runs a shared Decentralized Actor independently using only its local belief data and messages from peers within communication range.

A drone using this approach follows this sequence of steps:

- It builds a scale-invariant and shape-invariant local observation vector (`38` features) combining its normalized kinematics (position, velocity, altitude, wall distance), battery level, charging status, and fraction of locally explored free cells
- It augments the observation with charging station telemetry for each pad, including relative position, obstacle-aware A* path distance, estimated return energy, and the number of peers currently docked or inbound
- It aggregates local spatial awareness across `8` angular sectors around the drone, computing the mean cell uncertainty (using the `0.25` exploration threshold) and peer proximity density in each direction, along with its normalized drone ID to break symmetry during pad contention
- It passes the observation through the shared Actor network to select one of `11` discrete tactical macro-actions:
  - **Explore** (`8` directional actions): selects the highest-scoring unvisited cell inside the chosen angular sector and projects it safely away from walls and obstacles
  - **Standoff Hover** (`1` action): holds position at cruise altitude to minimize velocity-based battery drain while waiting for an occupied charging pad to clear
  - **Return-To-Base** (`2` actions): routes toward Pad `0` or Pad `1` at cruise altitude and descends to land once above the pad
- It converts the selected macro-action into a 3D target waypoint passed to the flight controller

To train the policy across randomized arena shapes, obstacle layouts, and both `NORMAL` and `BATTERY` scenarios, the Centralized Critic evaluates a `54`-dimensional global state (combining the local observation with global combined coverage and the battery/charging status of all drones) using Generalized Advantage Estimation (GAE). The reward function balances fast exploration with fleet survival by rewarding newly discovered free cells, granting a completion bonus at `99.8%` coverage, and penalizing battery depletion crashes, pad camping above `95%` charge, and hovering over already occupied pads.

## RESULTS

### EXPERIMENTAL SETUP AND REAL-WORLD CONTEXT

To evaluate all approaches under controlled yet varied conditions, each algorithm was tested across 14 randomized 2D planar maps (`20 m × 20 m`, discretized into a `40 × 40` grid of `1,600` cells) spanning 7 distinct arena topologies (`square`, `circle`, `ellipse`, `u_shape`, `l_shape`, `ring`, and `cross`, two instances per shape) with `2` to `6` internal `hard` obstacles. Every simulation ran with `4` drones over a maximum horizon of `5,000` physics steps (`50.0 s` at `dt = 0.01 s`), using `99.8%` combined coverage as the task completion threshold.

From an engineering and real-world deployment perspective, this planar waypoint architecture reflects typical industrial computer vision tasks, such as precision agriculture, solar-panel inspection, and indoor warehouse monitoring—where drones scan flat surfaces using downward-facing stereo cameras. While outdoor open-field missions can rely on GPS for global positioning, GPS becomes inaccurate or completely unavailable in indoor and obstructed environments due to signal attenuation and multipath interference. In those conditions, localization must instead rely on visual odometry and environmental landmarks or structural reference objects (such as fences, walls, or perimeter boundaries) to anchor the shared `Uncertainty Map`. Across all tested methods, high-level planning is decoupled from low-level flight control: each planner outputs 3D waypoints (`[x, y, z]`) tracked by the drone's PD controller.

For collision avoidance, static safety is enforced uniformly across all planners: candidate waypoints are projected outside a `1.3 m` safety buffer around obstacles and arena walls (`apply_obstacle_clearance`), and an A* grid router (`0.55 m` wall clearance) guides drones around concave corners in `hard`-wall arenas without crashing. Inter-drone separation, on the other hand, is handled implicitly at the planning layer, through spatial partitioning (`Voronoi`), peer-proximity penalties (`Patrol`, `Frontier`, `MAPPO`), or repulsive trajectory statistics (`Ergodic`), rather than a dedicated low-level velocity-obstacle controller.

![Figure 1: Benchmark Arena Topologies, Dynamic Voronoi Partitioning, and A* Corner Routing](assets/fig1_arena_topologies_and_voronoi.png)
*Figure 1: Overview of the seven 20 m × 20 m benchmark topologies on a 40 × 40 grid (left) and dynamic 4-drone Voronoi partitioning with A\* concave wall routing vs. straight-line Euclidean return distance in a hard-wall U-shape arena (right).*

### NORMAL SCENARIO

In the `NORMAL` scenario (`no_battery`), drones operate without energy drain, isolating pure spatial exploration efficiency, workload distribution, and convergence speed. Because battery management is inactive, the `battery_*` wrapped policies behave identically to their base counterparts:

| Algorithm | Mean Coverage (%) | Completed Maps ($\ge 99.8\%$) | Mean Steps | Min / Max Steps | Mean Time to 99% (s) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Patrol** (`patrol` / `battery_patrol`) | 99.88% | **14 / 14** | 1,934 | 1,065 / 3,005 | **16.95 s** |
| **Voronoi** (`voronoi` / `battery_voronoi`) | **99.90%** | **14 / 14** | **1,865** | 989 / 3,241 | 17.50 s |
| **Frontier** (`frontier` / `battery_frontier`) | 99.66% | 6 / 14 | 4,006 | 1,709 / 5,000 | 22.66 s |
| **Ergodic** (`ergodic_basic` / `battery_ergodic`) | 99.89% | **14 / 14** | 2,559 | 1,329 / 4,229 | 21.41 s |
| **CTDE MAPPO** (`mappo`) | 66.40% | 0 / 14 | 5,000 | 5,000 / 5,000 | — |

Key observations from the `NORMAL` scenario:

- **Steps to completion:** **Voronoi** and **Patrol** are the fastest approaches, completing all `14/14` maps in an average of `1,865` steps (`18.65 s`) and `1,934` steps (`19.34 s`), respectively. **Ergodic** also achieves `100%` task completion (`14/14` maps), requiring `2,559` steps (`25.59 s`) on average because its Fourier gradient continuously smooths coverage across the whole arena rather than snapping directly to isolated remaining cells.
- **Individual drone path length and tail latency:** **Voronoi** minimizes the maximum distance traveled by individual drones because dynamic partitioning confines each drone to its own local region, preventing cross-map transit. Conversely, **Frontier** reaches `90%` coverage quickly (`12.10 s`), but its global Information Gain utility causes drones to jump back and forth across the map to chase small residual pockets (`< 1%` unvisited cells), inflating individual path lengths and pushing `8/14` maps to the `5,000`-step timeout (`4,006` mean steps).
- **CTDE MAPPO behavior:** Without battery constraints, **MAPPO** reaches an average coverage of `66.40%` (peaking at `88.34%` on `l_shape` and `86.95%` on `ellipse`, while struggling on `cross` at `40.74%` and `circle` at `43.69%`), hitting the `5,000`-step limit on all maps. Because its `8`-sector directional macro-actions aggregate local uncertainty coarsely, the policy covers large open zones early (`50%` coverage in `20.59 s` on average) but suffers from "last-mile" exploration inefficiency, repeatedly revisiting partially explored sectors instead of targeting isolated unvisited cells.

![Figure 2: NORMAL Scenario Coverage Speed and Completion Steps](assets/fig2_normal_scenario_performance.png)
*Figure 2: Unconstrained energy (NORMAL) benchmark across 14 maps: (A) mean coverage convergence across milestone thresholds and (B) distribution of simulation steps to reach ≥ 99.8% coverage.*

### BATTERY SCENARIO

In the `BATTERY` scenario (`with_battery`), drones experience continuous idle and velocity-dependent battery drain (`0.045 %/step` base + `0.030 %/step` movement, corresponding to roughly `16.5–19.5 s` of single-charge flight endurance) and must land on one of **two charging pads** to recharge. Here, unwrapped baselines (`voronoi`, `patrol`, `ergodic_basic`, `frontier`) ignore battery levels completely, whereas `battery_*` variants use the external Battery Management Policy (`manage_battery_rtb`) and `mappo` is evaluated on its learned policy (or fallback policy when no checkpoint is loaded):

| Algorithm | Mean Coverage (%) | Completed Maps ($\ge 99.8\%$) | Mean Steps | Total Dockings (14 Maps) | Mean Energy Drained (%) | Depletion Failures | Survival Rate (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Patrol (Unwrapped)** | **98.82%** | 8 / 14 | **1,704** | 0 | **348.43%** | 24 / 56 | 57.14% |
| **Voronoi (Unwrapped)** | 98.74% | **9 / 14** | 1,745 | 0 | 353.08% | **20 / 56** | **64.29%** |
| **Frontier (Unwrapped)** | 97.30% | 1 / 14 | 1,985 | 0 | 396.55% | 52 / 56 | 7.14% |
| **Ergodic (Unwrapped)** | 97.42% | 5 / 14 | 1,878 | 0 | 383.82% | 39 / 56 | 30.36% |
| **Battery Patrol** | 98.24% | 5 / 14 | 3,048 | 19 | 417.96% | 34 / 56 | 39.29% |
| **Battery Voronoi** | 97.20% | 7 / 14 | 3,153 | 22 | 439.35% | 42 / 56 | 25.00% |
| **Battery Frontier** | 95.66% | 2 / 14 | 3,141 | 19 | 450.94% | 50 / 56 | 10.71% |
| **Battery Ergodic** | 96.19% | 2 / 14 | 3,720 | **33** | 491.05% | 44 / 56 | 21.43% |
| **CTDE MAPPO** | 70.40% | 0 / 14 | 2,176 | 0 | 400.00% | 56 / 56 | 0.00% |

Key observations and root-cause diagnostics from the `BATTERY` scenario:

- **Single-charge sprint vs. premature RTB overhead:** On compact topologies (`cross`, `ellipse`, `circle`, `ring`), fast path-minimizing planners like **Voronoi (Unwrapped)** and **Patrol (Unwrapped)** frequently complete the entire arena in `9.89–19.25 s`—before a single battery pack is exhausted—achieving `98.74%–98.82%` mean coverage and `57.14%–64.29%` survival (`8–9/14` zero-death maps) with `0` dockings. In contrast, the external Battery Management Policy triggers early opportunistic docking at up to `48%` state-of-charge, pulling drones off coverage mid-sweep even on fast maps. This doubles average mission duration to `3,048–3,720` steps (`30.5–37.2 s`), increases total fleet energy consumption (`417.96%–491.05%`), triggers `1–6` mission timeouts per planner, and reduces survival (`21.43%–39.29%`).
- **2-pad queueing bottleneck (`1/4` survivor pattern):** Across `Battery Patrol`, `Battery Voronoi`, and `Battery Ergodic`, `6` out of `14` maps terminate with exactly `1/4` surviving drones (`25%` map survival) despite executing `19–33` dockings. Because four drones share only `2` charging pads and drain at synchronized rates, multiple low-battery drones converge on the pads simultaneously without slot reservation, hovering above occupied pads at `4.5 %/s` idle drain until depleting mid-air.
- **Euclidean vs. navigable path distance on concave and obstructed maps:** Although the planner exposes obstacle-aware Dijkstra pad distance fields, the baseline RTB threshold relies on straight-line Euclidean distance (`11.0 + 1.35 * horiz_dist`). On concave arenas (`u_shape`, `l_shape`, `ring`) and obstacle-dense `square` maps, A* detours around `hard` walls exceed that Euclidean reserve, causing drones to run out of energy mid-transit (`0/4` survival with `0` dockings on `map_000_square` and `map_003_u_shape` for `Battery Voronoi` and `Battery Ergodic`).
- **Path efficiency impact on unwrapped survival:** When battery management is disabled, trajectory length directly governs fleet survival: **Frontier (Unwrapped)** loses `52/56` drones (`7.14%` survival) and **Ergodic (Unwrapped)** loses `39/56` (`30.36%` survival) due to cross-arena transit, whereas **Voronoi (Unwrapped)** retains `64.29%` of its fleet (`9/14` maps with zero deaths) thanks to its localized Voronoi cells.
- **CTDE MAPPO in battery-constrained runs:** When evaluated with its trained RL checkpoint, **MAPPO** reaches `70.40%` mean coverage in `2,176` steps (`21.76 s`) before all four drones deplete (`0` dockings, `0.00%` survival). Conditioning on `battery_enabled = 1` shifts its policy toward faster outward exploration on shapes like `cross` (`78.08%` vs. `40.74%` in `NORMAL`), outperforming its `NORMAL` coverage in less than half the time; however, without longer curriculum training or stronger terminal landing rewards, the agent fails to execute precision descents onto the charging pads under time pressure. *(Note: when no trained checkpoint is loaded, `mappo` falls back to `battery_patrol`.)*

![Figure 3: BATTERY Scenario Sprint vs. RTB Trade-Off](assets/fig3_battery_scenario_tradeoffs.png)
*Figure 3: Energy-constrained (BATTERY) benchmark comparing (A) fleet survival rate and mean final coverage against (B) mission duration, cumulative fleet energy drained, and charging pad dockings.*

![Figure 4: Topological Sensitivity in BATTERY Scenario](assets/fig4_per_shape_heatmap_comparison.png)
*Figure 4: Per-topology breakdown of (A) mean final coverage and (B) fleet survival rate in the BATTERY scenario across convex, concave, and courtyard arenas.*

## CONCLUSIONS

I want to conclude this report by making some considerations about the overall project and the simulation setup that has been used.

In the `NORMAL` scenario, the experiments clearly highlight how different coordination strategies trade off speed against global coverage, with localized heuristics like Voronoi and Patrol completing all maps fastest, while Frontier, Ergodic, and CTDE MAPPO illustrate the challenges of tail latency and fine-grained exploration.

In the `BATTERY` scenario, the results remain constrained by the chosen drain rates, the two-pad charging bottleneck, and the shared Return-To-Base policy, allowing unwrapped path-minimizing methods to outperform their battery-managed counterparts on compact arenas.
Even with these limitations in the energy-constrained runs, this codebase and simulation testbed establish a reproducible baseline for multi-agent area coverage in robotics.

Future work can build directly on this foundation by refining the battery scheduling policy to prevent pad queueing and exploring more advanced Ergodic and Multi-Agent Reinforcement Learning architectures.
