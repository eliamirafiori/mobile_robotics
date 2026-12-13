# MULTI-DRONE AREA COVERAGE

Elia Mirafiori VR537643

[elia.mirafiori@studenti.univr.it](mailto:elia.mirafiori@studenti.univr.it)

## INTRODUCTION

This project tries to compare different approaches with multiple drones to cover area in a defined region. The main goal is to verify if it possible to implement an advanced approach, like Ergodic and MARL, and make them perform better than an heuristic method such as Voronoi. Another important task that I wanted to cover is Battery Management, this is a real-world problem that has to be defined and scoped; with this project I've tried to implement a Battery Management Policy to see how each method differ to the others in a battery drain scenario.
Due to hardware limitations, I had to build a light simulation engine, based on `MuJoCo`, that allowed me to test and verify existing coverage methods.
This light simulation engine has been developed with the use of Generative AI, meanwhile the approaches tested have been implemented taking as a reference their online explanations.

## LIGHT SIMULATION ENGINE

The Light Simulation Engine uses the `MuJoCo` physics engine and allows me to focus on the world settings.
In this way, I've been able to tune different parameters such as the drone's tech specifications (dimension, weight, etc.), sensors equipped by the drone and its specs (stereo camera, FOV, etc.), battery usage (idle battery drain, movement battery drain, recharging time, etc.).
Fine tuning these parameters allowed me to verify and test different hypotesis araised during the development of coverage approaches. An example: In the Battery Management Scenario I've noticed that the approaches that did not manage the battery were performing better compared to ones managing it, so I fine tuned the world parameters to adjust this behavior and make as realistic as possible.

## CODEBASE

The overall codebase is distributed across four files, the logic behind it is to allow researchers to focus just on the coverage algorithms instead of the simulation engine, and to allow them to fine tune world parameters for different tests.
Since I work on different PCs, I decided to make this project as portable as possible across different Operative Systems. To do so, I developed a `Dockerfile` and set up a few commands to run it on any PC that has Docker installed and a GPU.

## SCENARIOS

In order to see how different algorithms behave in different conditions, I prepared two different scanerios:

1. `NORMAL`: in this scenario there is no battery drain, so Battery Management is not necessary. It's used to see how the algorithms cover the area in a region, how much time do they take, and how they distribute workload between drones.
2. `BATTERY`: in this scenario there is battery drain, so Battery Management is necessary. Here the maps present two docking pads, where drones must fly over and park in order to charge their batteries. Here the algorithms are wrapped by a Battery Management Policy, this policy is the same for each algorithms, in this way there are no bias caused by it and the performance is bounded to the algorithm itself.

## MAPS

To test the performance of every approach, different maps are needed. In the codebase there is a utilify function that allows researchers to generate N maps with different shapes and save them locally. These maps have also M obstacles, this modifier allows researchers to see how an algorithm behaves with obstacles.

## ALGORITHMS

The implemented approaches are now explained below. It's important to know that the Light Simulation Engine hosts the `Uncertainty Map`. This is the belief map that drones share when their are near enough to each other, their share what they have explored, what they are somehow sure to have seen, and what they are missing to explore. Then, the a max pool operation is performed and that is the resulting `Uncertainty Map` at each simulation step.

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
- It takes both the previous distances to define its coverage zone in the map by comparig the cells distances with the drones distances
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

The Ergodic algorithm is one of the most complex ones, since it uses Advanced Information Gain methods. The one used in this project compute the next 3D waypoint using Spectral Multiscale Coverage.

A drone using this approach does:

- It computes the arena bounding box to normalize coordinates into [0, 1]^2
- It builds target probability distribution from unvisited cells
- It projects the target density onto the Fourier basis to get the target coefficients
- It updates drones' trajectory statistics
- It computes the spatial gradient of the ergodic metric at the drone's position
- It computes the safe waypoint that is the step along the negative gradient to reduce the ergodic metric

### CTDE MAPPO (RL)

The Centralized Training - Decentralized Execution Multi-Agent Proximal Policy Optimization algorithm leverages Reinforcement Learning to address the Area Coverage task with multiple drones. Unlike the heuristic approaches—which rely on fixed rules and an external Battery Management wrapper, MAPPO trains a single neural policy capable of jointly handling area exploration, inter-drone coordination, and charging station contention. During training, a Centralized Critic accesses the full global state of the swarm to accurately evaluate multi-agent credit assignment. During execution, each drone runs a shared Decentralized Actor independently using only its local belief data and messages from peers within communication range.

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

### NORMAL SCENARIO

### BATTERY SCENARIO

## CONCLUSIONS
