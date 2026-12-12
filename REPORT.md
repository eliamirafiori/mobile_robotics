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

### VORONOI

### PATROL

### FRONTIER

### ERGODIC

### CTDE MAPPO (RL)

## RESULTS

### NORMAL SCENARIO

### BATTERY SCENARIO

## CONCLUSIONS
