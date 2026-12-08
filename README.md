# Warehouse Package Delivery Robot

A CSCI-4350 reinforcement-learning project where a robot learns to navigate a warehouse, collect a package, and deliver it while avoiding shelf obstacles.

The project uses tabular Q-learning, multiple warehouse layouts, randomized scenarios, a random-action baseline, Breadth-First Search (BFS) comparison, training charts, and an interactive Pygame demonstration.

## Features

- Three warehouse layouts with different shelf obstacles
- Randomized robot start, package, and delivery locations
- Tabular Q-learning with epsilon-greedy exploration
- Reward shaping for movement toward the current goal
- Random-agent baseline evaluation
- BFS shortest-path benchmark
- Matplotlib training charts
- Interactive Pygame demonstration

## Setup

Install Python dependencies:

```powershell
python -m pip install -r requirements.txt