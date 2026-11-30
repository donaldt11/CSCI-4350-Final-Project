import random

import numpy as np

from agent import QLearningAgent
from environment import WarehouseEnvironment
from pathfinding import find_shortest_delivery_path


EVALUATION_EPISODES_PER_LAYOUT = 500


def evaluate_trained_agent(env, agent, layout_id):
    successes = 0
    rewards = []
    successful_steps = []
    optimal_steps = []
    extra_steps = []
    efficiencies = []

    for _ in range(EVALUATION_EPISODES_PER_LAYOUT):
        state = env.reset(layout_id=layout_id)

        shortest_actions, _ = find_shortest_delivery_path(env)

        if shortest_actions is None:
            raise RuntimeError("BFS could not find a valid path.")

        shortest_step_count = len(shortest_actions)
        total_reward = 0
        done = False
        success = False

        while not done:
            action = agent.choose_action(state)
            state, reward, done = env.step(action)
            total_reward += reward

            if reward == 100:
                success = True

        rewards.append(total_reward)

        if success:
            successes += 1
            successful_steps.append(env.steps)
            optimal_steps.append(shortest_step_count)
            extra_steps.append(env.steps - shortest_step_count)
            efficiencies.append(
                shortest_step_count / env.steps * 100
            )

    return (
        successes,
        rewards,
        successful_steps,
        optimal_steps,
        extra_steps,
        efficiencies,
    )


def evaluate_random_agent(env, layout_id):
    generator = random.Random(42 + layout_id)
    successes = 0
    rewards = []

    for _ in range(EVALUATION_EPISODES_PER_LAYOUT):
        env.reset(layout_id=layout_id)
        total_reward = 0
        done = False

        while not done:
            action = generator.randint(0, 5)
            _, reward, done = env.step(action)
            total_reward += reward

            if reward == 100:
                successes += 1

        rewards.append(total_reward)

    return successes, rewards


def print_trained_results(layout_id, results):
    (
        successes,
        rewards,
        successful_steps,
        optimal_steps,
        extra_steps,
        efficiencies,
    ) = results

    print(f"\nLayout {layout_id} - Trained Q-learning robot")
    print(
        f"Success rate: "
        f"{successes / EVALUATION_EPISODES_PER_LAYOUT * 100:.1f}%"
    )
    print(f"Average reward: {np.mean(rewards):.2f}")

    if successful_steps:
        print(f"Average robot steps: {np.mean(successful_steps):.2f}")
        print(f"Average BFS shortest steps: {np.mean(optimal_steps):.2f}")
        print(f"Average extra steps: {np.mean(extra_steps):.2f}")
        print(
            f"Average path efficiency: "
            f"{np.mean(efficiencies):.1f}%"
        )


def print_random_results(layout_id, results):
    successes, rewards = results

    print(f"\nLayout {layout_id} - Random robot baseline")
    print(
        f"Success rate: "
        f"{successes / EVALUATION_EPISODES_PER_LAYOUT * 100:.1f}%"
    )
    print(f"Average reward: {np.mean(rewards):.2f}")


def main():
    env = WarehouseEnvironment()

    agent = QLearningAgent(
        grid_size=env.grid_size,
        num_layouts=len(env.LAYOUTS),
        epsilon=0.0,
    )
    agent.q_table = np.load("models/multi_layout_q_table.npy")

    for layout_id in env.LAYOUTS:
        trained_results = evaluate_trained_agent(
            env,
            agent,
            layout_id,
        )
        random_results = evaluate_random_agent(env, layout_id)

        print_trained_results(layout_id, trained_results)
        print_random_results(layout_id, random_results)


if __name__ == "__main__":
    main()