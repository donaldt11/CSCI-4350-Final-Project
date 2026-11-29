import random

import numpy as np

from agent import QLearningAgent
from environment import WarehouseEnvironment


EVALUATION_EPISODES_PER_LAYOUT = 500


def evaluate_trained_agent(env, agent, layout_id):
    successes = 0
    rewards = []
    successful_steps = []

    for _ in range(EVALUATION_EPISODES_PER_LAYOUT):
        state = env.reset(layout_id=layout_id)
        done = False
        total_reward = 0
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

    return successes, rewards, successful_steps


def evaluate_random_agent(env, layout_id):
    generator = random.Random(42 + layout_id)

    successes = 0
    rewards = []

    for _ in range(EVALUATION_EPISODES_PER_LAYOUT):
        env.reset(layout_id=layout_id)
        done = False
        total_reward = 0

        while not done:
            action = generator.randint(0, 5)
            _, reward, done = env.step(action)
            total_reward += reward

            if reward == 100:
                successes += 1

        rewards.append(total_reward)

    return successes, rewards


def main():
    env = WarehouseEnvironment()

    agent = QLearningAgent(
        grid_size=env.grid_size,
        num_layouts=len(env.LAYOUTS),
        epsilon=0.0,
    )
    agent.q_table = np.load("models/multi_layout_q_table.npy")

    for layout_id in env.LAYOUTS:
        trained = evaluate_trained_agent(env, agent, layout_id)
        random_baseline = evaluate_random_agent(env, layout_id)

        successes, rewards, steps = trained
        random_successes, random_rewards = random_baseline

        print(f"\nLayout {layout_id} - Trained Q-learning robot")
        print(
            f"Success rate: "
            f"{successes / EVALUATION_EPISODES_PER_LAYOUT * 100:.1f}%"
        )
        print(f"Average reward: {np.mean(rewards):.2f}")

        if steps:
            print(
                "Average successful-delivery steps: "
                f"{np.mean(steps):.2f}"
            )

        print(f"\nLayout {layout_id} - Random robot baseline")
        print(
            f"Success rate: "
            f"{random_successes / EVALUATION_EPISODES_PER_LAYOUT * 100:.1f}%"
        )
        print(f"Average reward: {np.mean(random_rewards):.2f}")


if __name__ == "__main__":
    main()