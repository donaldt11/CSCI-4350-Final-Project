from pathlib import Path

import numpy as np

from agent import QLearningAgent
from environment import WarehouseEnvironment


EPISODES = 1_000_000
REPORT_EVERY = 50_000


def main():
    env = WarehouseEnvironment()

    agent = QLearningAgent(
        grid_size=env.grid_size,
        num_layouts=len(env.LAYOUTS),
    )

    rewards_per_episode = []
    steps_per_episode = []
    successes = []
    layouts_used = []

    for episode in range(EPISODES):
        state = env.reset()
        total_reward = 0
        done = False
        success = False

        while not done:
            action = agent.choose_action(state)
            next_state, reward, done = env.step(action)

            agent.learn(
                state,
                action,
                reward,
                next_state,
                done,
            )

            state = next_state
            total_reward += reward

            if reward == 100:
                success = True

        agent.decay_epsilon()

        rewards_per_episode.append(total_reward)
        steps_per_episode.append(env.steps)
        successes.append(int(success))
        layouts_used.append(env.layout_id)

        if (episode + 1) % REPORT_EVERY == 0:
            recent_success_rate = np.mean(
                successes[-REPORT_EVERY:]
            ) * 100

            print(
                f"Episode {episode + 1}/{EPISODES} | "
                f"Avg reward: "
                f"{np.mean(rewards_per_episode[-REPORT_EVERY:]):6.2f} | "
                f"Avg steps: "
                f"{np.mean(steps_per_episode[-REPORT_EVERY:]):6.2f} | "
                f"Success rate: {recent_success_rate:5.1f}% | "
                f"Epsilon: {agent.epsilon:.3f}"
            )

    Path("models").mkdir(exist_ok=True)
    Path("data").mkdir(exist_ok=True)

    np.save("models/multi_layout_q_table.npy", agent.q_table)
    np.save(
        "data/multi_layout_rewards.npy",
        np.array(rewards_per_episode),
    )
    np.save(
        "data/multi_layout_steps.npy",
        np.array(steps_per_episode),
    )
    np.save(
        "data/multi_layout_successes.npy",
        np.array(successes),
    )
    np.save(
        "data/multi_layout_ids.npy",
        np.array(layouts_used),
    )

    print("\nMulti-layout training complete.")
    print("Saved model to models/multi_layout_q_table.npy")


if __name__ == "__main__":
    main()