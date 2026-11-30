from collections import deque

from environment import WarehouseEnvironment


ACTION_NAMES = {
    0: "up",
    1: "down",
    2: "left",
    3: "right",
    4: "pickup",
    5: "drop",
}

MOVEMENTS = {
    0: (-1, 0),
    1: (1, 0),
    2: (0, -1),
    3: (0, 1),
}


def find_shortest_delivery_path(env):
    """
    Returns the shortest action sequence for:
    start -> package -> pickup -> delivery -> drop.
    """
    start_state = (env.start, False)
    queue = deque([(start_state, [], [env.start])])
    visited = {start_state}

    while queue:
        (robot_pos, carrying), actions, robot_path = queue.popleft()

        if robot_pos == env.delivery and carrying:
            return actions + [5], robot_path + [robot_pos]

        for action, (row_change, col_change) in MOVEMENTS.items():
            new_pos = (
                robot_pos[0] + row_change,
                robot_pos[1] + col_change,
            )

            valid_move = (
                0 <= new_pos[0] < env.grid_size
                and 0 <= new_pos[1] < env.grid_size
                and new_pos not in env.obstacles
            )

            new_state = (new_pos, carrying)

            if valid_move and new_state not in visited:
                visited.add(new_state)
                queue.append(
                    (
                        new_state,
                        actions + [action],
                        robot_path + [new_pos],
                    )
                )

        if robot_pos == env.package and not carrying:
            new_state = (robot_pos, True)

            if new_state not in visited:
                visited.add(new_state)
                queue.append(
                    (
                        new_state,
                        actions + [4],
                        robot_path + [robot_pos],
                    )
                )

    return None, None


def main():
    env = WarehouseEnvironment(seed=42)

    for layout_id in env.LAYOUTS:
        env.reset(layout_id=layout_id)

        actions, _ = find_shortest_delivery_path(env)

        print(f"\nLayout {layout_id}")
        print(f"Start: {env.start}")
        print(f"Package: {env.package}")
        print(f"Delivery: {env.delivery}")
        print(f"Shortest action count: {len(actions)}")
        print(
            "Actions: "
            + " -> ".join(ACTION_NAMES[action] for action in actions)
        )


if __name__ == "__main__":
    main()