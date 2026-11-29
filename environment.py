import random


class WarehouseEnvironment:
    LAYOUTS = {
        0: {
            (0, 3), (1, 3),
            (3, 1), (3, 2),
        },
        1: {
            (1, 1), (1, 2),
            (2, 4), (3, 4),
            (4, 2),
        },
        2: {
            (0, 2), (1, 2),
            (2, 2), (3, 4),
            (4, 4),
        },
    }

    def __init__(self, grid_size=6, max_steps=150, seed=None):
        self.grid_size = grid_size
        self.max_steps = max_steps
        self.random = random.Random(seed)

        self.layout_id = 0
        self.obstacles = set()
        self.start = None
        self.package = None
        self.delivery = None

        self.reset()

    def get_empty_cells(self):
        return [
            (row, col)
            for row in range(self.grid_size)
            for col in range(self.grid_size)
            if (row, col) not in self.obstacles
        ]

    def reset(self, layout_id=None):
        if layout_id is None:
            self.layout_id = self.random.choice(
                list(self.LAYOUTS.keys())
            )
        else:
            self.layout_id = layout_id

        self.obstacles = set(self.LAYOUTS[self.layout_id])

        empty_cells = self.get_empty_cells()
        self.start, self.package, self.delivery = self.random.sample(
            empty_cells,
            3,
        )

        self.robot_pos = self.start
        self.carrying = False
        self.steps = 0

        return self.get_state()

    def get_state(self):
        current_goal = (
            self.delivery if self.carrying else self.package
        )

        return (
            self.layout_id,
            self.robot_pos[0],
            self.robot_pos[1],
            current_goal[0],
            current_goal[1],
            int(self.carrying),
        )

    def distance_to_current_goal(self):
        current_goal = (
            self.delivery if self.carrying else self.package
        )

        return (
            abs(self.robot_pos[0] - current_goal[0])
            + abs(self.robot_pos[1] - current_goal[1])
        )

    def step(self, action):
        movements = {
            0: (-1, 0),
            1: (1, 0),
            2: (0, -1),
            3: (0, 1),
        }

        reward = -1
        done = False
        distance_before = self.distance_to_current_goal()

        if action in movements:
            row_change, col_change = movements[action]
            row, col = self.robot_pos
            new_pos = (row + row_change, col + col_change)

            valid_move = (
                0 <= new_pos[0] < self.grid_size
                and 0 <= new_pos[1] < self.grid_size
                and new_pos not in self.obstacles
            )

            if valid_move:
                self.robot_pos = new_pos
                distance_after = self.distance_to_current_goal()

                if distance_after < distance_before:
                    reward = 2
                elif distance_after > distance_before:
                    reward = -2
            else:
                reward = -5

        elif action == 4:
            if self.robot_pos == self.package and not self.carrying:
                self.carrying = True
                reward = 15
            else:
                reward = -5

        elif action == 5:
            if self.robot_pos == self.delivery and self.carrying:
                reward = 100
                done = True
            else:
                reward = -5

        else:
            raise ValueError("Invalid action")

        self.steps += 1
        done = done or self.steps >= self.max_steps

        return self.get_state(), reward, done