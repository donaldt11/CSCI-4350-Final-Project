import pygame
import numpy as np

from agent import QLearningAgent
from environment import WarehouseEnvironment
from pathfinding import find_shortest_delivery_path


WINDOW_WIDTH = 880
WINDOW_HEIGHT = 550
CELL_SIZE = 85
GRID_SIZE = 6
PANEL_X = GRID_SIZE * CELL_SIZE
MOVE_DELAY_MS = 180

MODE_TRAINED = "TRAINED Q-LEARNING"
MODE_UNTRAINED = "UNTRAINED RANDOM AGENT"
MODE_BFS = "BFS SHORTEST PATH"

ACTION_NAMES = {
    0: "Move up",
    1: "Move down",
    2: "Move left",
    3: "Move right",
    4: "Pick up package",
    5: "Drop package",
}


def run_agent(env, agent):
    state = env.get_state()
    positions = [env.robot_pos]
    actions = []
    total_reward = 0
    done = False
    delivered = False

    while not done:
        action = agent.choose_action(state)
        state, reward, done = env.step(action)

        actions.append(action)
        positions.append(env.robot_pos)
        total_reward += reward

        if reward == 100:
            delivered = True

    return positions, actions, total_reward, delivered


def run_bfs(env):
    actions, positions = find_shortest_delivery_path(env)

    total_reward = 0
    delivered = False

    for action in actions:
        _, reward, _ = env.step(action)
        total_reward += reward

        if reward == 100:
            delivered = True

    return positions, actions, total_reward, delivered


def create_demo(mode, trained_agent, untrained_agent, layout_id, seed):
    env = WarehouseEnvironment(seed=seed)
    env.reset(layout_id=layout_id)

    if mode == MODE_BFS:
        return env, *run_bfs(env)

    if mode == MODE_TRAINED:
        return env, *run_agent(env, trained_agent)

    return env, *run_agent(env, untrained_agent)


def cell_center(position):
    row, col = position

    return (
        col * CELL_SIZE + CELL_SIZE // 2,
        row * CELL_SIZE + CELL_SIZE // 2,
    )


def draw_text(screen, font, text, x, y, color):
    image = font.render(text, True, color)
    screen.blit(image, (x, y))


def mode_colors(mode):
    if mode == MODE_BFS:
        return (255, 210, 80), (255, 180, 0)

    if mode == MODE_TRAINED:
        return (90, 220, 130), (30, 110, 230)

    return (255, 140, 100), (150, 150, 150)


def draw_game(
    screen,
    font,
    small_font,
    env,
    positions,
    actions,
    current_step,
    paused,
    layout_id,
    mode,
    total_reward,
    delivered,
):
    screen.fill((235, 238, 242))

    mode_color, route_color = mode_colors(mode)

    for row in range(GRID_SIZE):
        for col in range(GRID_SIZE):
            rectangle = pygame.Rect(
                col * CELL_SIZE,
                row * CELL_SIZE,
                CELL_SIZE,
                CELL_SIZE,
            )
            pygame.draw.rect(screen, (250, 250, 250), rectangle)
            pygame.draw.rect(screen, (170, 175, 180), rectangle, 1)

    for row, col in env.obstacles:
        rectangle = pygame.Rect(
            col * CELL_SIZE + 8,
            row * CELL_SIZE + 8,
            CELL_SIZE - 16,
            CELL_SIZE - 16,
        )
        pygame.draw.rect(screen, (45, 45, 45), rectangle, border_radius=8)

    pygame.draw.circle(screen, (50, 170, 70), cell_center(env.start), 19)

    package_picked_up = 4 in actions[:current_step]

    if not package_picked_up:
        package_row, package_col = env.package
        package_rectangle = pygame.Rect(
            package_col * CELL_SIZE + 23,
            package_row * CELL_SIZE + 23,
            CELL_SIZE - 46,
            CELL_SIZE - 46,
        )
        pygame.draw.rect(
            screen,
            (255, 165, 0),
            package_rectangle,
            border_radius=5,
        )

    delivery_x, delivery_y = cell_center(env.delivery)
    diamond = [
        (delivery_x, delivery_y - 23),
        (delivery_x + 23, delivery_y),
        (delivery_x, delivery_y + 23),
        (delivery_x - 23, delivery_y),
    ]
    pygame.draw.polygon(screen, (130, 60, 190), diamond)

    visible_positions = positions[:current_step + 1]

    if len(visible_positions) > 1:
        points = [cell_center(position) for position in visible_positions]
        pygame.draw.lines(screen, route_color, False, points, 5)

    robot_x, robot_y = cell_center(positions[current_step])
    pygame.draw.circle(screen, (220, 50, 50), (robot_x, robot_y), 21)
    pygame.draw.circle(screen, (255, 255, 255), (robot_x, robot_y), 21, 2)

    pygame.draw.rect(
        screen,
        (35, 42, 54),
        pygame.Rect(PANEL_X, 0, WINDOW_WIDTH - PANEL_X, WINDOW_HEIGHT),
    )

    white = (245, 245, 245)
    light_blue = (160, 210, 255)
    yellow = (255, 210, 80)

    draw_text(screen, font, "Warehouse Robot", PANEL_X + 18, 20, white)
    draw_text(screen, font, mode, PANEL_X + 18, 52, mode_color)

    draw_text(
        screen,
        small_font,
        f"Layout: {layout_id}",
        PANEL_X + 18,
        95,
        light_blue,
    )

    draw_text(
        screen,
        small_font,
        f"Step: {current_step} / {len(actions)}",
        PANEL_X + 18,
        122,
        light_blue,
    )

    draw_text(
        screen,
        small_font,
        f"Total reward: {total_reward}",
        PANEL_X + 18,
        149,
        light_blue,
    )

    if current_step == 0:
        status = "Robot ready"
    elif current_step >= len(actions):
        status = (
            "Package delivered!"
            if delivered
            else "Episode ended: delivery failed"
        )
    else:
        status = ACTION_NAMES[actions[current_step - 1]]

    draw_text(
        screen,
        small_font,
        f"Action: {status}",
        PANEL_X + 18,
        181,
        yellow,
    )

    draw_text(screen, small_font, "Controls", PANEL_X + 18, 250, white)
    draw_text(screen, small_font, "T: Trained agent", PANEL_X + 18, 280, white)
    draw_text(screen, small_font, "U: Untrained agent", PANEL_X + 18, 305, white)
    draw_text(screen, small_font, "B: BFS route", PANEL_X + 18, 330, white)
    draw_text(screen, small_font, "R: New scenario", PANEL_X + 18, 355, white)
    draw_text(screen, small_font, "1 / 2 / 3: Layout", PANEL_X + 18, 380, white)
    draw_text(screen, small_font, "Space: Pause", PANEL_X + 18, 405, white)
    draw_text(screen, small_font, "Esc: Quit", PANEL_X + 18, 430, white)

    if paused:
        draw_text(
            screen,
            font,
            "PAUSED",
            PANEL_X + 18,
            485,
            (255, 120, 120),
        )


def main():
    pygame.init()

    screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
    pygame.display.set_caption("Q-Learning Warehouse Delivery Robot")

    font = pygame.font.SysFont("arial", 18, bold=True)
    small_font = pygame.font.SysFont("arial", 15)

    model_env = WarehouseEnvironment()

    trained_agent = QLearningAgent(
        grid_size=model_env.grid_size,
        num_layouts=len(model_env.LAYOUTS),
        epsilon=0.0,
    )
    trained_agent.q_table = np.load(
        "models/multi_layout_q_table.npy"
    )

    untrained_agent = QLearningAgent(
        grid_size=model_env.grid_size,
        num_layouts=len(model_env.LAYOUTS),
        epsilon=1.0,
    )

    mode = MODE_TRAINED
    layout_id = 2
    scenario_seed = 42

    env, positions, actions, total_reward, delivered = create_demo(
        mode,
        trained_agent,
        untrained_agent,
        layout_id,
        scenario_seed,
    )

    current_step = 0
    paused = False
    last_move_time = pygame.time.get_ticks()
    clock = pygame.time.Clock()
    running = True

    while running:
        clock.tick(60)
        reload_demo = False

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False

                elif event.key == pygame.K_SPACE:
                    paused = not paused

                elif event.key == pygame.K_t:
                    mode = MODE_TRAINED
                    reload_demo = True

                elif event.key == pygame.K_u:
                    mode = MODE_UNTRAINED
                    reload_demo = True

                elif event.key == pygame.K_b:
                    mode = MODE_BFS
                    reload_demo = True

                elif event.key == pygame.K_r:
                    scenario_seed += 1
                    reload_demo = True

                elif event.key == pygame.K_1:
                    layout_id = 0
                    reload_demo = True

                elif event.key == pygame.K_2:
                    layout_id = 1
                    reload_demo = True

                elif event.key == pygame.K_3:
                    layout_id = 2
                    reload_demo = True

        if reload_demo:
            env, positions, actions, total_reward, delivered = (
                create_demo(
                    mode,
                    trained_agent,
                    untrained_agent,
                    layout_id,
                    scenario_seed,
                )
            )
            current_step = 0
            paused = False
            last_move_time = pygame.time.get_ticks()

        current_time = pygame.time.get_ticks()

        if (
            not paused
            and current_step < len(actions)
            and current_time - last_move_time >= MOVE_DELAY_MS
        ):
            current_step += 1
            last_move_time = current_time

        draw_game(
            screen,
            font,
            small_font,
            env,
            positions,
            actions,
            current_step,
            paused,
            layout_id,
            mode,
            total_reward,
            delivered,
        )

        pygame.display.flip()

    pygame.quit()


if __name__ == "__main__":
    main()