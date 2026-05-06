from enum import Enum
import gymnasium as gym
from gymnasium import spaces
import pygame
import numpy as np
import random


class Actions(Enum):
    """
    Enumeration of all possible agent actions in the environment.
    Actions are represented as integer values corresponding to movement directions:
    """

    right = 0
    up = 1
    left = 2
    down = 3


class GridWorldEnv(gym.Env):
    """
    GridWorld environment for reinforcement learning tasks.

    This environment simulates a 2D grid-based world where an agent navigates to a target,
    potentially encountering punishments and stochastic transitions. It supports both deterministic
    and stochastic dynamics and offers rendering options for visualization.
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 4}

    def __init__(self, render_mode=None, grid=None):
        """
        Initialize the GridWorld environment.

        Args:
            render_mode (string): the mode used to visualize the environment

        Returns:
            GridWorldEnv object

        """
        self.grid = self.init_grid(grid)
        self.size = len(self.grid[0])  # The size of the square grid
        self.window_size = 1032  # The size of the PyGame window
        self.step_r = -0.1
        self.goal_r = 10
        self.punish_r = -5

        # Observations are dictionaries with the agent's and the target's location.
        # Each location is encoded as an element of {0, ..., `size`}^2,
        # i.e. MultiDiscrete([size, size]).
        self.observation_space = spaces.Dict(
            {
                "agent": spaces.Box(0, self.size - 1, shape=(2,), dtype=int),
                "target": spaces.Box(0, self.size - 1, shape=(2,), dtype=int),
            }
        )
        self.observation_space.n = self.size ** 2
        # We have 4 actions, corresponding to "right", "up", "left", "down", "right"
        self.action_space = spaces.Discrete(4)
        self.action_space.n = 4

        self.stochastic_transition_probabilities = {
            0: [0.5, 0.25, 0, 0.25],
            1: [0.25, 0.5, 0.25, 0],
            2: [0, 0.25, 0.5, 0.25],
            3: [0.25, 0, 0.25, 0.5]
        }

        self.deterministic_transition_probabilities = {
            0: [1, 0, 0, 0],
            1: [0, 1, 0, 0],
            2: [0, 0, 1, 0],
            3: [0, 0, 0, 1]
        }

        # List of tuples representing the environment dynamics.
        self.P = []  # Defined in reset()

        # Maps abstract actions from action space to arrays for easy agent location transitions.
        self._action_to_direction = {
            Actions.right.value: np.array([1, 0]),
            Actions.up.value: np.array([0, -1]),
            Actions.left.value: np.array([-1, 0]),
            Actions.down.value: np.array([0, 1]),
        }

        # Lists of relevant locations.
        self._agent_location = np.array([])
        self._target_location = np.array([])
        self._punish_location = np.array([])
        self._stochastic_location = np.array([])

        assert render_mode is None or render_mode in self.metadata["render_modes"]
        self.render_mode = render_mode

        # For when using rendering
        self.background_image_path = "./img/tiles_custom.png"
        self.tileset = None  # pygame image
        self.tiles = []  # Tile surfaces, loaded after display init

        self.agent_direction = Actions.down.value  # Default facing down
        self.agent_idle_sprites = None  # List of sprites corresponding to the way the agent is facing
        self.idle_sprite_sheet_path = "img/character00_idle.png"  # Agent sprite sheet file path
        self.idle_sprite_sheet_raw = None  # Raw sprite sheet

        self.window = None  # If human rendering, used to draw the environment on.
        self.clock = None  # Used for correctly rendering at a given framerate.

    def init_grid(self, grid=None):
        """
        Initialize the grid for the environment.

        If a grid is provided, it is returned unchanged. Otherwise, a default 12x12 grid
        layout is created with predefined tile types representing terrain, punish tiles, and a goal.

        Args:
            grid (np.ndarray or None): Optional custom grid. If None, a default grid is created.

        Returns:
            np.ndarray: A 2D array representing the grid layout.
        """

        if grid is not None:
            return grid
        else:
            grid = np.array([
                ["GRS", "GRS", "WTE", "WTE", "WES", "GRS", "GRS", "GRS", "GRS", "GRS", "GRS", "GRS"],
                ["GRS", "GRS", "GRS", "WTC", "WTC", "WES", "GRS", "GRS", "GRS", "GRS", "GRS", "GRS"],
                ["GRS", "GRS", "GRS", "GRS", "WTC", "WTC", "WES", "GRS", "GRS", "GRS", "GRS", "GRS"],
                ["GRS", "GRS", "GRS", "GRS", "BHO", "GRS", "BHO", "GRS", "GRS", "GRS", "GRS", "GRS"],
                ["GRS", "GRS", "GRS", "GRS", "WTD", "BVE", "WTS", "SPK", "SPK", "SPK", "GRS", "GRS"],
                ["GRS", "GRS", "GRS", "GRS", "BHO", "ICC", "BHO", "GRS", "GRS", "GRS", "SPK", "GRS"],
                ["GRS", "GRS", "GRS", "GRS", "WTD", "GRS", "WTS", "GRS", "SPK", "GRS", "SPK", "GRS"],
                ["GRS", "GRS", "GRS", "GRS", "WTC", "WTE", "GRS", "GRS", "SPK", "ICC", "SPK", "GRS"],
                ["SPN", "GRS", "GRS", "GRS", "ICC", "ICC", "ICD", "SPK", "SPK", "ICC", "SPK", "GRS"],
                ["GRS", "GRS", "GRS", "GRS", "ICC", "ICC", "ICD", "GRS", "GRS", "GRS", "SPK", "GRS"],
                ["GRS", "GRS", "GRS", "GRS", "GRS", "ICC", "WTC", "WES", "GRS", "GOL", "SPK", "GRS"],
                ["GRS", "GRS", "GRS", "GRS", "GRS", "GRS", "WTC", "WTC", "WES", "GRS", "GRS", "GRS"]
            ])

            return grid

    def _get_obs(self):
        """
        Get the current location of the agent.

        Returns the agent's location encoded as a single integer representing its position
        in a flattened grid.

        Returns:
            int: Flattened index of the agent's current position.
        """

        return self.state_to_int(self._agent_location)

    def state_to_int(self, state):
        """
        Convert the state coordinate to an integer value.

        Args:
            state (np.ndarray): A 2-element array representing the (x, y) position on the grid.

        Returns:
            int: The corresponding integer value in a flattened grid.
        """
        return state[0] + self.size * state[1]

    def _get_info(self):
        """
        Compute auxiliary information about the current state.

        Calculates the Manhattan distance between the agent and the target.

        Returns:
            dict: A dictionary with the key "distance" and the Manhattan distance as the value.
        """
        return {
            "distance": np.linalg.norm(
                self._agent_location - self._target_location, ord=1
            )
        }

    def grid_reset(self):
        """
        Reset and categorize grid elements into environment-specific variables.

        Assigns positions for the agent, target, punishment tiles, and stochastic tiles
        based on predefined tile codes in the grid.

        Returns:
            None
        """
        punish_locations = []
        stochastic_locations = []
        for j, row in enumerate(self.grid):
            for i, col in enumerate(row):
                if col == "SPN":
                    self._agent_location = np.array([i, j])
                elif col == "GOL":
                    self._target_location = np.array([i, j])
                elif col in ["WTE", "WTC", "WTD", "WES", "WTS", "SPK"]:
                    punish_locations.append([i, j])
                elif col in ["ICE", "ICC", "ICD", "IES", "IED"]:
                    stochastic_locations.append([i, j])

        self._punish_location = np.array(punish_locations)
        self._stochastic_location = np.array(stochastic_locations)

    def reset(self, seed=None, render=False):
        """
        Reset the environment to its initial state.

        Reinitializes the agent, target, and special tiles, and constructs the transition
        probability matrix `self.P` based on the current grid layout.

        Args:
            seed (int, optional): Random seed for reproducibility.
            render (bool): If True and in human mode, renders the first frame.

        Returns:
            tuple:
                - int: Encoded position of the agent after reset.
                - dict: Info dictionary containing the Manhattan distance to the target.
        """
        # We need the following line to seed self.np_random
        super().reset(seed=seed)

        self.agent_direction = Actions.down.value
        self.P = []

        # Initialize location of agent, goal and 'holes'
        self._agent_location = np.array([])
        self._target_location = np.array([])
        self._punish_location = np.array([])
        self._stochastic_location = np.array([])

        self.grid_reset()

        # Defining P
        for j in range(self.size):  # rows
            for i in range(self.size):  # columns
                state = np.array([i, j])
                l2 = []
                # Check if current state is in the list of stochastic tiles
                is_stochastic = np.any(np.all(self._stochastic_location == state, axis=1))

                for preferred_action in range(self.action_space.n):
                    l1 = []
                    # check if current state is terminal state (either goal or hole)
                    is_terminal = np.array_equal(state, self._target_location) or np.any(
                        np.all(self._punish_location == state, axis=1))
                    if is_terminal:
                        tupl = (0, self.state_to_int(state), 0, True)  # p, next, reward, isTerminal
                        l1.append(tupl)
                    else:
                        if is_stochastic:
                            probs = self.stochastic_transition_probabilities
                        else:  # non-terminal, non-stochastic
                            probs = self.deterministic_transition_probabilities
                        for actual_action in range(self.action_space.n):
                            p = probs[preferred_action][actual_action]
                            next_state, reward, terminated = self.hypothetical_step(actual_action, state)
                            tupl = (p, self.state_to_int(next_state), reward, terminated)
                            l1.append(tupl)
                    l2.append(l1)
                self.P.append(l2)

        state = self._get_obs()
        info = self._get_info()

        if self.render_mode == "human" and render is True:
            self._render_frame()

        return state, info

    def follow_deterministic_policy(self, policy, render=True):
        """
        Let the agent take one deterministic step, specified by the policy.

        Args:
            policy list(int): a list of length `self.observation_space.n` containing integers from self.action_space.

        Returns:
            state (int): the new location after taking one deterministic step.
            reward (float): the reward returned after taking one deterministic step.
            terminated (boolean) : whether the episode has ended in a terminal state.
            truncated (boolean): whether the episode is truncated.
            info: float: distance between agent and target.
        """
        state = self.state_to_int(self._agent_location)
        action = policy[state]
        state, reward, terminated, truncated, info = self.step(action, stochastic=False, render=render)
        return state, reward, terminated, truncated, info

    def follow_policy_stochastic(self, policy, render=True):
        """
        Let the agent take one step, specified by the policy, in a stochastic environment.

        Args:
            policy list(int): a list of length `self.observation_space.n` containing integers from self.action_space.

        Returns:
            state (int): the new location after taking one deterministic step.
            reward (float): the reward returned after taking one deterministic step.
            terminated (boolean) : whether the episode has ended in a terminal state.
            truncated (boolean): whether the episode is truncated.
            info: float: distance between agent and target.
        """
        state = self.state_to_int(self._agent_location)
        action = policy[state]
        state, reward, terminated, truncated, info = self.step(action, stochastic=True, render=render)
        return state, reward, terminated, truncated, info

    def step(self, preferred_action, stochastic=True, render=False):
        """
        Take a step in the environment.

        Args:
            preferred_action (int): the preferred action, a number from 0 to 3.
            stochastic (bool): whether the environment is stochastic.
            render (bool): Whether to render the environment.

        Returns:
            state (int): the new location after taking one deterministic step.
            reward (float): the reward returned after taking one deterministic step.
            terminated (boolean) : whether the episode has ended in a terminal state.
            truncated (boolean): whether the episode is truncated.
            info: float: distance between agent and target.
        """

        def choose_next_action(preferred_action):
            """
            Determine the actual action taken based on the preferred action.

            If the agent is on a stochastic tile, the actual action is sampled from a probability
            distribution. Otherwise, the preferred action is taken deterministically.

            Args:
                preferred_action (int): The intended action, a number from 0 to 3.

            Returns:
                int: The actual action taken after accounting for stochasticity.
            """
            actions = [0, 1, 2, 3]
            current_state = self._agent_location

            is_stochastic = np.any(np.all(self._stochastic_location == current_state, axis=1))

            if is_stochastic:
                probs = self.stochastic_transition_probabilities[preferred_action]
            else:
                probs = self.deterministic_transition_probabilities[preferred_action]

            return random.choices(actions, probs)[0]

        if stochastic:
            actual_action = choose_next_action(preferred_action)
        else:
            actual_action = preferred_action
        # Map the action (element of {0,1,2,3}) to the direction we walk in
        direction = self._action_to_direction[actual_action]
        # We use `np.clip` to make sure we don't leave the grid
        self._agent_location = np.clip(
            self._agent_location + direction, 0, self.size - 1
        )
        # An episode is done iff the agent has reached the target or a punish state
        terminated = np.array_equal(self._agent_location, self._target_location)
        is_punish_state = np.any(np.all(self._punish_location == self._agent_location, axis=1))

        # define the rewards for reaching a goal/hole state or transitioning
        if is_punish_state:
            reward = self.punish_r
            terminated = True
        elif terminated:
            reward = self.goal_r
        else:
            reward = self.step_r

        state = self._get_obs()
        info = self._get_info()

        # Update agent direction
        self.agent_direction = actual_action
        if self.render_mode == "human" and render is True:
            self._render_frame()

        return state, reward, terminated, False, info

    def hypothetical_step(self, actual_action, current_state):
        """
        Take a hypothetical step in the environment.The agent does not actually move. This is used to check the result of an action without actually executing it.

        Args:
            actual_action (int): the action the agent is going to take, a number from 0 to 3.
            current_state (MultiDiscrete([size, size])): the current location of the agent.

        Returns:
            next (int): the new location after taking one deterministic hypothetical step.
            reward (float): the reward returned after taking this step.
            terminated (boolean) : whether the episode has ended in a terminal state after taking this step.
        """
        # Map the action (element of {0,1,2,3}) to the direction we walk in
        direction = self._action_to_direction[actual_action]
        # We use `np.clip` to make sure we don't leave the grid
        next = np.clip(
            current_state + direction, 0, a_max=self.size - 1
        )
        # An episode is done iff the agent has reached the target
        terminated = np.array_equal(next, self._target_location)
        is_punish_state = np.any(np.all(self._punish_location == next, axis=1))

        if is_punish_state:
            reward = self.punish_r
            terminated = True
        elif terminated:
            reward = self.goal_r
        else:
            reward = self.step_r
        return next, reward, terminated

    def load_tiles(self, tileset, tile_width, tile_height):
        """
        Slice a tileset image into individual tile surfaces.

        Extracts tile images from a larger tileset based on the specified tile width and height.

        Args:
            tileset (pygame.Surface): The full tileset image.
            tile_width (int): Width of each individual tile.
            tile_height (int): Height of each individual tile.

        Returns:
            list[pygame.Surface]: A list of individual tiles.
        """

        tiles = []
        for y in range(0, tileset.get_height(), tile_height):
            for x in range(0, tileset.get_width(), tile_width):
                rect = pygame.Rect(x, y, tile_width, tile_height)
                tile = tileset.subsurface(rect)
                tiles.append(tile)
        return tiles

    # Methods for rendering

    def _render_background(self, canvas, pix_square_size):
        """
        Render the background tiles onto the canvas.

        Draws each tile from the grid onto the given canvas surface, scaling each tile
        to the appropriate pixel size for display.

        Args:
            canvas (pygame.Surface): The surface to draw the background onto.
            pix_square_size (int): The size of each grid square in pixels.

        Returns:
            None
        """
        for row_idx, row in enumerate(self.grid):
            for col_idx, tile in enumerate(row):
                tile_surface_raw = self.tile_surfaces[tile]  # ← Get the Surface
                tile_surface = pygame.transform.scale(
                    tile_surface_raw,
                    (int(pix_square_size), int(pix_square_size))
                )
                canvas.blit(tile_surface, (col_idx * pix_square_size, row_idx * pix_square_size))

    def prepare_idle_sprites(self):
        """
        Extract directional idle sprites from a sprite sheet.

        Loads a horizontal sprite sheet and slices it into four directional idle sprites
        (right, up, left, down), storing them in the order expected by the Actions enum.

        Returns:
            None
        """
        if self.agent_idle_sprites is None:
            if self.idle_sprite_sheet_raw is None:
                self.idle_sprite_sheet_raw = pygame.image.load(self.idle_sprite_sheet_path).convert_alpha()

            sprite_width, sprite_height = 16, 24

            # The image has 4 columns: left, down, up, right
            # But Actions Enum expects: right=0, up=1, left=2, down=3
            sprite_order = [3, 2, 0, 1]  # Mapping: index = direction in Actions

            self.agent_idle_sprites = []
            for col in sprite_order:
                rect = pygame.Rect(col * sprite_width, 0, sprite_width, sprite_height)
                sprite = self.idle_sprite_sheet_raw.subsurface(rect)
                self.agent_idle_sprites.append(sprite)

    def _render_frame(self):
        """
        Render a single frame of the environment.

        Initializes rendering resources if needed, including the Pygame window, clock,
        tileset, and agent sprites. Draws the background and agent sprite based on the
        current state. Depending on the render mode, either updates the Pygame window
        ("human" mode) or returns a NumPy RGB array of the current frame ("rgb_array" mode).

        Returns:
            np.ndarray (optional): RGB array of the rendered frame if in "rgb_array" mode.
        """
        if self.window is None and self.render_mode == "human":
            pygame.init()
            pygame.display.init()
            self.window = pygame.display.set_mode((self.window_size, self.window_size))
        if self.clock is None and self.render_mode == "human":
            self.clock = pygame.time.Clock()
        if self.tileset is None and self.background_image_path:
            self.tileset = pygame.image.load(self.background_image_path).convert_alpha()
            self.tiles = self.load_tiles(self.tileset, 16, 16)  # Adjust tile size as needed
            self.tile_surfaces = {
                "GRS": self.tiles[5],  # Grass tile (walkable, default terrain)

                # Water tiles
                "WTE": self.tiles[10],  # Water tile - edged to land
                "WTC": self.tiles[15],  # Water tile - continuous
                "WTD": self.tiles[24],  # Water tile - continuous with shadow for under bridge
                "WES": self.tiles[11],  # Water tile - edged to land with shadow (for when it's next to e.g. land)
                "WTS": self.tiles[16],  # Water tile - continuous but with shadow on side (for e.g. next to land)

                # Ice tiles (stochastic movement tiles)
                "ICE": self.tiles[8],  # Ice tile - edged to land
                "ICC": self.tiles[13],  # Ice tile - continuous ice (like water)
                "ICD": self.tiles[14],  # Ice tile - continuous with shadow (like water)
                "IES": self.tiles[9],  # Ice tile - edged to land with shadow (like water)
                "IED": self.tiles[23],  # Ice tile - continuous with shadow for under bridge

                # Hazard tiles
                "SPK": self.tiles[18],  # Spikes

                # Bridges
                "BHO": self.tiles[12],  # Horizontal bridge
                "BVE": self.tiles[17],  # Vertical bridge

                # Special tiles
                "SPN": self.tiles[3],  # Spawn point (agent start)
                "GOL": self.tiles[4],  # Goal tile (target state)
            }

        self.prepare_idle_sprites()

        canvas = pygame.Surface((self.window_size, self.window_size))
        pix_square_size = (
                self.window_size // self.size
        )  # The size of a single grid square in pixels

        self._render_background(canvas, pix_square_size)

        # Now we draw the agent
        pix_square_size = self.window_size // self.size
        sprite = self.agent_idle_sprites[self.agent_direction]

        # Make the sprite ~90% of the grid square height
        target_height = int(pix_square_size * 0.9)
        scale_ratio = target_height / 24  # original sprite height is 24
        target_width = int(16 * scale_ratio)  # original sprite width is 16

        sprite_scaled = pygame.transform.scale(sprite, (target_width, target_height))

        # Center the sprite in the tile
        offset_x = (pix_square_size - target_width) // 2
        offset_y = (pix_square_size - target_height) // 2

        blit_position = (
            int(self._agent_location[0] * pix_square_size + offset_x + 2),
            int(self._agent_location[1] * pix_square_size + offset_y)
        )

        canvas.blit(sprite_scaled, blit_position)

        if self.render_mode == "human":
            # The following line copies our drawings from `canvas` to the visible window
            self.window.blit(canvas, canvas.get_rect())

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    raise SystemExit("Window closed by user.")
            pygame.display.update()

            # We need to ensure that human-rendering occurs at the predefined framerate.
            # The following line will automatically add a delay to
            # keep the framerate stable.
            self.clock.tick(self.metadata["render_fps"])
        else:  # rgb_array
            return np.transpose(
                np.array(pygame.surfarray.pixels3d(canvas)), axes=(1, 0, 2)
            )

    def get_P(self):
        """
        Print transition dynamics for each state-action pair.

        Displays the transition probabilities, resulting next state, whether the
        transition ends in a terminal state, and the associated reward for every
        possible action from every state in the environment.

        Returns:
            None
        """

        def action_str(action_int):
            if action_int == 0:
                return "right"
            elif action_int == 1:
                return "up"
            elif action_int == 2:
                return "left"
            elif action_int == 3:
                return "down"
            else:
                return "invalid"

        for state in range(self.observation_space.n):
            for action in range(self.action_space.n):
                print(f"state {state} action {action}: {action_str(action)}")
                lst_for_action = self.P[state][action]
                for info in lst_for_action:
                    trans_prob, nxt_state, reward, isTerminal = info
                    print(
                        f"\t\ttransition probability: {trans_prob} from {state} to {nxt_state}, which is terminal {isTerminal} and this step has reward {reward}")  # state 0, acti

        return None

    def close(self):
        """
        Closes the grid window
        """
        if self.window is not None:
            pygame.display.quit()
            pygame.quit()
