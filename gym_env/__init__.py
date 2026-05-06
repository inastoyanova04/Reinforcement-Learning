from gymnasium.envs.registration import register

register(
    id="GridWorld-v1",
    entry_point="gym_env.envs.grid_world:GridWorldEnv",
)

