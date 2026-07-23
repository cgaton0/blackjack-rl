def random_policy(env):
    """Uniform random policy."""
    return env.action_space.sample()