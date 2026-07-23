import numpy as np
from .utils import get_idx

def generate_episode(env, policy, epsilon=0.1):
    """
    Generate one episode following an epsilon-greedy behavior policy
    derived from the current deterministic policy table.

    The environment is assumed to follow Gymnasium's API:
    obs, info = env.reset()
    next_obs, reward, terminated, truncated, info = env.step(action)

    Parameters
    ----------
    env : gymnasium.Env
        Blackjack environment (e.g., Blackjack-v1).
    policy : np.ndarray
        Deterministic policy table with shape (18, 10, 2), where
        policy[ps, dc, ua] ∈ {0, 1} corresponds to:
            0 = STICK, 1 = HIT.
        Indices are obtained from get_idx(obs).
    epsilon : float, optional
        Exploration probability for epsilon-greedy action selection.
        With probability epsilon, a random action is chosen.

    Returns
    -------
    episode : list[tuple]
        A list of (obs, action, reward) tuples for each timestep.
        'obs' is the observation before taking 'action'.
    """

    episode = []
    obs, _ = env.reset()
    terminated, truncated = False, False

    while not terminated and not truncated:
        ps, dc, ua = get_idx(obs)

        # epsilon-greedy behavior
        if np.random.rand() < epsilon:
            action = int(env.action_space.sample())
        else:
            action = int(policy[ps, dc, ua])

        next_obs, reward, terminated, truncated, _ = env.step(action)
        episode.append((obs, action, reward))
        obs = next_obs

    return episode

def training_mc(env, num_episodes, gamma=1.0, min_epsilon=0.05):
    """
    Train a tabular Monte Carlo control agent (first-visit) on Blackjack
    using an epsilon-greedy behavior policy and greedy policy improvement.

    This implements on-policy Monte Carlo control:
    - Generate full episodes using an epsilon-greedy policy derived from the
      current policy table.
    - Compute returns G by traversing the episode in reverse.
    - Update Q(s,a) using first-visit Monte Carlo estimates:
          Q(s,a) <- average of returns observed after first visit of (s,a)
    - Improve the policy greedily w.r.t. Q:
          pi(s) <- argmax_a Q(s,a)

    Note
    ----
    True "exploring starts" (choosing the initial state-action pair arbitrarily)
    is not guaranteed in the standard Blackjack environment; epsilon-greedy
    exploration is used instead.

    Parameters
    ----------
    env : gymnasium.Env
        Blackjack environment (e.g., Blackjack-v1).
    num_episodes : int
        Number of training episodes.
    gamma : float, optional
        Discount factor in [0, 1]. For episodic Blackjack, gamma=1.0 is common.
    min_epsilon : float, optional
        Lower bound for epsilon in the decay schedule.

    Returns
    -------
    policy : np.ndarray
        Learned deterministic greedy policy table of shape (18, 10, 2).
    q : np.ndarray
        Learned action-value function Q with shape (18, 10, 2, 2).
        q[ps, dc, ua, a] estimates expected return from (s,a).
    """
    # Deterministic policy table: pi(s) in {0,1}
    policy = np.random.randint(2, size=(18, 10, 2))

    # Action-value table Q(s,a). Initialize to zeros for an unbiased start.
    q = np.zeros((18, 10, 2, 2), dtype=np.float64)

    # First-visit MC needs tracking sums and counts to compute averages.
    returns_sum = np.zeros((18, 10, 2, 2), dtype=np.float64)
    returns_count = np.zeros((18, 10, 2, 2), dtype=np.float64)

    for i in range(num_episodes):
        epsilon = max(min_epsilon, 1.0 / (i + 1))

        episode = generate_episode(env, policy, epsilon=epsilon)
        visited = set()
        g = 0.0

        # Traverse backwards to compute returns
        for obs, action, reward in reversed(episode):
            ps, dc, ua = get_idx(obs)
            key = (ps, dc, ua, action)

            g = reward + gamma * g

            # First-visit update
            if key not in visited:
                returns_sum[key] += g
                returns_count[key] += 1.0
                q[key] = returns_sum[key] / returns_count[key]

                # Greedy policy improvement
                policy[ps, dc, ua] = int(np.argmax(q[ps, dc, ua]))
                visited.add(key)

    return policy, q