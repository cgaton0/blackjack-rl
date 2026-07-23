from itertools import product
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from agents.utils import get_idx

ACTION_TO_LABEL = {0: "STICK", 1: "HIT"}

def list_all_states():
    """
    Return the list of all non-terminal Blackjack states used in this project.

    States follow Gym/Gymnasium convention:
        (player_sum, dealer_showing, usable_ace)

    Returns
    -------
    states : list[tuple]
        All combinations of player_sum in [4..21], dealer_showing in [1..10],
        usable_ace in {True, False}.
    """
    return list(product(range(4, 22), range(1, 11), [True, False]))


def get_action(policy, obs, env=None):
    """
    Get an action from either a tabular policy or a callable policy.

    Parameters
    ----------
    policy : np.ndarray or callable
        - If np.ndarray: shape (18, 10, 2) with actions {0,1}
        - If callable: policy(obs, env) -> action OR policy(obs) -> action
    obs : tuple
        (player_sum, dealer_showing, usable_ace)
    env : gymnasium.Env, optional
        Only needed for policies that require the env (e.g. random).

    Returns
    -------
    action : int
        0 (STICK) or 1 (HIT)
    """
    if callable(policy):
        try:
            return int(policy(obs, env))
        except TypeError:
            return int(policy(obs))

    ps, dc, ua = get_idx(obs)
    return int(policy[ps, dc, ua])


def policy_actions_over_states(policy, states, env=None):
    """
    Compute the action taken by a policy over a list of states.

    Returns
    -------
    actions : list[int]
        One action per state in 'states'.
    """
    return [get_action(policy, s, env=env) for s in states]


def policy_disagreement(policy_a, policy_b, env_a=None, env_b=None):
    """
    Count how many states have different actions between two policies.

    Parameters
    ----------
    policy_a, policy_b : np.ndarray or callable
        Policies to compare.
    env_a, env_b : gymnasium.Env, optional
        Environment objects if needed by callable policies.

    Returns
    -------
    n_diff : int
        Number of states where actions differ.
    diff_rate : float
        Fraction of differing states.
    """
    states = list_all_states()
    a_actions = policy_actions_over_states(policy_a, states, env=env_a)
    b_actions = policy_actions_over_states(policy_b, states, env=env_b)

    diffs = [aa != bb for aa, bb in zip(a_actions, b_actions)]
    n_diff = int(np.sum(diffs))
    return n_diff, n_diff / len(states)


def plot_policy_comparison(policy_a, policy_b, title="", env_a=None, env_b=None):
    """
    Visualize policy_a actions across all states and mark agreement with policy_b.

    This is useful to compare:
    - MC policy vs baseline heuristic
    - MC policy vs "greedy from Q"
    - baseline vs baseline

    Parameters
    ----------
    policy_a, policy_b : np.ndarray or callable
        Policies to compare.
    title : str
        Plot title.
    env_a, env_b : gymnasium.Env, optional
        Envs if callable policies require them.
    """
    states = list_all_states()
    df = pd.DataFrame(states, columns=["Player sum", "Dealer", "Usable ace"])

    a_actions = policy_actions_over_states(policy_a, states, env=env_a)
    b_actions = policy_actions_over_states(policy_b, states, env=env_b)

    df["Action"] = [ACTION_TO_LABEL[a] for a in a_actions]
    df["Match"] = ["Yes" if a == b else "No" for a, b in zip(a_actions, b_actions)]

    g = sns.relplot(
        data=df,
        x="Dealer",
        y="Player sum",
        hue="Action",
        style="Match",
        kind="scatter",
        s=180,
        col="Usable ace",
        col_order=[True, False],
        style_order=["Yes", "No"],
        palette="Set1",
    )
    g.fig.suptitle(title, fontsize=16)
    plt.tight_layout()
    plt.show()