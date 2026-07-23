from abc import ABC, abstractmethod


class BaseAgent(ABC):
    """
    Abstract base class for tabular reinforcement learning agents.

    All agents must implement:
    - act: select an action given an observation
    - train: train the agent on an environment
    - get_policy: return a deterministic policy representation
    """

    @abstractmethod
    def act(self, obs):
        """
        Select an action given the current observation.

        Parameters
        ----------
        obs : tuple
            Environment observation.

        Returns
        -------
        action : int
            Action to execute in the environment.
        """
        raise NotImplementedError

    @abstractmethod
    def train(self, env, num_episodes):
        """
        Train the agent on the given environment.

        Parameters
        ----------
        env : gymnasium.Env
        num_episodes : int
        """
        raise NotImplementedError

    @abstractmethod
    def get_policy(self):
        """
        Return the learned deterministic policy.

        Returns
        -------
        policy : object
            Policy representation (e.g. numpy array or callable).
        """
        raise NotImplementedError
