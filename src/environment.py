import gymnasium as gym
import numpy as np
from gymnasium import spaces


class PortfolioEnv(gym.Env):
    """
    Environnement de gestion de portefeuille.

    Deux réglages corrigent l'agent statique :
    - return_scale : volatilité de chaque actif (calculée sur le TRAINING),
      pour remettre les rendements à une échelle visible par l'agent ;
    - rebalance_every : nombre de jours entre deux décisions
      (1 = chaque jour, 5 = chaque semaine, 21 = chaque mois).

    Avec les valeurs par défaut, le comportement est celui d'origine.
    """

    def __init__(
        self,
        returns,
        initial_balance=10_000,
        transaction_cost=0.001,
        risk_penalty=1.0,
        return_scale=None,      # NOUVEAU
        rebalance_every=1       # NOUVEAU
    ):
        super().__init__()

        self.returns = returns.reset_index(drop=True)
        self.data = self.returns.to_numpy(dtype=float)
        self.n_assets = returns.shape[1]
        self.initial_balance = initial_balance
        self.transaction_cost = transaction_cost
        self.risk_penalty = risk_penalty
        self.rebalance_every = rebalance_every

        if return_scale is None:
            self.return_scale = np.ones(self.n_assets)
        else:
            self.return_scale = np.asarray(return_scale, dtype=float)

        # Espace des actions : allocation entre les actifs
        self.action_space = spaces.Box(
            low=0, high=1, shape=(self.n_assets,), dtype=np.float32
        )

        # Observation : rendements récents + poids actuels
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf,
            shape=(self.n_assets * 2,), dtype=np.float32
        )

        self.current_step = 0
        self.balance = initial_balance
        self.weights = np.ones(self.n_assets) / self.n_assets

    def _get_observation(self):

        # Uniquement les jours DÉJÀ passés (pas de données futures)
        start = max(0, self.current_step - self.rebalance_every)
        past = self.data[start:self.current_step]

        if len(past) == 0:
            recent_returns = np.zeros(self.n_assets)
        else:
            # Rendement cumulé, divisé par la volatilité sur cette durée
            recent_returns = past.sum(axis=0) / (
                self.return_scale * np.sqrt(len(past))
            )

        return np.concatenate(
            [recent_returns, self.weights]
        ).astype(np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.current_step = 0
        self.balance = self.initial_balance
        self.weights = np.ones(self.n_assets) / self.n_assets

        info = {"balance": self.balance, "weights": self.weights.copy()}

        return self._get_observation(), info

    def step(self, action):

        # Normalisation des allocations
        action = np.clip(action, 0, 1)

        if action.sum() == 0:
            new_weights = np.ones(self.n_assets) / self.n_assets
        else:
            new_weights = action / action.sum()

        # Frais : payés une seule fois, au moment de la décision
        turnover = 0.5 * np.sum(np.abs(new_weights - self.weights))
        transaction_fees = turnover * self.transaction_cost

        self.weights = new_weights
        reward = 0.0
        daily_returns = []

        # On garde l'allocation jusqu'à la prochaine décision
        end = min(self.current_step + self.rebalance_every, len(self.data))

        for day in range(self.current_step, end):

            asset_returns = self.data[day]
            net_return = np.dot(self.weights, asset_returns)

            if day == self.current_step:
                net_return = (1 - transaction_fees) * (1 + net_return) - 1

            self.balance *= (1 + net_return)
            daily_returns.append(net_return)

            # Récompense : gain moins pénalité de risque
            reward += (
                np.log(1 + net_return)
                - self.risk_penalty * net_return ** 2
            )

            # Les poids dérivent avec les prix
            drifted = self.weights * (1 + asset_returns)
            self.weights = drifted / drifted.sum()

        self.current_step = end

        terminated = self.current_step >= len(self.data)

        if terminated:
            observation = np.zeros(self.n_assets * 2, dtype=np.float32)
        else:
            observation = self._get_observation()

        info = {
            "balance": self.balance,
            "weights": self.weights.copy(),
            "target_weights": new_weights.copy(),
            "daily_returns": daily_returns,
            "portfolio_return": np.prod(1 + np.array(daily_returns)) - 1,
            "transaction_fees": transaction_fees,
            "turnover": turnover
        }

        return (
            observation, float(reward),
            terminated, False, info
        )
