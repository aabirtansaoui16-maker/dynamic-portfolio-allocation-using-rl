
import gymnasium as gym
import numpy as np
from gymnasium import spaces


class PortfolioEnv(gym.Env):

    def __init__(
        self,
        returns,
        initial_balance=10_000,
        transaction_cost=0.001,
        risk_penalty=1.0
    ):
        super().__init__()

        self.returns = returns.reset_index(drop=True)
        self.n_assets = returns.shape[1]
        self.initial_balance = initial_balance
        self.transaction_cost = transaction_cost
        self.risk_penalty = risk_penalty

        # Espace des actions : allocation entre les actifs
        self.action_space = spaces.Box(
            low=0,
            high=1,
            shape=(self.n_assets,),
            dtype=np.float32
        )

        # Observation : rendements précédents + poids actuels
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(self.n_assets * 2,),
            dtype=np.float32
        )

        self.current_step = 0
        self.balance = initial_balance
        self.weights = np.ones(self.n_assets) / self.n_assets

    def _get_observation(self):

        # Rendements disponibles avant la journée courante
        if self.current_step == 0:
            recent_returns = np.zeros(self.n_assets)
        else:
            recent_returns = self.returns.iloc[
                self.current_step - 1
            ].values

        observation = np.concatenate([
            recent_returns,
            self.weights
        ])

        return observation.astype(np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.current_step = 0
        self.balance = self.initial_balance
        self.weights = np.ones(self.n_assets) / self.n_assets

        observation = self._get_observation()

        info = {
            "balance": self.balance,
            "weights": self.weights.copy()
        }

        return observation, info

    def step(self, action):

        # Normalisation des allocations
        action = np.clip(action, 0, 1)

        if action.sum() == 0:
            new_weights = np.ones(self.n_assets) / self.n_assets
        else:
            new_weights = action / action.sum()

        # Turnover et frais de transaction
        turnover = 0.5 * np.sum(
            np.abs(new_weights - self.weights)
        )

        transaction_fees = turnover * self.transaction_cost

        # Rendements du jour courant
        asset_returns = self.returns.iloc[
            self.current_step
        ].values

        # Rendement du portefeuille avant frais
        portfolio_return = np.dot(
            new_weights,
            asset_returns
        )

        # Rendement net après frais
        net_return = (
            (1 - transaction_fees) * (1 + portfolio_return) - 1
        )

        # Mise à jour du capital
        self.balance *= (1 + net_return)

        # Calcul de la récompense
        reward = (
            np.log(1 + net_return)
            - self.risk_penalty * (net_return ** 2)
        )

        # Mise à jour des poids après les rendements
        updated_weights = new_weights * (1 + asset_returns)

        self.weights = updated_weights / updated_weights.sum()

        # Passage au jour suivant
        self.current_step += 1

        terminated = self.current_step >= len(self.returns)
        truncated = False

        if terminated:
            observation = np.zeros(
                self.n_assets * 2,
                dtype=np.float32
            )
        else:
            observation = self._get_observation()

        info = {
            "balance": self.balance,
            "weights": self.weights.copy(),
            "portfolio_return": net_return,
            "transaction_fees": transaction_fees,
            "turnover": turnover
        }

        return observation, reward, terminated, truncated, info
