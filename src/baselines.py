
import numpy as np
from scipy.optimize import minimize


def markowitz_weights(historical_returns):

    n_assets = historical_returns.shape[1]

    # Il faut au moins deux observations pour calculer la covariance
    if len(historical_returns) < 2:
        return np.ones(n_assets) / n_assets

    mean_returns = historical_returns.mean().values
    covariance = historical_returns.cov().values

    # Vérification des données
    if not np.isfinite(covariance).all():
        return np.ones(n_assets) / n_assets

    # Mise à l'échelle et régularisation numérique
    covariance = covariance * 1_000_000
    covariance += np.eye(n_assets) * 1e-8

    initial_weights = np.ones(n_assets) / n_assets

    def portfolio_variance(weights):
        return weights @ covariance @ weights

    constraints = [
        {"type": "eq", "fun": lambda w: np.sum(w) - 1}
    ]

    bounds = [(0, 1)] * n_assets

    result = minimize(
        portfolio_variance,
        initial_weights,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"maxiter": 1000, "ftol": 1e-12}
    )

    if result.success and np.isfinite(result.x).all():
        return result.x

    # Allocation égale en cas d'échec numérique
    return initial_weights
