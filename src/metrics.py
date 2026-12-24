
import numpy as np


def calculate_metrics(daily_returns, balances):
    """
    Calcule les principales métriques de performance d'un portefeuille.

    Parameters
    ----------
    daily_returns : array-like
        Rendements journaliers nets du portefeuille.
    balances : array-like
        Évolution du capital, incluant le capital initial.

    Returns
    -------
    dict
        Rendement total, volatilité annualisée, ratio de Sharpe
        et drawdown maximal.
    """

    daily_returns = np.asarray(daily_returns, dtype=float)
    balances = np.asarray(balances, dtype=float)

    if len(daily_returns) == 0 or len(balances) < 2:
        raise ValueError("Les séries de rendements et de capital sont trop courtes.")

    if len(balances) != len(daily_returns) + 1:
        raise ValueError(
            "Le nombre de soldes doit être égal au nombre de rendements + 1."
        )

    total_return = balances[-1] / balances[0] - 1

    annualized_volatility = (
        np.std(daily_returns, ddof=1) * np.sqrt(252)
        if len(daily_returns) > 1 else 0.0
    )

    daily_std = np.std(daily_returns, ddof=1) if len(daily_returns) > 1 else 0.0

    sharpe_ratio = (
        np.mean(daily_returns) / daily_std * np.sqrt(252)
        if daily_std > 0 else 0.0
    )

    running_max = np.maximum.accumulate(balances)
    drawdowns = balances / running_max - 1
    max_drawdown = np.min(drawdowns)

    return {
        "total_return": total_return,
        "annualized_volatility": annualized_volatility,
        "sharpe_ratio": sharpe_ratio,
        "max_drawdown": max_drawdown
    }
