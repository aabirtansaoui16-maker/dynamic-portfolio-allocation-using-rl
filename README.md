# Dynamic Portfolio Allocation Using Reinforcement Learning

## 1. Project Overview

This project explores the use of **Reinforcement Learning (RL)** for dynamic portfolio allocation. The objective is to develop an intelligent agent capable of learning how to allocate capital among different financial assets while balancing portfolio returns and risk.

The agent is trained using **Proximal Policy Optimization (PPO)**, a policy-gradient reinforcement learning algorithm.

Unlike a traditional fixed-weight portfolio, the proposed agent periodically adjusts portfolio allocations based on recent market information.

## 2. Assets

The portfolio consists of four financial assets:

- **SPY** – S&P 500 ETF, representing the US equity market.
- **TLT** – Long-term US Treasury bonds ETF.
- **GLD** – Gold ETF.
- **SHV** – Short-term US Treasury bonds ETF.

The initial portfolio capital is set to **$10,000**.

## 3. Project Methodology

The project follows these main steps:

1. **Data Collection:** Retrieve historical market prices for the selected assets and calculate daily returns.
2. **Data Preparation:** Organize the data into training, validation, and testing sets. Normalize return observations using statistics calculated from the training period.
3. **Environment Design:** Develop a custom portfolio environment using Gymnasium, where the agent observes market information and selects portfolio weights.
4. **Agent Training:** Train a PPO agent using Stable-Baselines3.
5. **Evaluation:** Compare the learned strategy against traditional portfolio allocation strategies.

### Portfolio Rebalancing

The agent makes a new allocation decision every **21 trading days** (approximately one trading month).

Between two decisions, portfolio weights evolve according to asset returns. Transaction costs are taken into account when the portfolio is rebalanced.

### Reinforcement Learning Setup

- **State:** Recent asset returns and current portfolio weights.
- **Action:** New portfolio allocation weights.
- **Reward:** A reward function designed to encourage portfolio growth while penalizing excessive risk.
- **Algorithm:** Proximal Policy Optimization (PPO).

Portfolio allocations are long-only, and the weights sum to 100%.

## 4. Dataset

The historical data is divided chronologically into three subsets:

| Dataset | Period | Purpose |
|---|---|---|
| Training | 2007–2017 | Learn the portfolio allocation policy |
| Validation | 2018–2019 | Evaluate and validate the agent |
| Testing | 2020–2025 | Assess performance on unseen data |

Normalization parameters are calculated using training data only and then applied consistently to validation and test data to prevent data leakage.

## 5. Portfolio Strategies

The PPO agent is evaluated against three reference strategies:

- **Equal Weight:** Allocates an equal proportion of capital to each asset.
- **Fixed Allocation:** Uses a constant portfolio allocation.
- **Minimum Variance:** Seeks to minimize portfolio volatility.

Performance is assessed using:

- **Total Return:** Overall portfolio growth.
- **Volatility:** Variability of portfolio returns.
- **Sharpe Ratio:** Return relative to the level of risk.
- **Maximum Drawdown:** Largest peak-to-trough portfolio decline.

To assess the stability of PPO training, experiments are conducted using three different random seeds.

## 6. Repository Structure

```text
portfolio-rl/
│
├── data/
│   ├── raw/
│   │   └── asset_prices.csv
│   └── processed/
│       ├── train_returns.csv
│       ├── validation_returns.csv
│       └── test_returns.csv
│
├── notebooks/
│   ├── 01_data_collection.ipynb
│   ├── 02_environment_test_quotien.ipynb
│   └── 04_agent_corrige_chaque21j.ipynb
│
├── src/
│   ├── agent.py
│   ├── baselines.py
│   ├── environment.py
│   └── metrics.py
│
├── results/
│   ├── figures/
│   └── models/
│       └── ppo_portfolio_model.zip
│
├── requirements.txt
└── README.md
```

## 7. Installation

Clone the repository:

```bash
git clone https://github.com/aabirtansaoui16-maker/portfolio-rl.git
cd portfolio-rl
```

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

## 8. Running the Project

Launch Jupyter Notebook:

```bash
jupyter notebook
```

The notebooks are organized in execution order:

1. `01_data_collection.ipynb` – Data collection and preparation.
2. `02_environment_test_quotien.ipynb` – Portfolio environment implementation and testing.
3. `04_agent_corrige_chaque21j.ipynb` – PPO agent training, evaluation, and strategy comparison.

Run the notebooks in this order to follow the complete project workflow.

## 9. Results

The project evaluates whether a PPO-based agent can learn an adaptive portfolio allocation strategy and how its performance compares with traditional approaches.

The results include portfolio performance metrics, capital evolution plots, and allocation distribution visualizations.

The experiments also highlight the importance of evaluating both returns and risk, rather than relying on total return alone.

## 10. Technologies

- Python
- NumPy
- Pandas
- Matplotlib
- Gymnasium
- Stable-Baselines3
- PyTorch
- Jupyter Notebook
- yfinance

## 11. Authors

Academic project – ENSIAS


TANSAOUI Aabir &
ICHI Imane

**Topic:** Dynamic Portfolio Allocation Using Reinforcement Learning

**Algorithm:** Proximal Policy Optimization (PPO)
