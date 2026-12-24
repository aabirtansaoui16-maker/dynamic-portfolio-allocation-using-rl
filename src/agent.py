
from stable_baselines3 import PPO


def create_agent(env, seed=42):
    """
    Création de l'agent PPO pour l'allocation dynamique du portefeuille.
    """

    model = PPO(
        policy="MlpPolicy",
        env=env,

        # Paramètres d'apprentissage
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,

        # Paramètres de la politique
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,

        # Reproductibilité et affichage
        seed=seed,
        verbose=1
    )

    return model


def train_agent(model, total_timesteps=50_000):
    """
    Entraînement de l'agent PPO.
    """

    model.learn(
        total_timesteps=total_timesteps,
        progress_bar=False
    )

    return model
