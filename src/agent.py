import os
import math
import numpy as np


def train_agent(env_creator, timesteps=10000, model_path="models/ppo_launch"):
    """Train a PPO agent on the provided env creator (callable that returns env).

    Saves the model to model_path + '.zip'. Returns the trained model.
    """
    # import stable-baselines3 lazily to avoid hard import-time dependency
    try:
        from stable_baselines3 import PPO
        from stable_baselines3.common.vec_env import DummyVecEnv
    except Exception as e:
        raise ImportError("stable-baselines3 is required for training. Install from requirements.txt") from e

    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    env = DummyVecEnv([env_creator])
    model = PPO("MlpPolicy", env, verbose=1)
    model.learn(total_timesteps=timesteps)
    model.save(model_path)
    return model


def load_model(model_path="models/ppo_launch"):
    if not os.path.exists(model_path + ".zip"):
        return None
    try:
        from stable_baselines3 import PPO
    except Exception as e:
        raise ImportError("stable-baselines3 is required to load saved models. Install from requirements.txt") from e
    return PPO.load(model_path)


def heuristic_action_for_target(target_x, max_speed=50.0, angle_guess=0.4, g=9.81):
    """Compute a simple heuristic action: choose an angle and the speed needed
    to reach target_x using the range formula.
    """
    # Ensure angle is in range
    theta = float(angle_guess)
    s2 = math.sin(2.0 * theta)
    if abs(s2) < 1e-3:
        s2 = 1e-3 if s2 >= 0 else -1e-3
    v = math.sqrt(max(0.0, target_x * g / s2))
    v = float(np.clip(v, 0.0, max_speed))
    return np.array([theta, v], dtype=np.float32)


def get_action(model, observation, env=None):
    """Return an action given a model and observation.

    If model is None, uses the heuristic action.
    Observation is expected: [target_x, target_y, calib_angle, calib_speed]
    """
    # observation may be a numpy array
    target_x = float(observation[0])
    if model is None:
        return heuristic_action_for_target(target_x)

    # stable-baselines3 expect vectorized observations; if env is provided
    # and the model was trained on VecEnv, call predict directly.
    action, _ = model.predict(observation, deterministic=True)
    return action


def online_update(model, target_x, n_steps=256, max_speed=60.0):
    """Perform a short online fine-tuning of the given model for the specific
    `target_x` observed in a real launch. This creates a small VecEnv that
    always resets to the observed target and runs `model.learn` for a few
    timesteps so the policy adapts to the observed error.

    This is a light-weight, sample-efficient step intended to be called after
    each real launch to quickly adapt the policy. It requires stable-baselines3.
    """
    if model is None:
        return None

    try:
        from stable_baselines3.common.vec_env import DummyVecEnv
    except Exception as e:
        raise ImportError("stable-baselines3 is required for online updates") from e

    # Import the environment class lazily to avoid import issues when module is loaded
    try:
        from src.env import LaunchEnv
    except Exception:
        # fallback if package path differs
        from env import LaunchEnv

    class FixedTargetEnv(LaunchEnv):
        def __init__(self, fixed_target_x):
            # keep same dynamics but fix the reset target
            super().__init__(x_range=max(200.0, fixed_target_x * 2.0), max_speed=max_speed)
            self._fixed_target_x = float(fixed_target_x)

        def reset(self, *, seed=None, options=None, target_x=None, target_y=None):
            return super().reset(seed=seed, options=options, target_x=self._fixed_target_x, target_y=0.0)

    # Build a small vectorized env that always exposes the same target
    new_env = DummyVecEnv([lambda: FixedTargetEnv(target_x)])

    # Save old env and set new one temporarily
    old_env = None
    try:
        old_env = model.get_env()
    except Exception:
        old_env = None

    model.set_env(new_env)
    # perform a short learn call to adapt. Keep verbose=0 to reduce noise.
    model.learn(total_timesteps=n_steps)

    # restore old env if present
    if old_env is not None:
        model.set_env(old_env)

    return model
