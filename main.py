"""Demo entrypoint for the launch-calibration RL prototype.

This script demonstrates:
- how to feed a (simulated) YOLO target x position into the environment
- how the environment applies a simple self-calibration after the first launch
- how to use the heuristic or a trained PPO model (if available) to choose actions

Usage:
  - python main.py          # run the demo (no training)
  - python main.py train    # perform a short training run (requires stable-baselines3)

Note: In a real integration replace the simulated YOLO sampling with your
actual YOLOv5s outputs (convert pixel coords -> meters / world frame).
"""

import sys
import time
import numpy as np

from src.env import LaunchEnv
from src import agent


def run_demo(train=False):
	env = LaunchEnv(x_range=100.0, max_speed=60.0)

	if train:
		print("Training short PPO model (this may take a few minutes)...")
		# lightweight training for demonstration; requires stable-baselines3
		model = agent.train_agent(lambda: LaunchEnv(x_range=100.0, max_speed=60.0), timesteps=2000)
	else:
		try:
			model = agent.load_model()
			if model is None:
				print("No saved model found, using heuristic fallback.")
		except ImportError:
			print("stable-baselines3 not available; using heuristic fallback.")
			model = None

	# Run a few launches to show calibration in effect
	for i in range(6):
		# Simulate YOLOv5 supplying a target_x in meters; replace with real data
		target_x = float(np.random.uniform(15.0, 90.0))
		obs, info = env.reset(target_x=target_x)

		# Choose action (model or heuristic)
		try:
			action = agent.get_action(model, obs)
		except Exception:
			# fallback to heuristic if something goes wrong
			action = agent.heuristic_action_for_target(target_x, max_speed=env.max_speed)

		step_ret = env.step(action)
		# Support both Gym (obs, reward, done, info) and Gymnasium
		# (obs, reward, terminated, truncated, info)
		if isinstance(step_ret, tuple) and len(step_ret) == 5:
			obs2, reward, terminated, truncated, info = step_ret
			done = bool(terminated or truncated)
		else:
			obs2, reward, done, info = step_ret

		print(f"Launch {i+1}: target_x={target_x:.2f}")
		print(f"  action(angle,speed)=({action[0]:.3f},{action[1]:.2f})")
		print(f"  landing_x={info['landing_x']:.2f}, error={info['error']:.2f}, reward={reward:.3f}")
		print(f"  calibration now angle_offset={env.calib_angle:.4f}, speed_offset={env.calib_speed:.3f}\n")
		time.sleep(0.2)
		# If we have a trained model, perform a short online fine-tuning update
		# using the observed target and feedback. This allows the policy to
		# quickly adapt after a real launch.
		if model is not None:
			try:
				print("  -> performing online fine-tuning (few steps)")
				agent.online_update(model, target_x, n_steps=256, max_speed=env.max_speed)
				print("  -> online fine-tune complete\n")
			except Exception as e:
				print(f"  -> online update failed: {e}\n")


if __name__ == "__main__":
	do_train = len(sys.argv) > 1 and sys.argv[1].lower() == "train"
	run_demo(train=do_train)

