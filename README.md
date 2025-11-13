# TEL_Calibration — RL-assisted launcher calibration prototype

This small prototype shows how YOLOv5 target coordinates (simulated here)
can be fed into an RL-friendly environment that executes a single launch,
receives landing feedback, and performs a simple self-calibration after the
# TEL_Calibration — RL-assisted launcher calibration prototype

This small prototype shows how YOLOv5 target coordinates (simulated here)
can be fed into an RL-friendly environment that executes a single launch,
receives landing feedback, and performs a simple self-calibration after the
first launch.

Files in this repo

- `src/env.py` — `LaunchEnv` environment (1-step ballistic model + calibration, optional drag)
- `src/agent.py` — helper functions to train/load a PPO agent and a heuristic fallback
- `main.py` — demo script that runs a few launches and prints the calibration progress
- `requirements.txt` — runtime dependencies (lightweight)
- `requirements-train.txt` — training dependencies (install when training)

Quick start (recommended)

1. Create and activate a virtualenv, upgrade packaging tools:

   python -m venv .venv
   .\.venv\Scripts\Activate
   python -m pip install --upgrade pip setuptools wheel packaging

2. Install runtime dependencies:

   pip install -r requirements.txt

3. Run the demo (uses heuristic if no model exists):

   python main.py

Training (optional)

stable-baselines3 depends on PyTorch. PyTorch wheels are platform and CUDA
version specific, so install PyTorch first with the correct command from
https://pytorch.org/get-started/locally/. Example (CPU-only):

   pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision torchaudio

Then install training dependencies and train a short model:

   pip install -r requirements-train.txt
   python main.py train

Integration notes

- Replace the simulated YOLO sampling in `main.py` with your actual YOLOv5s outputs. Convert pixel coordinates into the same physical coordinate system (meters) used by the environment.
- The `LaunchEnv` contains a simple calibration rule executed after each launch. For more robust calibration you can either train an RL policy across many episodes or implement a model-based estimator.
- Drag physics: `LaunchEnv` supports quadratic air drag (parameters: `drag_coefficient`, `area`, `mass`, `air_density`). When drag is non-zero the environment numerically integrates the projectile trajectory to compute landing location.
- Online fine-tuning: After each real launch the demo will call `agent.online_update(model, target_x, n_steps)` (if a trained model is available) to run a short on-policy fine-tune using a fixed-target environment. This lets the policy adapt quickly to observed errors.

This is a minimal prototype — I can extend it to a real YOLO input pipeline, improved physics, or a different calibration algorithm on request.
