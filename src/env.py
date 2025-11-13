import math
import numpy as np

# Use gymnasium (newer fork of gym) if available; fall back to minimal stubs
# so the module can be imported for demo/smoke runs without installing gymnasium.
try:
    import gymnasium as gym
    from gymnasium import spaces
    _GYM_AVAILABLE = True
except Exception:
    gym = None
    _GYM_AVAILABLE = False

    class _DummyBox:
        def __init__(self, low, high, dtype=np.float32):
            self.low = np.array(low, dtype=dtype)
            self.high = np.array(high, dtype=dtype)
            self.dtype = dtype

        def sample(self):
            return np.random.uniform(self.low, self.high).astype(self.dtype)

        def contains(self, x):
            x = np.array(x)
            return bool(np.all(x >= self.low) and np.all(x <= self.high))

    class _DummyEnv:
        pass

    spaces = type("spaces", (), {"Box": _DummyBox})
    gym = type("gym", (), {"Env": _DummyEnv})


class LaunchEnv(gym.Env):
    """Simple 1-step launch environment.

    Observations:
      - target_x (float): horizontal target position in meters
      - target_y (float): vertical target position in meters (unused in simple sim)
      - calib_angle_offset (float): current angle calibration (radians)
      - calib_speed_offset (float): current speed calibration (m/s)

    Actions:
      - angle (float) in radians (scaled from action space)
      - speed (float) in m/s

    Episode: 1 step (one launch). After the step the env returns done=True.
    The env implements a very simple self-calibration update after each launch
    using the observed landing location (feedback).
    """

    metadata = {"render.modes": ["human"]}

    def __init__(self, x_range=100.0, max_speed=50.0, gravity=9.81, drag_coefficient=0.0, area=0.01, mass=1.0, air_density=1.225, seed=None):
        """Add optional quadratic drag parameters.

        drag_coefficient: C_d (dimensionless)
        area: reference area (m^2)
        mass: projectile mass (kg)
        air_density: rho (kg/m^3)
        The combined drag constant k = 0.5 * rho * C_d * A / m is used in
        acceleration due to drag: a_drag = -k * v * v_vector
        """
        super().__init__()
        self.x_range = x_range  # mapping for normalized inputs if needed
        self.max_speed = max_speed
        self.g = gravity
        self.C_d = float(drag_coefficient)
        self.area = float(area)
        self.mass = float(mass)
        self.rho = float(air_density)

        # combined drag constant
        self._k = 0.5 * self.rho * self.C_d * self.area / max(1e-6, self.mass)

        # Observation: target_x, target_y, calib_angle, calib_speed
        high = np.array([x_range, x_range, np.pi, max_speed], dtype=np.float32)
        low = -high
        self.observation_space = spaces.Box(low=low, high=high, dtype=np.float32)

        # Action: angle (radians) in [-pi/2, pi/2], speed in [0, max_speed]
        self.action_space = spaces.Box(
            low=np.array([-math.pi/2, 0.0], dtype=np.float32),
            high=np.array([math.pi/2, max_speed], dtype=np.float32),
            dtype=np.float32,
        )

        # internal calibration offsets
        self.calib_angle = 0.0
        self.calib_speed = 0.0

        self._seed = seed
        self.rng = np.random.RandomState(seed)
        self._last_info = {}

    def seed(self, seed=None):
        self._seed = seed
        self.rng = np.random.RandomState(seed)

    def reset(self, *, seed=None, options=None, target_x=None, target_y=None):
        """Reset environment.

        Compatible with Gymnasium / stable-baselines3 which call `reset(seed=...)`
        and expect `(obs, info)` to be returned. For backward compatibility
        callers can still use positional `target_x`/`target_y` by name.
        """
        # If a seed is provided, reseed RNG
        if seed is not None:
            try:
                # follow gym.Env.reset semantics
                self.seed(seed)
            except Exception:
                self._seed = seed
                self.rng = np.random.RandomState(seed)

        # If no target supplied, sample a random target in front (10..x_range)
        if target_x is None:
            target_x = float(self.rng.uniform(10.0, self.x_range))
        if target_y is None:
            target_y = 0.0

        self.target_x = float(target_x)
        self.target_y = float(target_y)

        obs = np.array([self.target_x, self.target_y, self.calib_angle, self.calib_speed], dtype=np.float32)
        self._last_info = {"target_x": self.target_x, "target_y": self.target_y}

        # return observation and info dict to match gymnasium API
        info = dict(self._last_info)
        return obs, info

    def step(self, action):
        # action is [angle, speed]
        angle = float(action[0]) + self.calib_angle
        speed = float(action[1]) + self.calib_speed

        # clamp values
        angle = float(np.clip(angle, -math.pi/2 + 1e-3, math.pi/2 - 1e-3))
        speed = float(np.clip(speed, 0.0, self.max_speed))

        # If drag is zero, use closed-form range formula for speed.
        if abs(self._k) < 1e-12:
            # ballistic range on flat ground: R = v^2 * sin(2*theta) / g
            range_x = (speed ** 2) * math.sin(2.0 * angle) / self.g
            landing_x = float(range_x)
        else:
            # simulate trajectory with quadratic drag using a simple time-step
            # integrator (explicit Euler) until projectile hits ground (y<=0).
            landing_x = float(self._simulate_trajectory(angle, speed))

        # compute error to target
        error = self.target_x - landing_x

        # reward: negative absolute error, small penalty for high speed
        reward = -abs(error) - 0.01 * (speed / self.max_speed)

        done = True

        info = {
            "landing_x": landing_x,
            "target_x": self.target_x,
            "error": error,
            "used_angle": angle,
            "used_speed": speed,
        }

        # Simple calibration update: after each launch adjust calib offsets
        # so next observation includes improved offsets. This is a light-weight
        # self-calibration rule (non-learning) that uses proportional correction.
        # The learning agent can still be trained across episodes.
        kp_speed = 0.05  # how strongly to adjust speed based on error
        kp_angle = 0.001  # angle adjustment per meter error

        # If we undershot (landing_x < target_x), increase speed; else reduce.
        self.calib_speed += kp_speed * error
        # adjust angle slightly proportionally
        self.calib_angle += kp_angle * error

        # keep calibration in reasonable ranges
        self.calib_speed = float(np.clip(self.calib_speed, -0.5 * self.max_speed, 0.5 * self.max_speed))
        self.calib_angle = float(np.clip(self.calib_angle, -0.5, 0.5))

        obs = np.array([self.target_x, self.target_y, self.calib_angle, self.calib_speed], dtype=np.float32)
        self._last_info = info

        # For Gymnasium-compatible API return (obs, reward, terminated, truncated, info)
        terminated = bool(done)
        truncated = False
        return obs, reward, terminated, truncated, info

    def render(self, mode="human"):
        info = self._last_info
        if not info:
            print("No launch yet")
            return
        print(f"Target x={info['target_x']:.2f}, landed x={info['landing_x']:.2f}, error={info['error']:.2f}")

    def close(self):
        pass

    def _simulate_trajectory(self, angle, speed, dt=0.01, max_time=30.0):
        """Numerically integrate projectile motion with quadratic drag until
        y <= 0 (ground). Returns landing x coordinate.

        Uses a simple explicit integrator which is sufficient for a prototype.
        dt: time step in seconds.
        max_time: safety cap to avoid infinite loops.
        """
        # initial state
        x = 0.0
        y = 0.0
        vx = speed * math.cos(angle)
        vy = speed * math.sin(angle)

        t = 0.0
        last_x = x
        last_y = y
        while t < max_time:
            v = math.hypot(vx, vy)
            # drag acceleration components: -k * v * v_component
            ax_drag = -self._k * v * vx
            ay_drag = -self._k * v * vy

            ax = ax_drag
            ay = ay_drag - self.g

            # Euler integration
            vx_new = vx + ax * dt
            vy_new = vy + ay * dt

            x_new = x + vx * dt
            y_new = y + vy * dt

            # check for crossing ground between (x,y) and (x_new,y_new)
            if y_new <= 0.0 and t > 0:
                # linear interpolation to estimate landing x at y=0
                dy = y_new - y
                if abs(dy) < 1e-12:
                    return x_new
                frac = -y / dy
                land_x = x + frac * (x_new - x)
                return max(0.0, land_x)

            # step forward
            x, y, vx, vy = x_new, y_new, vx_new, vy_new
            last_x, last_y = x, y
            t += dt

        # reached max_time without ground impact; return current x as best-effort
        return float(x)
