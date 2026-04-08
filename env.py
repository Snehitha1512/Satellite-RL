import numpy as np
from models import Observation, Action, Reward


class SatelliteEnv:
    def __init__(self):
        self.max_steps = 50
        self.reset()

    def reset(self):
        # Randomize starting position (IMPORTANT)
        self.sat_pos = np.random.uniform(-2, 2, size=2)
        self.sat_vel = np.array([1.0, 0.5])

        # Random debris positions (makes task non-trivial)
        self.debris_pos = [
            np.random.uniform(4, 8, size=2),
            np.random.uniform(-8, -4, size=2)
        ]

        # Faster debris → real danger
        self.debris_vel = [
            np.array([-0.6, -0.4]),
            np.array([0.5, -0.3])
        ]

        self.fuel = 100.0
        self.steps = 0

        return self._get_obs()

    def _get_obs(self):
        distances = [np.linalg.norm(self.sat_pos - d) for d in self.debris_pos]

        return Observation(
            sat_pos=self.sat_pos.tolist(),
            sat_vel=self.sat_vel.tolist(),
            debris_pos=[d.tolist() for d in self.debris_pos],
            distance_min=min(distances),
            fuel=self.fuel
        )

    def step(self, action: Action):
        thrust_scale = 0.1

        # Apply thrust
        thrust = np.array([action.thrust_x, action.thrust_y]) * thrust_scale
        self.sat_vel += thrust
        self.fuel -= np.linalg.norm(thrust)

        # Update positions
        self.sat_pos += self.sat_vel

        for i in range(len(self.debris_pos)):
            self.debris_pos[i] += self.debris_vel[i]

        self.steps += 1

        # Distance calculation
        distances = [np.linalg.norm(self.sat_pos - d) for d in self.debris_pos]
        min_dist = min(distances)

        # ---------------------------
        # 🔥 FIXED REWARD FUNCTION
        # ---------------------------
        reward_val = 0

        # Stay far from debris
        reward_val += min_dist * 0.1

        # Penalize fuel usage
        reward_val -= np.linalg.norm(thrust) * 0.2

        # Penalize being too close (gradual penalty)
        if min_dist < 3:
            reward_val -= (3 - min_dist) * 2

        done = False

        # Collision (strong penalty)
        if min_dist < 1.5:
            reward_val -= 300
            done = True

        # Episode end
        if self.steps >= self.max_steps:
            done = True

        return self._get_obs(), Reward(value=reward_val), done, {}

    def state(self):
        return {
            "sat_pos": self.sat_pos.tolist(),
            "fuel": self.fuel
        }