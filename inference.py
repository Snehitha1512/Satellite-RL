import random
from env import SatelliteEnv
from models import Action

def random_policy():
    return Action(
        thrust_x=random.uniform(-1, 1),
        thrust_y=random.uniform(-1, 1)
    )

def run():
    env = SatelliteEnv()

    total_reward = 0
    obs = env.reset()

    done = False
    steps = 0
    collision = False

    while not done:
        action = random_policy()
        obs, reward, done, _ = env.step(action)

        total_reward += reward.value
        steps += 1

        if obs.distance_min < 1.0:
            collision = True

    result = {
        "total_reward": total_reward,
        "steps": steps,
        "collision": collision,
        "survival_ratio": steps / env.max_steps,
        "fuel_ratio": obs.fuel / 100,
        "avg_distance": obs.distance_min / 20
    }

    print("Baseline Result:", result)

if __name__ == "__main__":
    run()