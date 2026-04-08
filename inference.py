import random
from env import SatelliteEnv
from models import Action


def random_policy():
    return Action(
        thrust_x=random.uniform(-1, 1),
        thrust_y=random.uniform(-1, 1)
    )


def run_task(task_name):
    env = SatelliteEnv()
    obs = env.reset()

    total_reward = 0
    steps = 0
    collision = False

    print(f"[START] Task: {task_name}")

    done = False
    while not done:
        action = random_policy()
        obs, reward, done, _ = env.step(action)

        total_reward += reward.value
        steps += 1

        print(f"[STEP] step={steps}, reward={reward.value:.2f}, distance={obs.distance_min:.2f}")

        if obs.distance_min < 1.5:
            collision = True

    score = 1.0 if not collision else 0.0

    print(f"[END] Task: {task_name}, Score: {score:.2f}\n")

    return score


if __name__ == "__main__":
    tasks = ["easy", "medium", "hard"]

    scores = []

    for t in tasks:
        score = run_task(t)
        scores.append(score)

    print("Final Scores:", scores)