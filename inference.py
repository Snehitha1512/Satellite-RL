import os

API_BASE_URL = os.getenv("API_BASE_URL", "")
MODEL_NAME = os.getenv("MODEL_NAME", "")
HF_TOKEN = os.getenv("HF_TOKEN")

import random
from env import SatelliteEnv
from models import Action
from openai import OpenAI
from fastapi import FastAPI
from env import SatelliteEnv
from models import Action

app = FastAPI()

env = SatelliteEnv()


@app.post("/reset")
def reset():
    obs = env.reset()
    return {"state": obs.dict()}


@app.post("/step")
def step(action: dict):
    act = Action(**action)
    obs, reward, done, _ = env.step(act)

    return {
        "state": obs.dict(),
        "reward": reward.value,
        "done": done
    }


@app.get("/state")
def state():
    return {"state": env.get_state().dict()}

client = OpenAI(
    base_url=API_BASE_URL,
    api_key=HF_TOKEN
)

def random_policy():
    return Action(
        thrust_x=random.uniform(-1, 1),
        thrust_y=random.uniform(-1, 1)
    )

def predict(input_data=None): 
    print("[START] Task: easy")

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

    print("[END] Result:", result)

    return result