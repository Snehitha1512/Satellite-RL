from pydantic import BaseModel
from typing import List

class Observation(BaseModel):
    sat_pos: List[float]
    sat_vel: List[float]
    debris_pos: List[List[float]]
    distance_min: float
    fuel: float

class Action(BaseModel):
    thrust_x: float
    thrust_y: float

class Reward(BaseModel):
    value: float