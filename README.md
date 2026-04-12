---

title: Satellite RL
emoji: 🛰️
colorFrom: blue
colorTo: purple
sdk: docker
app_file: app.py
pinned: false
---

# 🛰️ Satellite Collision Avoidance using Reinforcement Learning

This project simulates a real-world space scenario where a satellite must avoid collisions with moving debris in orbit using reinforcement learning.


Project Overview:
This project is to stimulate a real-world space scenerio of a satellite moving to avoid collision with moving debris in its orbit. Our goal is to train an AI agent that can learn how to navigate safely while also focusing of minimisation of fuel usage. This project implements Reinforcement Learning instead of traditional manual rules where the AI agent automatically learns through trial and error using the interaction with the stipulated environment.
This project is deployed using Docker on Hugging Face Spaces for reproducible execution.

Main Motive:
This idea has been developed by seeing the lauch of increasing number of satellites every year and how randomly debris moves in space which poses a serious threat for many satellites because the collision of them damages the satellite costing a fortune. So collision avoidance is becoming a critical problem in space operations, even a small mistake can lead to catastrophic failures.
This project aims to model a simplified version of this problem and explore how AI can learn safe navigation strategies in such dynamic environments.

Environment Design:
A custom simulation environment was built where:
->A satellite moves in 2D space with position and velocity
->Multiple debris objects move with fixed velocities
->The system updates continuously at each step making the learning continuous

Observation Space:
The agent receives the following state:
->Satellite position (x, y)(in 2D)
->Satellite velocity (vx, vy)(in 2D)
->Minimum distance to nearest debris
->Remaining fuel

Action Space:
The agent can take discrete actions:
->No thrust
->Move left / right / up / down

Reward Function:
It is designed in such a way that the model gets strictly criticized, discouraging risky behaviour and also penalised for the fuel usage.
->The agent receives positive reward for maintaining distance from nearby debris
->A small penalty is applied for fuel usage to promote efficiency
->When the satellite gets too close to debris, a gradual penalty is applied based on the distance
->A large negative reward (~ -300) is given for collisions(strict criticism)

Reinforcement Learning Technique:
A Deep Q-Learning framework was used, provided with several advanced techniques to improve learning stability, increasing accuracy and performance:
->Dueling DQN:
The network is split into two streams:
Value stream → estimates how good the current state is
Advantage stream → estimates which actions are better
This helps the model make decisions more efficiently, especially in states where many actions are similarly safe.
->Double DQN:
Standard DQN tends to overestimate action values.
Double DQN reduces this by:
Using the main network to select actions
Using a target network to evaluate them
This results in more stable and realistic learning blending with the real-world without much effort.
->Prioritized Experience Replay (PER)
Instead of learning from past experiences randomly, the agent:
Prioritizes important experiences (like collisions or near-misses) and learns more from them
This significantly improves learning speed and behavior correction.
->Target Network
A separate target network is used to compute stable Q-value targets.
It is updated periodically to prevent rapid fluctuations during training.
->State Normalization
Input values (position, velocity, distance, fuel) are scaled to a consistent range before being fed into the network.
This improves training stability and convergence speed.

Results:
During training:
->The agent initially performs poorly, with frequent collisions
->As training goes on, it learns safer navigation strategies decreasing collision rates significantly.
->Rewards increase and become more consistent
Final Performance:
->Average Reward (last 20 episodes): ~200+
->Collision Rate (last 20 episodes): ~15%
->Inference logs follow OpenEnv format: [START], [STEP], [END]

This demonstrates that the agent has learned effective collision avoidance behavior, though some instability remains.

Limitations:
->The environment is simplified (2D space, limited number of debris objects)
->Debris follows predictable motion patterns and collisions still occur
->No separate evaluation phase with exploration turned off

How to Run:
1. Install dependencies
pip install numpy torch matplotlib pydantic
2. Run training
python dqn_train.py

Output:
The system generates:
->Training logs showing:
  reward per episode
  moving average reward
  collision rate
->A visualization file:
training_curve.png showing reward trends and collision rate over time

Conclusion:
This project though not perfectly tailored to practical real-world system, it has proved that by developing a little more we can avoid most of the collisions in space. It shows how Reinforcement Learning has made it easier to solve such a huge problem. By combining multiple DQN improvements, the agent achieves strong performance and learns meaningful navigation behavior. While not fully optimal, the system provides a solid foundation for more advanced and realistic space navigation models. By time, we can also improve by constant monitoring of the satellite by the agent itself calculating the debris direction and speed and automatically adjust itself to avoid the collision.