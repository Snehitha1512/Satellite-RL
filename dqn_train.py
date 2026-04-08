"""
dqn_train_v2.py  —  Satellite Collision Avoidance
Upgrades over v1:
  • Dueling DQN architecture
  • Double DQN targets (decoupled selection / evaluation)
  • Prioritized Experience Replay (PER)
  • Faster epsilon decay + lower floor
  • Collision-rate tracked separately in plots
"""
import numpy as np
import random
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from collections import deque

from env import SatelliteEnv
from models import Action

# ─────────────────────────────────────────────
#  ACTIONS
# ─────────────────────────────────────────────
ACTIONS = [
    (0,  0),
    (1,  0),
    (-1, 0),
    (0,  1),
    (0, -1),
]

# ─────────────────────────────────────────────
#  HYPERPARAMETERS
# ─────────────────────────────────────────────
STATE_SIZE          = 6
ACTION_SIZE         = len(ACTIONS)
LR                  = 3e-4
GAMMA               = 0.99
BATCH_SIZE          = 64
MEMORY_SIZE         = 20_000
MIN_REPLAY_SIZE     = 1_000
TARGET_UPDATE_STEPS = 300
GRAD_CLIP           = 1.0
EPISODES            = 500

# Epsilon: reaches ~0.02 by episode ~480
EPSILON_START       = 1.0
EPSILON_MIN         = 0.02
EPSILON_DECAY       = 0.992

# PER parameters
PER_ALPHA           = 0.6   # 0 = uniform, 1 = full priority
PER_BETA_START      = 0.4   # importance-sampling correction, annealed to 1.0
PER_BETA_FRAMES     = 80_000
PER_EPSILON         = 1e-6  # floor so no transition ever has 0 priority

# ─────────────────────────────────────────────
#  STATE NORMALISATION
# ─────────────────────────────────────────────
OBS_SCALE = np.array(
    [1000., 1000., 10., 10., 500., 100.],
    dtype=np.float32
)

def get_state(obs) -> np.ndarray:
    raw = np.array(
        obs.sat_pos + obs.sat_vel + [obs.distance_min, obs.fuel],
        dtype=np.float32
    )
    return raw / OBS_SCALE


# ─────────────────────────────────────────────
#  DUELING DQN
#
#  Splits Q(s,a) = V(s) + A(s,a) - mean_a[A(s,a)]
#  V learns "how good is this state overall"
#  A learns "which action is relatively better"
#  Great for states where most actions are equally
#  safe — the network doesn't have to re-learn
#  V(s) separately for every action branch.
# ─────────────────────────────────────────────
class DuelingDQN(nn.Module):
    def __init__(self, state_size: int, action_size: int):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(state_size, 128), nn.ReLU(),
            nn.Linear(128, 128),        nn.ReLU(),
        )
        self.value_stream = nn.Sequential(
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, 1),
        )
        self.advantage_stream = nn.Sequential(
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, action_size),
        )
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, nonlinearity='relu')
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.shared(x)
        V    = self.value_stream(feat)
        A    = self.advantage_stream(feat)
        return V + (A - A.mean(dim=1, keepdim=True))


# ─────────────────────────────────────────────
#  PRIORITIZED EXPERIENCE REPLAY
#
#  Collision transitions have high TD error
#  → high priority → replayed more often
#  → network is forced to learn to avoid them
#  instead of drowning them in safe-state noise.
# ─────────────────────────────────────────────
class PrioritizedReplayBuffer:
    def __init__(self, capacity: int, alpha: float):
        self.capacity   = capacity
        self.alpha      = alpha
        self.buffer     = []
        self.pos        = 0
        self.priorities = np.zeros(capacity, dtype=np.float32)

    def push(self, state, action, reward, next_state, done):
        max_priority = self.priorities.max() if self.buffer else 1.0
        if len(self.buffer) < self.capacity:
            self.buffer.append((state, action, reward, next_state, done))
        else:
            self.buffer[self.pos] = (state, action, reward, next_state, done)
        self.priorities[self.pos] = max_priority
        self.pos = (self.pos + 1) % self.capacity

    def sample(self, batch_size: int, beta: float):
        n          = len(self.buffer)
        priorities = self.priorities[:n]
        probs      = priorities ** self.alpha
        probs     /= probs.sum()

        indices = np.random.choice(n, batch_size, replace=False, p=probs)
        samples = [self.buffer[i] for i in indices]

        # Importance-sampling weights correct for biased sampling
        weights = (n * probs[indices]) ** (-beta)
        weights /= weights.max()
        weights  = torch.tensor(weights, dtype=torch.float32)

        states, actions, rewards, next_states, dones = zip(*samples)
        return (
            torch.tensor(np.stack(states),      dtype=torch.float32),
            torch.tensor(actions,               dtype=torch.long),
            torch.tensor(rewards,               dtype=torch.float32),
            torch.tensor(np.stack(next_states), dtype=torch.float32),
            torch.tensor(dones,                 dtype=torch.float32),
            indices,
            weights,
        )

    def update_priorities(self, indices, td_errors: np.ndarray):
        for idx, err in zip(indices, td_errors):
            self.priorities[idx] = abs(err) + PER_EPSILON

    def __len__(self):
        return len(self.buffer)


# ─────────────────────────────────────────────
#  TRAINING LOOP
# ─────────────────────────────────────────────
def train():
    env = SatelliteEnv()

    model        = DuelingDQN(STATE_SIZE, ACTION_SIZE)
    target_model = DuelingDQN(STATE_SIZE, ACTION_SIZE)
    target_model.load_state_dict(model.state_dict())
    target_model.eval()

    optimizer = optim.Adam(model.parameters(), lr=LR)
    buffer    = PrioritizedReplayBuffer(MEMORY_SIZE, PER_ALPHA)

    epsilon           = EPSILON_START
    global_step       = 0
    rewards_history   = []
    smoothed_history  = []
    collision_history = []

    print("=" * 64)
    print("  Satellite Collision Avoidance — Dueling DQN + Double + PER")
    print("=" * 64)

    for ep in range(1, EPISODES + 1):
        obs   = env.reset()
        state = get_state(obs)

        total_reward = 0.0
        done         = False
        collided     = False

        while not done:
            global_step += 1
            beta = min(1.0,
                PER_BETA_START + global_step * (1.0 - PER_BETA_START) / PER_BETA_FRAMES)

            # ── Action ───────────────────────────────────────────────
            if random.random() < epsilon:
                action_idx = random.randint(0, ACTION_SIZE - 1)
            else:
                with torch.no_grad():
                    q_vals     = model(torch.tensor(state).unsqueeze(0))
                    action_idx = q_vals.argmax(dim=1).item()

            dx, dy = ACTIONS[action_idx]
            next_obs, reward, done, _ = env.step(Action(thrust_x=dx, thrust_y=dy))
            next_state = get_state(next_obs)
            r_val      = float(reward.value)

            if r_val <= -200:
                collided = True

            buffer.push(state, action_idx, r_val, next_state, done)
            state        = next_state
            total_reward += r_val

            # ── Train ─────────────────────────────────────────────────
            if len(buffer) < MIN_REPLAY_SIZE:
                continue

            states_b, actions_b, rewards_b, next_states_b, dones_b, indices, weights = \
                buffer.sample(BATCH_SIZE, beta)

            q_values = model(states_b)
            q_taken  = q_values.gather(1, actions_b.unsqueeze(1)).squeeze(1)

            # Double DQN: online model selects action, target model scores it
            with torch.no_grad():
                next_acts     = model(next_states_b).argmax(dim=1, keepdim=True)
                next_q_target = target_model(next_states_b).gather(1, next_acts).squeeze(1)
                td_target     = rewards_b + GAMMA * next_q_target * (1.0 - dones_b)

            td_errors = (q_taken - td_target).detach().cpu().numpy()
            buffer.update_priorities(indices, td_errors)

            loss = (weights * nn.functional.smooth_l1_loss(
                        q_taken, td_target, reduction='none')).mean()

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()

            if global_step % TARGET_UPDATE_STEPS == 0:
                target_model.load_state_dict(model.state_dict())

        # ── Per-episode bookkeeping ───────────────────────────────────
        epsilon = max(epsilon * EPSILON_DECAY, EPSILON_MIN)

        rewards_history.append(total_reward)
        collision_history.append(1 if collided else 0)

        window     = rewards_history[-20:]
        smooth_avg = sum(window) / len(window)
        smoothed_history.append(smooth_avg)

        col_rate = sum(collision_history[-20:]) / min(20, len(collision_history))

        if ep % 10 == 0 or ep == 1:
            print(
                f"Ep {ep:4d}/{EPISODES} | "
                f"Reward: {total_reward:8.2f} | "
                f"Avg(20): {smooth_avg:8.2f} | "
                f"Collisions(20): {col_rate:4.0%} | "
                f"ε: {epsilon:.3f}"
            )

    # ─────────────────────────────────────────────
    #  RESULTS
    # ─────────────────────────────────────────────
    final_avg      = sum(rewards_history[-20:]) / 20
    final_col_rate = sum(collision_history[-20:]) / 20
    print(f"\n{'='*64}")
    print(f"  Final avg reward     (last 20): {final_avg:.2f}")
    print(f"  Final collision rate (last 20): {final_col_rate:.0%}")
    print(f"{'='*64}")

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7), sharex=True)

    ax1.plot(rewards_history,  alpha=0.3,  color='steelblue')
    ax1.plot(smoothed_history, linewidth=2, color='steelblue', label='20-ep avg')
    ax1.axhline(final_avg, linestyle='--', color='red', label=f'Final avg: {final_avg:.1f}')
    ax1.set_ylabel("Total Reward")
    ax1.set_title("Dueling DQN + Double + PER — Satellite Collision Avoidance")
    ax1.legend()

    roll = 20
    rolling_col = [
        sum(collision_history[max(0, i-roll):i+1]) / min(roll, i+1)
        for i in range(len(collision_history))
    ]
    ax2.plot(rolling_col, color='tomato', linewidth=2, label='Collision rate (20-ep roll)')
    ax2.set_ylim(0, 1.05)
    ax2.set_ylabel("Collision Rate")
    ax2.set_xlabel("Episode")
    ax2.legend()

    plt.tight_layout()
    plt.savefig("training_curve.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    train()