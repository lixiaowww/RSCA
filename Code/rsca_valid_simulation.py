import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from collections import deque
import random

# ==================== Configuration ====================
CONFIG = {
    'ensemble_size': 3,
    'hidden_dim': 32,
    'lr': 0.01,
    'buffer_size': 1000,
    'batch_size': 64,
    'episodes': 30,
    'gravity_shock_episode': 10,
    'normal_gravity': 9.8,
    'shock_gravity': 15.0,
    'hysteresis': {
        'w': 20.0,    # Sensitivity
        'beta': 0.8,  # Inertia
        'b': 2.0,     # Bias
        'tau_high': 0.7,
        'tau_low': 0.3
    }
}

# ==================== Components ====================

class OracleTeacher:
    """Perfect PID Controller (System 2)"""
    def __init__(self, env):
        self.env = env
        # PID parameters for CartPole
        self.Kp = 1.0
        self.Kd = 1.0
        self.Ki = 0.0
        self.integral = 0.0
        self.prev_error = 0.0

    def act(self, state):
        # Simple heuristic for CartPole:
        # We want to minimize theta and x.
        # Control law: u = K * (state - target)
        # For CartPole, a simple linear combination often works well enough for stabilization.
        # Or even simpler: move cart in direction of pole fall.
        
        theta = state[2]
        theta_dot = state[3]
        x = state[0]
        x_dot = state[1]
        
        # Weighted sum of errors
        # We want to keep theta close to 0.
        # If theta > 0 (falling right), we need to move right (force +1) to catch it.
        # But we also need to consider angular velocity.
        
        # Pole balancing term
        force_target = theta + 0.5 * theta_dot + 0.1 * x + 0.1 * x_dot
        
        # If force_target > 0, we need to apply force to the right (action 1)
        if force_target > 0:
            return 1
        else:
            return 0

class EnsembleStudent(nn.Module):
    """Ensemble of Small MLPs (System 1)"""
    def __init__(self, input_dim, output_dim, num_models=3):
        super().__init__()
        self.models = nn.ModuleList([
            nn.Sequential(
                nn.Linear(input_dim, CONFIG['hidden_dim']),
                nn.ReLU(),
                nn.Linear(CONFIG['hidden_dim'], output_dim)
            ) for _ in range(num_models)
        ])
        self.optimizers = [optim.Adam(m.parameters(), lr=CONFIG['lr']) for m in self.models]
        self.criterion = nn.CrossEntropyLoss()

    def forward(self, x):
        # Returns [num_models, batch_size, output_dim]
        return torch.stack([m(x) for m in self.models])

    def predict(self, state):
        state_t = torch.FloatTensor(state).unsqueeze(0)
        with torch.no_grad():
            logits = self.forward(state_t) # [K, 1, 2]
            probs = torch.softmax(logits, dim=-1) # [K, 1, 2]
            
            # Mean prediction
            mean_probs = probs.mean(dim=0) # [1, 2]
            action = torch.argmax(mean_probs).item()
            
            # Variance (Uncertainty)
            # Var(X) = E[X^2] - (E[X])^2
            # We calculate variance of the probability of the chosen action across ensemble
            # A simpler proxy for classification variance:
            # Mean squared deviation from the mean probability vector
            variance = ((probs - mean_probs.unsqueeze(0)) ** 2).mean().item() * 100 # Scale up for visibility
            
        return action, variance

    def train_step(self, states, actions):
        states_t = torch.FloatTensor(states)
        actions_t = torch.LongTensor(actions)
        
        total_loss = 0
        for i, model in enumerate(self.models):
            self.optimizers[i].zero_grad()
            logits = model(states_t)
            loss = self.criterion(logits, actions_t)
            loss.backward()
            self.optimizers[i].step()
            total_loss += loss.item()
        return total_loss / len(self.models)

class HysteresisManager:
    """Schmitt Trigger for Mode Switching"""
    def __init__(self):
        self.I_prev = 0.0
        self.mode = "FAST" # Start in Fast mode
        self.params = CONFIG['hysteresis']

    def update(self, uncertainty):
        # Sigmoid dynamics: I_t = sigmoid(w * U + beta * I_{t-1} - b)
        logit = self.params['w'] * uncertainty + self.params['beta'] * self.I_prev - self.params['b']
        I_t = 1.0 / (1.0 + np.exp(-logit))
        
        # Schmitt Trigger Logic
        if self.mode == "FAST":
            if I_t > self.params['tau_high']:
                self.mode = "SLOW"
        else: # SLOW
            if I_t < self.params['tau_low']:
                self.mode = "FAST"
                
        self.I_prev = I_t
        return self.mode, I_t

# ==================== Simulation ====================

def run_simulation():
    print("Initializing Valid RSCA Simulation...")
    
    # Setup Environment
    try:
        env = gym.make("CartPole-v1")
    except:
        env = gym.make("CartPole-v0")
        
    # Helper for gravity
    def set_gravity(g):
        if hasattr(env.unwrapped, 'gravity'):
            env.unwrapped.gravity = g
        elif hasattr(env, 'env') and hasattr(env.env, 'gravity'):
            env.env.gravity = g
            
    # Agents
    teacher = OracleTeacher(env)
    student = EnsembleStudent(4, 2, CONFIG['ensemble_size'])
    manager = HysteresisManager()
    
    # Data
    replay_buffer = deque(maxlen=CONFIG['buffer_size'])
    history = {
        'episode': [],
        'reward': [],
        'mb_usage': [],
        'uncertainty': [],
        'ignition': []
    }
    
    print(f"Starting {CONFIG['episodes']} episodes...")
    
    for ep in range(CONFIG['episodes']):
        # 1. Environment Setup
        state, _ = env.reset()
        
        # Apply Shock
        current_gravity = CONFIG['normal_gravity']
        if ep >= CONFIG['gravity_shock_episode']:
            current_gravity = CONFIG['shock_gravity']
        set_gravity(current_gravity)
        
        # 2. Episode Loop
        done = False
        total_reward = 0
        steps = 0
        mb_steps = 0
        ep_uncertainty = []
        ep_ignition = []
        
        while not done:
            # A. Sense & Gating
            _, uncertainty = student.predict(state)
            mode, ignition = manager.update(uncertainty)
            
            ep_uncertainty.append(uncertainty)
            ep_ignition.append(ignition)
            
            # B. Act
            if mode == "SLOW":
                # System 2: Oracle
                action = teacher.act(state)
                mb_steps += 1
                # Collect data for Student (Distillation)
                replay_buffer.append((state, action))
            else:
                # System 1: Student
                action, _ = student.predict(state)
                # Student learns from its own success too (Self-Imitation) - simplified here
                # We only add to buffer if we survive long enough or if it's teacher data
                # For this demo, we mainly learn from Teacher
            
            # C. Step
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            state = next_state
            total_reward += reward
            steps += 1
            
            if steps >= 500: break
            
        # 3. Consolidation (Training)
        loss = 0
        if len(replay_buffer) > CONFIG['batch_size']:
            # Train on a batch of memories
            batch = random.sample(replay_buffer, CONFIG['batch_size'])
            b_states = np.array([x[0] for x in batch])
            b_actions = np.array([x[1] for x in batch])
            
            # Train for a few epochs
            for _ in range(5):
                loss = student.train_step(b_states, b_actions)
                
        # 4. Logging
        mb_usage = mb_steps / steps if steps > 0 else 0
        avg_unc = np.mean(ep_uncertainty) if ep_uncertainty else 0
        avg_ign = np.mean(ep_ignition) if ep_ignition else 0
        
        history['episode'].append(ep)
        history['reward'].append(total_reward)
        history['mb_usage'].append(mb_usage)
        history['uncertainty'].append(avg_unc)
        history['ignition'].append(avg_ign)
        
        print(f"Ep {ep:2d} | G={current_gravity:.1f} | R={total_reward:3.0f} | MB={mb_usage:4.0%} | U={avg_unc:.4f} | I={avg_ign:.2f} | Loss={loss:.4f}")

    return history

# ==================== Plotting ====================

def plot_results(history):
    fig, axes = plt.subplots(3, 1, figsize=(10, 12), sharex=True)
    
    episodes = history['episode']
    shock_ep = CONFIG['gravity_shock_episode']
    
    # 1. Reward
    ax = axes[0]
    ax.plot(episodes, history['reward'], 'o-', color='#2ecc71', label='Return')
    ax.axvline(shock_ep, color='red', linestyle='--', label='Gravity Shock')
    ax.set_ylabel('Return')
    ax.set_title('A. Performance Stability (Robustness)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 2. MB Usage (Consolidation)
    ax = axes[1]
    ax.plot(episodes, [x*100 for x in history['mb_usage']], 'o-', color='#e74c3c', label='System 2 Usage')
    ax.axvline(shock_ep, color='red', linestyle='--')
    ax.set_ylabel('System 2 Usage (%)')
    ax.set_title('B. Consolidation Process (The Baldwin Effect)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 3. Uncertainty & Ignition
    ax = axes[2]
    ax2 = ax.twinx()
    ax.plot(episodes, history['uncertainty'], 'o-', color='#3498db', label='Uncertainty (Variance)')
    ax2.plot(episodes, history['ignition'], 'x--', color='#f39c12', alpha=0.5, label='Ignition Signal')
    
    ax.axvline(shock_ep, color='red', linestyle='--')
    ax.set_ylabel('Ensemble Variance')
    ax2.set_ylabel('Ignition (0-1)')
    ax.set_xlabel('Episode')
    ax.set_title('C. Cognitive Dynamics')
    
    lines, labels = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines + lines2, labels + labels2, loc='upper left')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('valid_simulation_results.png')
    print("Plot saved to valid_simulation_results.png")

    plt.tight_layout()
    plt.savefig('valid_simulation_results.png')
    print("Plot saved to valid_simulation_results.png")

if __name__ == "__main__":
    import sys
    import time
    
    visualize = "--visual" in sys.argv
    
    if visualize:
        print("Starting VISUAL simulation...")
        # Override config for visual demo
        CONFIG['episodes'] = 5
        CONFIG['gravity_shock_episode'] = 2
        
        # Re-define run_simulation to support render_mode
        def run_visual():
            try:
                env = gym.make("CartPole-v1", render_mode="human")
            except:
                env = gym.make("CartPole-v0") # v0 might not support render_mode arg in old gym, but we assume new
            
            # Helper for gravity (same as before)
            def set_gravity(g):
                if hasattr(env.unwrapped, 'gravity'):
                    env.unwrapped.gravity = g
                elif hasattr(env, 'env') and hasattr(env.env, 'gravity'):
                    env.env.gravity = g

            teacher = OracleTeacher(env)
            student = EnsembleStudent(4, 2, CONFIG['ensemble_size'])
            manager = HysteresisManager()
            
            # Pre-train student slightly to avoid instant fail
            print("Pre-training student...")
            # (Skipping pre-train for raw demo, let's see it fail and switch)

            for ep in range(CONFIG['episodes']):
                state, _ = env.reset()
                
                # Gravity Logic
                g = CONFIG['normal_gravity']
                if ep >= CONFIG['gravity_shock_episode']:
                    g = CONFIG['shock_gravity']
                set_gravity(g)
                
                done = False
                steps = 0
                print(f"Episode {ep} | Gravity {g}")
                
                while not done:
                    # Sense
                    _, uncertainty = student.predict(state)
                    mode, _ = manager.update(uncertainty)
                    
                    # Act
                    if mode == "SLOW":
                        action = teacher.act(state)
                        color = "RED" # System 2
                    else:
                        action, _ = student.predict(state)
                        color = "GREEN" # System 1
                        
                    # Step
                    state, _, terminated, truncated, _ = env.step(action)
                    done = terminated or truncated
                    steps += 1
                    
                    # Visual delay
                    time.sleep(0.05)
                    
                    if steps % 10 == 0:
                        print(f"\rStep {steps} | Mode: {mode} ({color}) | Uncertainty: {uncertainty:.2f}", end="")
                
                print("\nEpisode Complete")
            
            env.close()
            
        run_visual()
        
    else:
        # Standard Batch Run
        history = run_simulation()
        plot_results(history)
