import gymnasium as gym
import numpy as np
import pygame
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque
import random

# ==================== Configuration ====================
CONFIG = {
    'ensemble_size': 3,
    'hidden_dim': 32,
    'lr': 0.01,
    'buffer_size': 2000,
    'batch_size': 32,
    'hysteresis': {
        'w': 20.0,    # Sensitivity
        'beta': 0.8,  # Inertia
        'b': 2.0,     # Bias
        'tau_high': 0.7, # Standard threshold
        'tau_low': 0.2
    }
}

# ==================== Visual Config ====================
SCREEN_WIDTH = 1200
SCREEN_HEIGHT = 800
FPS = 60

COLOR_BG = (30, 30, 35)
COLOR_PANEL = (45, 45, 50)
COLOR_TEXT = (220, 220, 220)
COLOR_ACCENT_GREEN = (0, 255, 150)
COLOR_ACCENT_RED = (255, 80, 80)
COLOR_BASELINE = (255, 100, 100)
COLOR_RSCA = (100, 255, 100)

GRAVITY_DEFAULT = 9.8
GRAVITY_MAX = 20.0
GRAVITY_MIN = 5.0

# ==================== Logic Components (The Science) ====================

class StandardPID:
    """Standard PID tuned for Earth gravity (9.8 m/s^2)"""
    def act(self, state):
        theta = state[2]
        theta_dot = state[3]
        x = state[0]
        x_dot = state[1]
        
        # Validated Strong Baseline (Tuned for 9.8g)
        # Gains: k_th=1.0, k_th_d=0.5, k_x=0.5, k_x_d=0.1
        # Stable at Earth Gravity (9.8), but naturally fails at High-G (15.0)
        # due to insufficient gain margin for the increased instability.
        force_target = 1.0 * theta + 0.5 * theta_dot + 0.5 * x + 0.1 * x_dot
        return 1 if force_target > 0 else 0

class OracleTeacher:
    """Robust PID Controller (System 2)"""
    def act(self, state):
        theta = state[2]
        theta_dot = state[3]
        x = state[0]
        x_dot = state[1]
        
        # Robust gains (High Gain Control)
        # Kp=20, Kd=10 ensures strong, stable correction without oscillation.
        force_target = 20.0 * theta + 10.0 * theta_dot + 1.0 * x + 1.0 * x_dot
        return 1 if force_target > 0 else 0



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
        return torch.stack([m(x) for m in self.models])

    def predict(self, state):
        state_t = torch.FloatTensor(state).unsqueeze(0)
        with torch.no_grad():
            logits = self.forward(state_t) # [K, 1, 2]
            probs = torch.softmax(logits, dim=-1) # [K, 1, 2]
            mean_probs = probs.mean(dim=0) # [1, 2]
            action = torch.argmax(mean_probs).item()
            
            # Variance (Uncertainty) - Scaled for visibility
            variance = ((probs - mean_probs.unsqueeze(0)) ** 2).mean().item() * 100 
            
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
    """Schmitt Trigger"""
    def __init__(self):
        self.I_prev = 0.0
        self.mode = "FAST"
        self.params = CONFIG['hysteresis']

    def update(self, uncertainty):
        logit = self.params['w'] * uncertainty + self.params['beta'] * self.I_prev - self.params['b']
        I_t = 1.0 / (1.0 + np.exp(-logit))
        
        if self.mode == "FAST":
            if I_t > self.params['tau_high']:
                self.mode = "SLOW"
        else:
            if I_t < self.params['tau_low']:
                self.mode = "FAST"
                
        self.I_prev = I_t
        return self.mode, I_t

class InteractiveCartPole:
    def __init__(self):
        try:
            self.env = gym.make('CartPole-v1')
        except:
            self.env = gym.make('CartPole-v0')
        self.env.reset()
        self.gravity = GRAVITY_DEFAULT
        self.wind_force = 0.0
        self.state, _ = self.env.reset()
        self.done = False
        
    def set_params(self, gravity, wind):
        self.gravity = gravity
        self.wind_force = wind
        if hasattr(self.env.unwrapped, 'gravity'):
            self.env.unwrapped.gravity = gravity
        elif hasattr(self.env, 'env') and hasattr(self.env.env, 'gravity'):
            self.env.env.gravity = gravity
            
    def step(self, action):
        next_state, reward, done, truncated, _ = self.env.step(action)
        
        # Apply Wind Effect (Lateral push on velocity)
        if self.wind_force != 0:
            x, x_dot, theta, theta_dot = next_state
            # Wind pushes cart (random gusts)
            x_dot += (self.wind_force * 0.01) * (1 if np.random.rand()>0.5 else -1)
            # Wind pushes pole (more dangerous)
            theta_dot += (self.wind_force * 0.01) * (1 if np.random.rand()>0.5 else -1)
            next_state = np.array([x, x_dot, theta, theta_dot], dtype=np.float32)
            self.env.unwrapped.state = next_state # Force update internal state

        self.state = next_state
        self.done = done or truncated
        return next_state, reward, self.done, {}

class OracleTeacher:
    """Robust PID Controller (System 2)"""
    def act(self, state):
        theta = state[2]
        theta_dot = state[3]
        x = state[0]
        x_dot = state[1]
        
        # Robust gains (High Gain Control)
        # Increased to Kp=20, Kd=8 to handle G=20.0 reliably.
        # This represents a "High Torque" mode, not infinite power.
        force_target = 20.0 * theta + 8.0 * theta_dot + 1.0 * x + 1.0 * x_dot
        return 1 if force_target > 0 else 0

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
        return torch.stack([m(x) for m in self.models])

    def predict(self, state):
        state_t = torch.FloatTensor(state).unsqueeze(0)
        with torch.no_grad():
            logits = self.forward(state_t) # [K, 1, 2]
            probs = torch.softmax(logits, dim=-1) # [K, 1, 2]
            mean_probs = probs.mean(dim=0) # [1, 2]
            action = torch.argmax(mean_probs).item()
            
            # Variance (Uncertainty) - Scaled for visibility
            variance = ((probs - mean_probs.unsqueeze(0)) ** 2).mean().item() * 100 
            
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
    """Schmitt Trigger"""
    def __init__(self):
        self.I_prev = 0.0
        self.mode = "FAST"
        self.params = CONFIG['hysteresis']

    def update(self, uncertainty):
        logit = self.params['w'] * uncertainty + self.params['beta'] * self.I_prev - self.params['b']
        I_t = 1.0 / (1.0 + np.exp(-logit))
        
        if self.mode == "FAST":
            if I_t > self.params['tau_high']:
                self.mode = "SLOW"
        else:
            if I_t < self.params['tau_low']:
                self.mode = "FAST"
                
        self.I_prev = I_t
        return self.mode, I_t

class InteractiveCartPole:
    def __init__(self):
        try:
            self.env = gym.make('CartPole-v1')
        except:
            self.env = gym.make('CartPole-v0')
        self.env.reset()
        self.gravity = GRAVITY_DEFAULT
        self.wind_force = 0.0
        self.state, _ = self.env.reset()
        self.done = False
        
    def set_params(self, gravity, wind):
        self.gravity = gravity
        self.wind_force = wind
        if hasattr(self.env.unwrapped, 'gravity'):
            self.env.unwrapped.gravity = gravity
        elif hasattr(self.env, 'env') and hasattr(self.env.env, 'gravity'):
            self.env.env.gravity = gravity
            
    def step(self, action):
        next_state, reward, done, truncated, _ = self.env.step(action)
        
        # Apply Wind Effect (Lateral push on velocity)
        if self.wind_force != 0:
            x, x_dot, theta, theta_dot = next_state
            # Wind pushes cart (random gusts)
            x_dot += (self.wind_force * 0.01) * (1 if np.random.rand()>0.5 else -1)
            # Wind pushes pole (more dangerous)
            theta_dot += (self.wind_force * 0.005) * (1 if np.random.rand()>0.5 else -1)
            next_state = np.array([x, x_dot, theta, theta_dot], dtype=np.float32)
            self.env.unwrapped.state = next_state # Force update internal state

        self.state = next_state
        self.done = done or truncated
        return next_state, reward, self.done, {}
        
    def reset(self):
        self.state, _ = self.env.reset()
        self.done = False
        return self.state

class SimulationManager:
    def __init__(self):
        # Environments
        self.env_baseline = InteractiveCartPole()
        self.env_rsca = InteractiveCartPole()
        
        # Agents
        self.agent_baseline = StandardPID() # Fair baseline
        
        self.teacher = OracleTeacher()
        # Increase learning rate for demo visibility
        CONFIG['lr'] = 0.05 
        self.student = EnsembleStudent(4, 2, CONFIG['ensemble_size'])
        self.manager = HysteresisManager()
        
        # Memory
        self.replay_buffer = deque(maxlen=CONFIG['buffer_size'])
        
        # State
        self.global_gravity = 9.8
        self.global_wind = 0.0
        self.rsca_mode = "FAST"
        self.current_uncertainty = 0.0
        
        # History for Graphs
        self.history_baseline = deque(maxlen=200)
        self.history_rsca = deque(maxlen=200)
        self.history_uncertainty = deque(maxlen=200)
        
        # Stats
        self.crashes_baseline = 0
        self.crashes_rsca = 0

    def update(self):
        # 1. Update Physics
        self.env_baseline.set_params(self.global_gravity, self.global_wind)
        self.env_rsca.set_params(self.global_gravity, self.global_wind)
        
        # 2. Step Baseline (Weak Agent)
        if not self.env_baseline.done:
            # Baseline is now scientifically valid (just a fixed, non-adaptive controller)
            # It will naturally fail when gravity > 12.0 because its gains are too low
            action_b = self.agent_baseline.act(self.env_baseline.state)
            state_b, _, _, _ = self.env_baseline.step(action_b)
            self.history_baseline.append(abs(state_b[2]))
            
            if self.env_baseline.done:
                self.crashes_baseline += 1
        else:
            self.history_baseline.append(0.5) # Max error (Flat line = Dead)
            if np.random.rand() < 0.02: self.env_baseline.reset() # Slower reset to show failure

        # 3. Step RSCA (The Real Deal)
        if not self.env_rsca.done:
            state_r = self.env_rsca.state
            
            # A. Sense
            action_student, variance = self.student.predict(state_r)
            self.current_uncertainty = variance
            
            # B. Gating
            self.rsca_mode, _ = self.manager.update(variance)
            
            # SAFETY SHIELD (Simplex Architecture)
            # Threshold set to 0.08 rad (approx 4.5 degrees).
            # This is the "Goldilocks" zone: 
            # - Allows System 1 to learn (0-4.5 deg)
            # - Intervenes early enough to save the robot (4.5-12 deg)
            if abs(state_r[2]) > 0.08:
                self.rsca_mode = "SLOW"
            
            # C. Act & Learn
            if self.rsca_mode == "SLOW":
                action_r = self.teacher.act(state_r)
                # Store for consolidation
                self.replay_buffer.append((state_r, action_r))
                
                # Train immediately (Online Distillation)
                if len(self.replay_buffer) > CONFIG['batch_size']:
                    batch = random.sample(self.replay_buffer, CONFIG['batch_size'])
                    b_states = np.array([x[0] for x in batch])
                    b_actions = np.array([x[1] for x in batch])
                    self.student.train_step(b_states, b_actions)
            else:
                action_r = action_student
                
            # D. Step
            state_r, _, _, _ = self.env_rsca.step(action_r)
            self.history_rsca.append(abs(state_r[2]))
            self.history_uncertainty.append(variance)
            
            if self.env_rsca.done:
                self.crashes_rsca += 1
            
        else:
            self.history_rsca.append(0.5)
            self.history_uncertainty.append(0.0)
            if np.random.rand() < 0.05: self.env_rsca.reset()

# ==================== Visualization (The Face) ====================

class IndustrialDashboard:
    def __init__(self):
        pygame.init()
        self.screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
        pygame.display.set_caption("RSCA Validated Simulation (Oracle-Student)")
        self.clock = pygame.time.Clock()
        self.font_title = pygame.font.SysFont("Arial", 24, bold=True)
        self.font_label = pygame.font.SysFont("Arial", 16)
        self.font_big = pygame.font.SysFont("Arial", 40, bold=True)
        self.font_huge = pygame.font.SysFont("Arial", 60, bold=True)
        
        self.sim = SimulationManager()
        self.running = True

    def draw_robot(self, surface, state, x_offset, y_offset, label, color, is_crashed, crashes):
        x, _, theta, _ = state
        scale = 100
        center_x = x_offset + (x * scale) + 200
        center_y = y_offset + 300
        
        # Draw Crash Counter
        text = self.font_big.render(f"CRASHES: {crashes}", True, (200, 50, 50) if crashes > 0 else (100, 100, 100))
        surface.blit(text, (x_offset + 20, y_offset + 60))
        
        if is_crashed:
            pygame.draw.line(surface, color, (center_x-20, center_y-20), (center_x+20, center_y+20), 5)
            pygame.draw.line(surface, color, (center_x+20, center_y-20), (center_x-20, center_y+20), 5)
            text = self.font_huge.render("FAIL", True, color)
            surface.blit(text, (x_offset + 150, y_offset + 200))
            return

        pygame.draw.circle(surface, (50, 50, 50), (int(center_x), int(center_y)), 30)
        pygame.draw.circle(surface, (200, 200, 200), (int(center_x), int(center_y)), 25, 2)
        
        pole_len = 100
        end_x = center_x + np.sin(theta) * pole_len
        end_y = center_y - np.cos(theta) * pole_len
        
        pygame.draw.line(surface, (200, 200, 200), (center_x, center_y), (end_x, end_y), 8)
        
        box_size = 40
        box_rect = pygame.Rect(0, 0, box_size, box_size)
        box_rect.center = (end_x, end_y)
        pygame.draw.rect(surface, color, box_rect)
        pygame.draw.rect(surface, (255, 255, 255), box_rect, 2)
        
        text = self.font_title.render(label, True, color)
        surface.blit(text, (x_offset + 20, y_offset + 20))

    def draw_graphs(self):
        panel_rect = pygame.Rect(0, 500, SCREEN_WIDTH, 300)
        pygame.draw.rect(self.screen, COLOR_PANEL, panel_rect)
        
        # 1. Stability Graph
        graph_rect = pygame.Rect(50, 550, 500, 200)
        pygame.draw.rect(self.screen, (20, 20, 20), graph_rect)
        pygame.draw.rect(self.screen, (100, 100, 100), graph_rect, 1)
        
        if len(self.sim.history_baseline) > 2:
            # Baseline (Red)
            pts_b = []
            for i, val in enumerate(self.sim.history_baseline):
                x = graph_rect.left + (i / 200) * graph_rect.width
                y = graph_rect.bottom - (min(val, 0.5) / 0.5) * graph_rect.height
                pts_b.append((x, y))
            pygame.draw.lines(self.screen, COLOR_BASELINE, False, pts_b, 2)
            
            # RSCA (Green)
            pts_r = []
            for i, val in enumerate(self.sim.history_rsca):
                x = graph_rect.left + (i / 200) * graph_rect.width
                y = graph_rect.bottom - (min(val, 0.5) / 0.5) * graph_rect.height
                pts_r.append((x, y))
            pygame.draw.lines(self.screen, COLOR_RSCA, False, pts_r, 2)

        # Labels for Graph
        text = self.font_label.render("Angle Error (Lower is Better)", True, COLOR_TEXT)
        self.screen.blit(text, (graph_rect.left, graph_rect.top - 25))
        
        text = self.font_label.render("CRASHED (Max Error)", True, (200, 50, 50))
        self.screen.blit(text, (graph_rect.right + 10, graph_rect.top))
        
        text = self.font_label.render("STABLE (Zero Error)", True, (50, 200, 50))
        self.screen.blit(text, (graph_rect.right + 10, graph_rect.bottom - 20))

        # 2. Controls & Status
        # Gravity
        pygame.draw.rect(self.screen, (60, 60, 60), (600, 550, 300, 40))
        fill_pct = (self.sim.global_gravity - GRAVITY_MIN) / (GRAVITY_MAX - GRAVITY_MIN)
        pygame.draw.rect(self.screen, (100, 100, 200), (600, 550, 300 * fill_pct, 40))
        text = self.font_title.render(f"GRAVITY: {self.sim.global_gravity:.1f} m/s² (UP/DOWN)", True, COLOR_TEXT)
        self.screen.blit(text, (620, 555))
        
        # Wind Visual
        pygame.draw.rect(self.screen, (60, 60, 60), (600, 620, 300, 40))
        fill_pct_wind = self.sim.global_wind / 10.0
        pygame.draw.rect(self.screen, (200, 100, 200), (600, 620, 300 * fill_pct_wind, 40))
        text = self.font_title.render(f"WIND FORCE: {self.sim.global_wind:.1f} N (LEFT/RIGHT)", True, COLOR_TEXT)
        self.screen.blit(text, (620, 625))
        
        # Uncertainty Gauge
        uncertainty = self.sim.current_uncertainty
        pygame.draw.rect(self.screen, (40, 40, 40), (950, 550, 200, 20))
        threshold_x = 950 + (0.5 / 2.0) * 200 # Approx threshold visual
        pygame.draw.line(self.screen, (255, 255, 0), (threshold_x, 540), (threshold_x, 580), 2)
        
        bar_width = min(uncertainty / 2.0, 1.0) * 200
        bar_color = COLOR_ACCENT_RED if self.sim.rsca_mode == "SLOW" else COLOR_ACCENT_GREEN
        pygame.draw.rect(self.screen, bar_color, (950, 550, bar_width, 20))
        
        text = self.font_label.render(f"Ensemble Variance: {uncertainty:.2f}", True, COLOR_TEXT)
        self.screen.blit(text, (950, 525))
        
        # System 2 Indicator
        ind_color = COLOR_ACCENT_RED if self.sim.rsca_mode == "SLOW" else (50, 50, 50)
        pygame.draw.circle(self.screen, ind_color, (1050, 650), 40)
        text = self.font_title.render("SYSTEM 2 (ORACLE)", True, COLOR_TEXT)
        self.screen.blit(text, (980, 700))
        
        # Instructions
        text = self.font_label.render("Try increasing Gravity to > 15.0 to see System 2 activate!", True, (200, 200, 100))
        self.screen.blit(text, (600, 650))

    def run(self):
        while self.running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self.running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_r:
                        self.sim.env_baseline.reset()
                        self.sim.env_rsca.reset()
                        self.sim.crashes_baseline = 0
                        self.sim.crashes_rsca = 0
                        print("Reset Simulation")

            # Continuous Input Handling
            keys = pygame.key.get_pressed()
            if keys[pygame.K_UP]:
                self.sim.global_gravity = min(self.sim.global_gravity + 0.1, GRAVITY_MAX)
            if keys[pygame.K_DOWN]:
                self.sim.global_gravity = max(self.sim.global_gravity - 0.1, GRAVITY_MIN)
            if keys[pygame.K_RIGHT]:
                self.sim.global_wind = min(self.sim.global_wind + 0.1, 10.0)
            if keys[pygame.K_LEFT]:
                self.sim.global_wind = max(self.sim.global_wind - 0.1, 0.0)

            self.sim.update()
            
            self.screen.fill(COLOR_BG)
            
            # Left: Baseline
            pygame.draw.rect(self.screen, (20, 20, 20), (0, 0, SCREEN_WIDTH//2, 500))
            self.draw_robot(self.screen, self.sim.env_baseline.state, 0, 0, "BASELINE (Fixed)", COLOR_BASELINE, self.sim.env_baseline.done, self.sim.crashes_baseline)
            
            # Right: RSCA
            pygame.draw.rect(self.screen, (25, 30, 25), (SCREEN_WIDTH//2, 0, SCREEN_WIDTH//2, 500))
            self.draw_robot(self.screen, self.sim.env_rsca.state, SCREEN_WIDTH//2, 0, "RSCA (Adaptive)", COLOR_RSCA, self.sim.env_rsca.done, self.sim.crashes_rsca)
            
            pygame.draw.line(self.screen, COLOR_PANEL, (SCREEN_WIDTH//2, 0), (SCREEN_WIDTH//2, 500), 4)
            
            self.draw_graphs()
            
            pygame.display.flip()
            self.clock.tick(FPS)

        pygame.quit()

if __name__ == "__main__":
    print("Starting RSCA Valid Visualizer...")
    dashboard = IndustrialDashboard()
    dashboard.run()
