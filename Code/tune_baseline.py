import gymnasium as gym
import numpy as np

def run_episode(gravity, gains):
    try:
        env = gym.make("CartPole-v1")
    except:
        env = gym.make("CartPole-v0")
        
    # Set Gravity
    env.reset()
    if hasattr(env.unwrapped, 'gravity'):
        env.unwrapped.gravity = gravity
    elif hasattr(env, 'env') and hasattr(env.env, 'gravity'):
        env.env.gravity = gravity
        
    state, _ = env.reset()
    done = False
    steps = 0
    k_th, k_th_d, k_x, k_x_d = gains
    
    while not done and steps < 1000:
        theta = state[2]
        theta_dot = state[3]
        x = state[0]
        x_dot = state[1]
        
        force = k_th * theta + k_th_d * theta_dot + k_x * x + k_x_d * x_dot
        action = 1 if force > 0 else 0
        
        state, _, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        steps += 1
        
    return steps

def tune():
    # Search space
    # Standard: theta~1-10, theta_dot~0.1-2.0
    
    candidates = []
    
    # Grid search around reasonable values
    for k_th in [1.0, 5.0, 10.0]:
        for k_th_d in [0.1, 0.5, 1.0, 2.0]: # Much higher than 0.05
            for k_x in [0.1, 0.5]:
                for k_x_d in [0.1, 0.5]:
                    gains = (k_th, k_th_d, k_x, k_x_d)
                    
                    # Test at 9.8
                    steps_98 = run_episode(9.8, gains)
                    
                    # Test at 15.0
                    steps_15 = run_episode(15.0, gains)
                    
                    if steps_98 >= 500: # Perfect at home
                        print(f"Candidate: {gains} | 9.8g: {steps_98} | 15.0g: {steps_15}")
                        candidates.append((gains, steps_15))

    # We want candidates that survive 9.8 but FAIL 15.0
    # Sort by steps_15 (ascending)
    candidates.sort(key=lambda x: x[1])
    
    if candidates:
        best = candidates[0]
        print(f"\nWINNER: {best[0]} | 9.8g: Stable | 15.0g: {best[1]} steps")
    else:
        print("No suitable baseline found.")

if __name__ == "__main__":
    tune()
