import os
import imageio
import pygame
import numpy as np
from gtts import gTTS
import time

# Use dummy video driver for headless recording
os.environ["SDL_VIDEODRIVER"] = "dummy"

import rsca_valid_visualizer
from rsca_valid_visualizer import IndustrialDashboard, SCREEN_WIDTH, SCREEN_HEIGHT, CONFIG

class AutoRecorder:
    def __init__(self):
        self.dashboard = IndustrialDashboard()
        CONFIG['hysteresis']['tau_high'] = 0.6 
        
        # Audio Script (Updated for Strong Baseline)
        self.audio_text = """
        RSCA Validation Demo.
        Left: Standard PID with tuned robust gains. Right: RSCA Adaptive Agent.
        
        [0:15] Gravity Shock! Gravity increases to 15.0.
        Left: The robust Baseline fights hard but eventually reaches its physical stability limit and collapses.
        Right: RSCA detects the variance spike, activates System 2 planning, and stabilizes instantly.
        
        [0:30] Hysteresis Phase.
        Gravity returns to normal.
        RSCA maintains high alertness (the Hysteresis effect), preventing premature switching and ensuring safety.
        
        [0:45] Conclusion.
        RSCA provides superior robust control where even well-tuned PID controllers fail.
        """
        
        # Video Writer (ImageIO is safer)
        self.fps = 10
        self.writer = imageio.get_writer('rsca_demo_strong.mp4', fps=self.fps)
        self.font_label = pygame.font.SysFont("Arial", 16)

    def generate_audio(self):
        print("Synthesizing English Voiceover...")
        tts = gTTS(text=self.audio_text, lang='en', slow=False)
        tts.save("rsca_voiceover_new.mp3")
        print("Audio saved to rsca_voiceover_new.mp3")

    def run_recording(self):
        print("Starting Auto-Recording (600 frames)...")
        total_frames = 600
        
        # Reset Sim
        self.dashboard.sim.env_baseline.reset()
        self.dashboard.sim.env_rsca.reset()
        self.dashboard.sim.crashes_baseline = 0
        self.dashboard.sim.crashes_rsca = 0
        self.dashboard.sim.global_gravity = 9.8
        
        for frame in range(total_frames):
            # 1. auto-pilot Inputs
            if 100 <= frame < 450:
                self.dashboard.sim.global_gravity = min(self.dashboard.sim.global_gravity + 0.2, 15.0)
            elif frame >= 450:
                self.dashboard.sim.global_gravity = max(self.dashboard.sim.global_gravity - 0.2, 9.8)
                
            # 2. Update Sim
            self.dashboard.sim.update()
            
            # 3. Draw
            self.dashboard.screen.fill((30, 30, 35)) # BG
            
            # Draw components
            pygame.draw.rect(self.dashboard.screen, (20, 20, 20), (0, 0, SCREEN_WIDTH//2, 500))
            pygame.draw.rect(self.dashboard.screen, (25, 30, 25), (SCREEN_WIDTH//2, 0, SCREEN_WIDTH//2, 500))
            
            self.dashboard.draw_robot(self.dashboard.screen, self.dashboard.sim.env_baseline.state, 0, 0, "BASELINE", (255, 100, 100), self.dashboard.sim.env_baseline.done, self.dashboard.sim.crashes_baseline)
            self.dashboard.draw_robot(self.dashboard.screen, self.dashboard.sim.env_rsca.state, SCREEN_WIDTH//2, 0, "RSCA (Adaptive)", (100, 255, 100), self.dashboard.sim.env_rsca.done, self.dashboard.sim.crashes_rsca)
            
            pygame.draw.line(self.dashboard.screen, (45, 45, 50), (SCREEN_WIDTH//2, 0), (SCREEN_WIDTH//2, 500), 4)
            self.dashboard.draw_graphs()
            
            # Badge
            badge = self.font_label.render("● LIVE VALIDATION (Robust Baseline)", True, (0, 255, 0))
            self.dashboard.screen.blit(badge, (10, 10))

            if 100 <= frame < 150:
                text = self.dashboard.font_huge.render("GRAVITY SHOCK!", True, (255, 0, 0))
                self.dashboard.screen.blit(text, (400, 100))
            
            pygame.display.flip()
            
            # 4. Capture
            pixels = pygame.surfarray.array3d(self.dashboard.screen)
            pixels = pixels.transpose([1, 0, 2])
            # ImageIO expects RGB (Pygame is RGB)
            
            self.writer.append_data(pixels)
            
            if frame % 50 == 0:
                print(f"Recorded frame {frame}/{total_frames}")
                
        self.writer.close()
        pygame.quit()
        print("Video saved to rsca_demo_strong.mp4")

if __name__ == "__main__":
    recorder = AutoRecorder()
    recorder.generate_audio()
    recorder.run_recording()
