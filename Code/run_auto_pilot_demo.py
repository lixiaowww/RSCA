import pygame
import time
import os
import rsca_valid_visualizer
from rsca_valid_visualizer import IndustrialDashboard, SCREEN_WIDTH, SCREEN_HEIGHT, CONFIG

# Override config for better visibility in demo
CONFIG['hysteresis']['tau_high'] = 0.6 

class AutoPilotDemo(IndustrialDashboard):
    def __init__(self):
        super().__init__()
        pygame.display.set_caption("RSCA KDD Demo - Auto Pilot + Manual Interaction")
        self.start_time = None
        self.is_playing = False
        self.duration = 62 
        self.font_overlay = pygame.font.SysFont("Arial", 40, bold=True)
        self.user_override_timer = 0.0
        
        # Load Audio
        self.has_audio = False
        if os.path.exists("rsca_voiceover.mp3"):
            try:
                pygame.mixer.init()
                pygame.mixer.music.load("rsca_voiceover.mp3")
                self.has_audio = True
                print("Audio loaded successfully.")
            except:
                pass

    def draw_timeline(self):
        # Badge: Real-Time
        badge = self.font_label.render("● LIVE VALIDATION (Real-Time Physics)", True, (0, 255, 0))
        self.screen.blit(badge, (10, 10))

        if not self.is_playing:
            s = pygame.Surface((SCREEN_WIDTH, SCREEN_HEIGHT), pygame.SRCALPHA)
            s.fill((0, 0, 0, 150))
            self.screen.blit(s, (0,0))
            
            text = self.font_overlay.render("1. Press SPACE to Start Auto-Pilot", True, (255, 255, 255))
            rect = text.get_rect(center=(SCREEN_WIDTH//2, SCREEN_HEIGHT//2 - 40))
            self.screen.blit(text, rect)
            
            sub = self.font_label.render("2. Use ARROW KEYS to intervene (Wind/Gravity) at any time!", True, (100, 255, 200))
            rect_sub = sub.get_rect(center=(SCREEN_WIDTH//2, SCREEN_HEIGHT//2 + 20))
            self.screen.blit(sub, rect_sub)
            return

        elapsed = time.time() - self.start_time
        progress = min(elapsed / self.duration, 1.0)
        
        # Timeline Bar
        bar_h = 10
        pygame.draw.rect(self.screen, (50, 50, 50), (0, SCREEN_HEIGHT - bar_h, SCREEN_WIDTH, bar_h))
        pygame.draw.rect(self.screen, (255, 0, 0), (0, SCREEN_HEIGHT - bar_h, SCREEN_WIDTH * progress, bar_h))
        
        # Override Indicator
        if time.time() < self.user_override_timer:
            warn = self.font_title.render("⚠️ MANUAL OVERRIDE", True, (255, 200, 50))
            self.screen.blit(warn, (SCREEN_WIDTH - 250, 20))

        # Event Indicators (only if not overridden)
        if 15.0 <= elapsed < 20.0 and time.time() >= self.user_override_timer:
            self.draw_notification("SCRIPT: GRAVITY SHOCK", (255, 50, 50))
        elif 30.0 <= elapsed < 35.0 and time.time() >= self.user_override_timer:
            self.draw_notification("SCRIPT: HYSTERESIS", (50, 255, 50))

    def draw_notification(self, text, color):
        s = self.font_big.render(text, True, color)
        bg = pygame.Surface((s.get_width()+20, s.get_height()+10))
        bg.fill((20, 20, 20))
        bg.set_alpha(200)
        
        pos = (SCREEN_WIDTH//2 - s.get_width()//2, 100)
        self.screen.blit(bg, (pos[0]-10, pos[1]-5))
        self.screen.blit(s, pos)

    def run(self):
        while self.running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self.running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_SPACE:
                        if not self.is_playing:
                            self.is_playing = True
                            self.start_time = time.time()
                            # Reset
                            self.sim.env_baseline.reset()
                            self.sim.env_rsca.reset()
                            self.sim.crashes_baseline = 0
                            self.sim.crashes_rsca = 0
                            self.sim.global_gravity = 9.8
                            self.sim.global_wind = 0.0
                            self.sim.history_baseline.clear()
                            self.sim.history_rsca.clear()
                            if self.has_audio: pygame.mixer.music.play()
                        else:
                            self.is_playing = False
                            if self.has_audio: pygame.mixer.music.stop()

            # Continuous Input (Always Active)
            keys = pygame.key.get_pressed()
            user_action = False
            
            if keys[pygame.K_UP]:
                self.sim.global_gravity = min(self.sim.global_gravity + 0.1, 25.0)
                user_action = True
            if keys[pygame.K_DOWN]:
                self.sim.global_gravity = max(self.sim.global_gravity - 0.1, 5.0)
                user_action = True
            if keys[pygame.K_RIGHT]:
                self.sim.global_wind = min(self.sim.global_wind + 0.1, 10.0)
            if keys[pygame.K_LEFT]:
                self.sim.global_wind = max(self.sim.global_wind - 0.1, 0.0)

            if user_action:
                self.user_override_timer = time.time() + 2.0 # Disable script for 2s

            # Auto Pilot Logic
            if self.is_playing:
                elapsed = time.time() - self.start_time
                
                # Dynamic Wind (Background Effect) - Does not interfere with Gravity script unless user overrides
                # Sine wave wind to show dynamics
                if not keys[pygame.K_LEFT] and not keys[pygame.K_RIGHT]: # Only if user not controlling wind
                    import math
                    self.sim.global_wind = 2.0 + 2.0 * math.sin(elapsed * 0.5)

                # Scripted Gravity (Only if no user override)
                if time.time() > self.user_override_timer:
                    target_g = 9.8
                    if 15.0 <= elapsed < 45.0:
                        target_g = 15.0
                    
                    current = self.sim.global_gravity
                    # Smooth approach
                    if abs(current - target_g) > 0.1:
                        if current < target_g: self.sim.global_gravity += 0.1
                        else: self.sim.global_gravity -= 0.1
                
                if elapsed > self.duration:
                    self.is_playing = False
                    if self.has_audio: pygame.mixer.music.stop()

            self.sim.update()
            
            self.screen.fill((30, 30, 35))
            
            # Draw Baseline
            pygame.draw.rect(self.screen, (20, 20, 20), (0, 0, SCREEN_WIDTH//2, 500))
            self.draw_robot(self.screen, self.sim.env_baseline.state, 0, 0, "BASELINE", (255, 100, 100), self.sim.env_baseline.done, self.sim.crashes_baseline)
            
            # Draw RSCA
            pygame.draw.rect(self.screen, (25, 30, 25), (SCREEN_WIDTH//2, 0, SCREEN_WIDTH//2, 500))
            self.draw_robot(self.screen, self.sim.env_rsca.state, SCREEN_WIDTH//2, 0, "RSCA (Adaptive)", (100, 255, 100), self.sim.env_rsca.done, self.sim.crashes_rsca)
            
            pygame.draw.line(self.screen, (45, 45, 50), (SCREEN_WIDTH//2, 0), (SCREEN_WIDTH//2, 500), 4)
            
            self.draw_graphs()
            self.draw_timeline()
            
            pygame.display.flip()
            self.clock.tick(60)

        pygame.quit()

if __name__ == "__main__":
    demo = AutoPilotDemo()
    demo.run()
