# RSCA: Robust System 2 Control Agent

This package contains the official implementation, paper, and demo for the RSCA project (KDD 2026 Submission).

## Structure

*   **Paper/**: LaTeX source and compiled PDF of the final paper.
*   **Code/**: Python implementation of the algorithms.
    *   `rsca_valid_simulation.py`: Main scientific simulation logic (Batch runs, Statistics).
    *   `rsca_valid_visualizer.py`: Interactive Pygame visualizer (Dashboard).
    *   `tune_baseline.py`: Utility used to validate baseline PID robustness.
*   **Demo/**: Video and Audio demonstration files.
    *   `rsca_demo_strong.mp4`: Final demo video with voiceover.

## Quick Start (Simulation)

1.  Install dependencies:
    ```bash
    pip install numpy gymnasium matplotlib pygame
    ```

2.  Run the scientifically valid simulation (generates plots):
    ```bash
    python Code/rsca_valid_simulation.py
    ```

3.  Run the interactive visualizer:
    ```bash
    python Code/rsca_valid_visualizer.py
    ```

## Demo Playback

To watch the automated demo with English voiceover:
Open `Demo/rsca_demo_strong.mp4`

Or run the real-time client-side demo:
```bash
python Code/run_auto_pilot_demo.py
```
(Requires `Demo/rsca_voiceover_new.mp3` to be in the same directory or adjust path)
