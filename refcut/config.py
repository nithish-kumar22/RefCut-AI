"""Configuration constants and defaults."""
import os
from dotenv import load_dotenv

load_dotenv()

ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
MODEL = "claude-opus-4-6"

# Video analysis sampling
COLOR_SAMPLE_EVERY_N_FRAMES = 5
MOTION_SAMPLE_EVERY_N_FRAMES = 15
SCENE_DETECTION_THRESHOLD = 27.0

# Output defaults
DEFAULT_OUTPUT_RESOLUTION = "1920x1080"
DEFAULT_OUTPUT_FPS = 30
DEFAULT_OUTPUT_PATH = "output.mp4"
