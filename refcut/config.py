"""Configuration constants and defaults."""
import os
from dotenv import load_dotenv

load_dotenv()

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
MODEL = "openai/gpt-4o-mini"

# Video analysis sampling
COLOR_SAMPLE_EVERY_N_FRAMES = 5
MOTION_SAMPLE_EVERY_N_FRAMES = 15
SCENE_DETECTION_THRESHOLD = 27.0

# Output defaults
DEFAULT_OUTPUT_RESOLUTION = "1920x1080"
DEFAULT_OUTPUT_FPS = 30
DEFAULT_OUTPUT_PATH = "output.mp4"
