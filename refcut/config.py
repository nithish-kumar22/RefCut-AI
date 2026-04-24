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

# Adaptive sampler budget
MAX_ANALYSIS_FRAMES = 500       # hard cap on frames sampled per video
DENSE_WINDOW_SECONDS = 1.0      # sample every frame within this window around a cut
SPARSE_SAMPLE_INTERVAL = 30     # frames between samples in stable sections

# Analysis cache
ANALYSIS_CACHE_DIR = ".refcut_cache"

# Edit planner batching
BATCH_SIZE = 8                  # max clips per AI planning batch

# Quality checker
COLOR_DELTA_E_THRESHOLD = 12.0  # re-grade if mean delta-E exceeds this

# Output defaults
DEFAULT_OUTPUT_RESOLUTION = "1920x1080"
DEFAULT_OUTPUT_FPS = 30
DEFAULT_OUTPUT_PATH = "output.mp4"
