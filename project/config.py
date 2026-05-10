import os
from pathlib import Path

# Paths
BASE_DIR = Path(__file__).parent
OUTPUT_DIR = BASE_DIR / "output"
MEMORY_DB_PATH = BASE_DIR / "memory_db"

# Ensure directories exist
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MEMORY_DB_PATH.mkdir(parents=True, exist_ok=True)

# AirSim Configuration
AIRSIM_IP = "127.0.0.1"
AIRSIM_PORT = 41451

# LLM Configuration (Assuming OpenAI-compatible API for simplicity)
# In real scenario, this would point to Qwen-VL or DeepSeek API

#LLM_API_KEY = os.getenv("LLM_API_KEY", "sk-dc1446ad6a974ac69d4f0c4b3fa3a15b")
#LLM_API_BASE = os.getenv("LLM_API_BASE", "https://dashscope.aliyuncs.com/compatible-mode/v1")

#LLM_API_KEY = os.getenv("LLM_API_KEY", "sk-r2LBCQQDy7SOa9SqRmEW3Mi8ClFxkmnp6aJPGXLNy2rjlY2w")
#LLM_API_BASE = os.getenv("LLM_API_BASE", "https://1313api.top/v1")
#LLM_MODEL_PLANNER = "gemini-3-flash-preview"  # As per proposal
#LLM_MODEL_PILOT = "gemini-3-pro-preview"         # As per proposal--qwen3-vl-flash--gui-plus--qwen3.5-plus



LLM_API_KEY = os.getenv("LLM_API_KEY", "sk-cysmfs7v787lvqgflyvxt91g666nys1tfe3nnb2v71pk6k0v")
LLM_API_BASE = os.getenv("LLM_API_BASE", "https://api.xiaomimimo.com/v1")
LLM_MODEL_PLANNER = "mimo-v2-flash"  # As per proposal
LLM_MODEL_PILOT = "mimo-v2-omni"  
# V-PFI Configuration
IMAGE_WIDTH = 1920
IMAGE_HEIGHT = 1080
HUD_TEXT_COLOR = (0, 255, 0)  # Green
HUD_FONT_SCALE = 1.0
HUD_THICKNESS = 2

# Memory Configuration
MEMORY_COLLECTION_NAME = "drone_memories"
