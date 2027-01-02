import os
from dotenv import load_dotenv
load_dotenv()
MODEL_NAME = os.getenv("MODEL_NAME", "sshleifer/tiny-gpt2")
NUM_PROMPTS = int(os.getenv("NUM_PROMPTS", "120000"))
BATCH_SIZE_TEXT = int(os.getenv("BATCH_SIZE_TEXT", "16"))
MAX_NEW_TOKENS = int(os.getenv("MAX_NEW_TOKENS", "40"))
if min(NUM_PROMPTS, BATCH_SIZE_TEXT, MAX_NEW_TOKENS) <= 0:
    raise ValueError("Generation settings must be positive.")
