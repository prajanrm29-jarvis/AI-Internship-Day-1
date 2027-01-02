import os
from dotenv import load_dotenv
load_dotenv()
NUM_RECORDS = int(os.getenv("NUM_RECORDS", "95000"))
RANDOM_STATE = int(os.getenv("RANDOM_STATE", "42"))
TEST_SIZE = float(os.getenv("TEST_SIZE", "0.2"))
if NUM_RECORDS < 100 or not 0 < TEST_SIZE < 1:
    raise ValueError("NUM_RECORDS must be at least 100 and TEST_SIZE must be between 0 and 1.")
