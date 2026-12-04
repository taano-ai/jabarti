from pathlib import Path
import pandas as pd
import random
import numpy as np
from tokenizer import Tokenizer
from config import MyConfig

config = MyConfig()

BASE_DIR = Path(__file__).parent
TOKENIZER_PATH = BASE_DIR.parent / "assets" / "tokenizer.json"
DATA_DIR = BASE_DIR / "output"
OUTPUT_PATH = BASE_DIR / "train.bin"

files = sorted(DATA_DIR.rglob("filtered*.parquet"))

all_stories = []

for f in files:
    df = pd.read_parquet(f)
    stories = df["story"]
    all_stories.extend(stories)
rng = random.Random(7)
rng.shuffle(all_stories)

tokenizer = Tokenizer.from_file(TOKENIZER_PATH)

encodings = tokenizer.encode_batch(all_stories)

encoded = []
from tqdm import tqdm


for encoding in tqdm(encodings, desc="Building token stream"):
    encoded.append(config.bos_id)
    encoded.extend(encoding)
    encoded.append(config.eos_id)

np.asarray(encoded, dtype=np.uint16).tofile(OUTPUT_PATH)
print("completely flattend the full token ids into a binary")
#  the correct one 
# from tqdm import tqdm

# BATCH_SIZE = 1000

# with open(OUTPUT_PATH, "wb") as handle:
#     for start in tqdm(range(0, len(all_stories), BATCH_SIZE), desc="Encoding"):
#         batch = all_stories[start:start + BATCH_SIZE]
#         encodings = tokenizer.encode_batch(batch)

#         stream = []
#         for encoding in encodings:
#             stream.append(config.bos_id)
#             stream.extend(encoding.ids)
#             stream.append(config.eos_id)

#         np.asarray(stream, dtype=np.uint16).tofile(handle)

# print("Successfully saved all token IDs!")