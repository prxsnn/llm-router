"""Embed the prompts. Saves .npy files, which only the experiments use.

python scripts/02_embed.py         RouterBench twice, keeping either the start or the end
python scripts/02_embed.py 2025    the models of 2025, keeping the end. Run it after script 16
"""

import sys
import time

import numpy as np
import pandas as pd

from llm_router.config import load_config
from llm_router.features import Embedder


def main() -> None:
    config = load_config()
    recent = sys.argv[1:] == ["2025"]
    folder = config["data"]["dir"] + ("/models_of_2025" if recent else "")
    prompts = pd.read_parquet(f"{folder}/table.parquet", columns=["prompt"])["prompt"].tolist()
    for keep in ["tail"] if recent else ["tail", "head"]:
        started = time.time()
        vectors = Embedder(config, keep).encode(prompts)
        np.save(f"{folder}/embeddings_{keep}.npy", vectors)
        print(keep, vectors.shape, f"{time.time() - started:.0f}s", flush=True)


if __name__ == "__main__":
    main()
