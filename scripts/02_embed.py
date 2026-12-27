"""Embed every prompt twice, keeping either its start or its end. Saves .npy files."""

import sys
import time

import numpy as np
import pandas as pd

from llm_router.config import load_config
from llm_router.features import Embedder


def main() -> None:
    config = load_config()
    folder = config["data"]["dir"]
    prompts = pd.read_parquet(f"{folder}/table.parquet", columns=["prompt"])["prompt"].tolist()
    for keep in sys.argv[1:] or ["tail", "head"]:
        started = time.time()
        vectors = Embedder(config, keep).encode(prompts)
        np.save(f"{folder}/embeddings_{keep}.npy", vectors)
        print(keep, vectors.shape, f"{time.time() - started:.0f}s", flush=True)


if __name__ == "__main__":
    main()
