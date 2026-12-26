"""Write one shard of the random rooms to cache/ (ignored by git)."""
import sys

import torch

import scenes as sc
from train import CACHE, TRAIN_SEEDS, VALID_SEEDS, room

shard, shards = map(int, sys.argv[1:3])
sc.res.initialize()
sc.compile_random()
out = CACHE/"rooms_2"
out.mkdir(parents=True, exist_ok=True)
for seed in [*VALID_SEEDS, *TRAIN_SEEDS][shard::shards]:
    if not (out/f"{seed}.pt").exists():
        torch.save(room(seed), out/f"{seed}.pt")
print("shard", shard, "done", flush=True)
