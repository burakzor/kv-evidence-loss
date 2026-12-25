import sys
from pathlib import Path
import pandas as pd
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from hold_splits import build_splits, load_raw

if __name__ == "__main__":
    held_run = pd.read_parquet(sys.argv[1])
    fresh_run = pd.read_parquet(sys.argv[2])

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
    splits_df, _ = build_splits(load_raw(), tok)
    held_filt = splits_df["split"] == "held"
    fresh_filt = splits_df["split"] == "fresh"
    held = splits_df[held_filt].sort_values("rank")["id"].tolist()
    fresh = splits_df[fresh_filt].sort_values("rank")["id"].tolist()

    print("held : same ids", set(held) == set(held_run.index), "| same order", held == list(held_run.index), "| n", len(held))
    print("fresh: same ids", set(fresh) == set(fresh_run.index), "| same order", fresh == list(fresh_run.index), "| n", len(fresh))
