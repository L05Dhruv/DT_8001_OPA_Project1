"""Download and load the public Push-T keypoint demonstrations."""
from pathlib import Path
import numpy as np, pandas as pd

REPO = "lerobot/pusht_keypoints"
REVISION = "ace8c161a68bc025c21a5f29f85b86a9a2c5e64b"
ROOT = Path(__file__).resolve().parent.parent / "data" / "pusht_keypoints"

def load_episodes():
    """List of dicts: obs (T,18) = agent xy + 8 block keypoints; act (T,2) target xy."""
    files = sorted((ROOT / "data").glob("**/*.parquet"))
    if not files:
        from huggingface_hub import snapshot_download
        snapshot_download(REPO, repo_type="dataset", revision=REVISION, local_dir=ROOT)
        files = sorted((ROOT / "data").glob("**/*.parquet"))
    df = pd.concat([pd.read_parquet(f) for f in files]).sort_values("index")
    eps = []
    for _, g in df.groupby("episode_index", sort=True):
        obs = np.concatenate([np.stack(g["observation.state"].to_numpy()),
                              np.stack(g["observation.environment_state"].to_numpy())], 1)
        eps.append(dict(obs=obs.astype(np.float32),
                        act=np.stack(g["action"].to_numpy()).astype(np.float32),
                        max_reward=float(np.max(np.stack(g["next.reward"].to_numpy())))))
    return eps
