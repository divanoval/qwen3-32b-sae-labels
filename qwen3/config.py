"""Central config for the Qwen3-32B SAE auto-interp pipeline."""
from pathlib import Path

MODEL_NAME = "Qwen/Qwen3-32B"
SAE_REPO = "adamkarvonen/qwen3-32b-saes"
SAE_FILENAME = "saes_Qwen_Qwen3-32B_batch_top_k/resid_post_layer_{layer}/trainer_2/ae.pt"

N_LAYERS = 64
SAE_LAYER = N_LAYERS // 2
SAE_WIDTH = 65536
D_MODEL = 5120

SEQ_LEN = 1024
BATCH_SIZE = 4

STAGE1_TOKENS = 20_000_000
# Stage 2 default kept moderate to bound CPU RAM for the in-memory Cache.
# At ~20k survivors and ~L0=80, Cache grows ~26 B/nonzero entry; 40M tokens
# ≈ 25 GB CPU. Raise with care on boxes with >250 GB RAM.
STAGE2_TOKENS = 40_000_000

FREQ_MIN = 1e-5
FREQ_MAX = 1e-1

OUTLIER_NORM_MULTIPLIER = 10.0

EXAMPLE_CTX_LEN = 64

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
TOKENS_PATH = DATA_DIR / "tokens.pt"
FREQ_PATH = DATA_DIR / "freqs.pt"
SURVIVORS_PATH = DATA_DIR / "survivors.pt"
CACHE_DIR = DATA_DIR / "raw_features"
EXPLANATIONS_DIR = DATA_DIR / "explanations"
SCORES_DIR = DATA_DIR / "scores"
