"""Loads config.json. Holds CHOICES (paths, layer, hyperparams) only.

Tensor dims (VLM hidden size, SD token count / hidden size) are NOT here --
they are properties of whichever models you plug in, so they're auto-detected
from the extracted features at train time. Swap a model = edit config.json.
"""
import json
import re
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "config.json"

with open(CONFIG_PATH) as f:
    cfg = json.load(f)

# ---- sections (raw dicts, used directly by the scripts) -----------------
VLM = cfg["vlm"]
SD = cfg["sd"]
CONNECTOR = cfg["connector"]
TRAIN = cfg["train"]
GENERATE = cfg["generate"]
IDENTITY = cfg.get("identity", {})
RUNTIME = cfg.get("runtime", {})

# ---- convenience handles ------------------------------------------------
VLM_PATH = VLM["path"]
VLM_LAYER = VLM["layer"]
VLM_MAX_TOKENS = VLM.get("max_tokens", 64)
SD_PATH = SD["path"]

_DTYPES = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}
DTYPE = _DTYPES[RUNTIME.get("dtype", "float16")]
_dev = RUNTIME.get("device", "auto")
DEVICE = ("cuda" if torch.cuda.is_available() else "cpu") if _dev == "auto" else _dev

# ---- paths --------------------------------------------------------------
# Artifacts are tagged by the diffusion model so swapping SD targets keeps each
# model's cache + trained connector side by side instead of clobbering them.
SD_TAG = re.sub(r"[^a-z0-9]+", "-", SD_PATH.lower().split("/")[-1]).strip("-")
CACHE = ROOT / "cache"
OUT = ROOT / "out"
FEATURES = CACHE / f"features_{SD_TAG}.pt"
CONNECTOR_CKPT = OUT / f"connector_{SD_TAG}.pt"
