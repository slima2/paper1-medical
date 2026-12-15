"""
Pattern-Informed ABMIL Benchmark — v2 LUAD Full Cohort
=======================================================
6 conditions × 6 genes × 5-fold stratified CV on TCGA-LUAD (~557 slides)

  Baseline 1  : XGBoost on 7 pattern features
  Baseline 2  : ABMIL on CTransPath embeddings only (512-d)
  Baseline 3  : ABMIL on pattern probabilities only (6-d)
  Proposed    : ABMIL on concat(embeddings, pattern_probs) (518-d)
  Ablation    : ABMIL on concat(embeddings, one-hot labels) (518-d)
  Fuzzy Choq. : Fuzzy Choquet MIL (embeddings + pattern memberships)

Changes vs v1:
  - --slide_list flag: restrict to LUAD-only slides (luad_slide_ids_available.txt)
  - Epoch-by-epoch progress for ALL ABMIL conditions
  - Progress bar within each epoch
  - Fuzzy Choquet included in bar chart + heatmap plots
  - Per-condition timing
  - Gene worker output includes GPU id and real-time fold summary

Run (LUAD-only, 6 GPUs):
  nohup python3 pattern_informed_abmil_benchmark_v2.py \\
    --data_dir   /home/rapids/notebooks/slima/data \\
    --results_dir /home/rapids/notebooks/slima/results_luad_full \\
    --slide_list /home/rapids/notebooks/slima/TGCA\\ MAF/luad_slide_ids_available.txt \\
    --abmil_epochs 50 \\
    --gene_parallel 6 \\
    > output_benchmark_luad_full.txt 2>&1 &
  tail -f output_benchmark_luad_full.txt
  tail -f /home/rapids/notebooks/slima/results_luad_full/logs/worker_*.txt
"""

import os, sys, json, time, argparse, warnings, hashlib, platform
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from dataclasses import asdict, dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
import sklearn

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore", category=UserWarning)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

# ══════════════════════════════════════════════════════════════════════════════
#  CONSTANTS
# ══════════════════════════════════════════════════════════════════════════════
GENES = ["TP53", "EGFR", "KRAS", "STK11", "KEAP1", "RBM10"]

# Column order of pattern_probs.npy. It is the id2label of the FuzzyArcLoss V2
# checkpoint, propagated by pipeline_6gpu_parallel.py, and it is what the LCHAI
# inference service uses to name the Choquet read-outs.
#
# Earlier runs hard-coded an alphabetical list containing "mucinous", which is
# not one of the six ANORAK growth patterns at all. That list mislabelled every
# reported singleton and interaction index: the KRAS lepidic x solid value of
# +0.032 was written to the JSON under the key "mucinous x papillary", while the
# key "lepidic x solid" actually held cribriform x acinar. Any consumer of those
# historical JSON files must remap through PATTERN_NAMES_LEGACY below.
PATTERN_NAMES = [
    "micropapillary", "cribriform", "papillary", "lepidic", "solid", "acinar",
]

PATTERN_NAMES_LEGACY = [
    "acinar", "lepidic", "micropapillary", "mucinous", "papillary", "solid",
]

CONDITION_NAMES = [
    "baseline0_logistic",
    "baseline1_xgboost",
    "baseline2_abmil_embeddings",
    "baseline3_abmil_patterns",
    "proposed_abmil_concat",
    "ablation_abmil_onehot",
    "proposed_fuzzy_choquet",
]

CONDITION_LABELS = {
    "baseline0_logistic":       "B0\nLogReg",
    "baseline1_xgboost":          "B1\nXGB",
    "baseline2_abmil_embeddings": "B2\nABMIL\nemb",
    "baseline3_abmil_patterns":   "B3\nABMIL\npat",
    "proposed_abmil_concat":      "Prop.\nconcat",
    "ablation_abmil_onehot":      "Abl.\none-hot",
    "proposed_fuzzy_choquet":     "Fuzzy\nChoquet",
}

CONDITION_COLORS = {
    "baseline0_logistic":       "#64B5CD",
    "baseline1_xgboost":          "#4C72B0",
    "baseline2_abmil_embeddings": "#DD8452",
    "baseline3_abmil_patterns":   "#55A868",
    "proposed_abmil_concat":      "#C44E52",
    "ablation_abmil_onehot":      "#8172B2",
    "proposed_fuzzy_choquet":     "#937860",
}

# ══════════════════════════════════════════════════════════════════════════════
#  CONFIG
# ══════════════════════════════════════════════════════════════════════════════
@dataclass
class Config:
    data_dir:          str   = "data"
    results_dir:       str   = "results"
    slide_list:        Optional[str] = None   # path to txt with slide IDs (one per line)
    n_folds:           int   = 5
    seed:              int   = 42
    abmil_epochs:      int   = 50
    abmil_lr:          float = 1e-4
    abmil_wd:          float = 1e-5
    abmil_hidden:      int   = 256
    abmil_attn_dim:    int   = 128
    abmil_dropout:     float = 0.25
    batch_size:        int   = 1
    device:            str   = "cuda" if torch.cuda.is_available() else "cpu"
    xgb_n_estimators:  int   = 300
    xgb_max_depth:     int   = 4
    xgb_lr:            float = 0.05
    min_positive_frac: float = 0.05
    inner_val_frac:    float = 0.15
    choquet_max_tiles: int = 512
    split_mode:        str = "patient"
    conditions:        List[str] = field(default_factory=lambda: CONDITION_NAMES)
    genes:             List[str] = field(default_factory=lambda: GENES)
    gpu_id:            Optional[int] = None   # for worker processes
    resume:            bool = False
    preflight_only:    bool = False
    strict_n_folds:    bool = True
    run_fingerprint:   str = ""


# ══════════════════════════════════════════════════════════════════════════════
#  PROGRESS HELPERS
# ══════════════════════════════════════════════════════════════════════════════
def _tag(cfg: Config, gene: str = "") -> str:
    """Prefix for print statements: [GPU X | GENE]"""
    parts = []
    if cfg.gpu_id is not None:
        parts.append(f"GPU {cfg.gpu_id}")
    if gene:
        parts.append(gene)
    return f"[{' | '.join(parts)}] " if parts else ""


def _bar(current: int, total: int, width: int = 20) -> str:
    filled = int(width * current / max(total, 1))
    return f"[{'█'*filled}{'░'*(width-filled)}] {current}/{total}"


def _stable_seed(base_seed: int, *parts: object) -> int:
    """Derive an order-independent 31-bit seed for one experimental unit."""
    payload = "::".join([str(base_seed), *(str(part) for part in parts)])
    digest = hashlib.sha256(payload.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % (2**31 - 1)


def _seed_everything(seed: int) -> None:
    """Reset every RNG used by training before constructing a model."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def _atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _cohort_fingerprint(data_dir: Path, slide_list: Optional[str]) -> str:
    """Fingerprint labels, selected IDs, and every model-input byte."""
    labels_path = data_dir / "labels.csv"
    digest = hashlib.sha256()
    digest.update(_sha256_file(labels_path).encode("ascii"))
    if slide_list:
        list_path = Path(slide_list)
        digest.update(_sha256_file(list_path).encode("ascii"))
        slide_ids = [
            line.strip()
            for line in list_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    else:
        slide_ids = sorted(
            path.name for path in (data_dir / "slides").iterdir()
            if path.is_dir()
        )
    for slide_id in sorted(slide_ids):
        for filename in ("embeddings.npy", "pattern_probs.npy", "pattern_labels.npy"):
            path = data_dir / "slides" / slide_id / filename
            if path.exists():
                digest.update(f"{slide_id}/{filename}:".encode("utf-8"))
                digest.update(_sha256_file(path).encode("ascii"))
    return digest.hexdigest()


# ══════════════════════════════════════════════════════════════════════════════
#  DATA LOADING
# ══════════════════════════════════════════════════════════════════════════════
class SlideData:
    def __init__(self, slide_id: str, data_dir: str):
        self.slide_id   = slide_id
        slide_dir       = Path(data_dir) / "slides" / slide_id
        prob_path       = slide_dir / "pattern_probs.npy"
        label_path      = slide_dir / "pattern_labels.npy"
        emb_path        = slide_dir / "embeddings.npy"

        if not prob_path.exists():
            raise FileNotFoundError(f"Missing pattern_probs.npy for {slide_id}")

        # Store paths only — arrays loaded on demand per fold to avoid OOM
        self._prob_path  = prob_path
        self._label_path = label_path if label_path.exists() else None
        self._emb_path   = emb_path if emb_path.exists() else None

        # Peek at shapes only (tiny read)
        tmp = np.load(str(prob_path), mmap_mode='r')
        self._n_tiles = tmp.shape[0]
        self.embed_dim = (int(np.load(str(emb_path), mmap_mode='r').shape[1])
                          if emb_path.exists() else None)
        # Arrays not loaded yet
        self.pattern_probs  = None
        self.pattern_labels = None
        self.embeddings     = None

    def load(self):
        """Load arrays into RAM. Call before training, unload after."""
        if self.pattern_probs is not None:
            return  # already loaded
        self.pattern_probs  = np.load(str(self._prob_path)).astype(np.float32)
        self.pattern_labels = (np.load(str(self._label_path)).astype(np.int64)
                               if self._label_path else
                               np.argmax(self.pattern_probs, axis=1))
        if self._emb_path:
            self.embeddings = np.load(str(self._emb_path)).astype(np.float32)
            n = min(self.embeddings.shape[0], self.pattern_probs.shape[0])
            self.embeddings     = self.embeddings[:n]
            self.pattern_probs  = self.pattern_probs[:n]
            self.pattern_labels = self.pattern_labels[:n]

    def unload(self):
        """Release arrays from RAM after fold completes."""
        self.pattern_probs  = None
        self.pattern_labels = None
        self.embeddings     = None

    def xgboost_features(self) -> np.ndarray:
        self.load()
        counts      = np.bincount(self.pattern_labels, minlength=6)
        percentages = counts / max(counts.sum(), 1)
        entropy     = -np.sum(percentages * np.log(percentages + 1e-9))
        return np.concatenate([percentages, [entropy]])   # (7,)


# ══════════════════════════════════════════════════════════════════════════════
#  BAG DATASET
# ══════════════════════════════════════════════════════════════════════════════
# v3 (derived from the implementation of record by make_runner_v3.py).
# Only proposed_abmil_concat and proposed_fuzzy_choquet change: PI z-scores the
# six pattern dimensions with training-fit statistics; FC takes the Choquet
# integral over ECDF-calibrated memberships and adds its contributions to the
# embedding-only logit through a linear head. B0-B3 and the one-hot ablation
# are byte-for-byte the v2 conditions.
CHOQUET_MODE = os.environ.get("CHOQUET_MODE", "bag")   # 'bag' (validated) | 'tile' (record integral)
assert CHOQUET_MODE in ("bag", "tile"), CHOQUET_MODE


class BagDataset(Dataset):
    def __init__(self, slides, labels, feature_mode, max_tiles=4096, training=True,
                 pattern_stats=None):
        self.slides       = slides
        self.labels       = labels
        self.feature_mode = feature_mode
        self.max_tiles    = max_tiles
        self.training     = training
        # v3: fold-level statistics estimated on the training-fit slides only.
        #   concat : {'mean': (6,), 'std': (6,)} tile-level z-score
        #   choquet: {'ecdf': [sorted bag means per pattern]} (bag mode) or
        #            {'ecdf_tile': [sorted tile probs per pattern]} (tile mode)
        self.pattern_stats = pattern_stats

    def __len__(self): return len(self.slides)

    def __getitem__(self, idx):
        slide = self.slides[idx]
        n     = slide._n_tiles

        if self.training and n > self.max_tiles:
            sel = np.random.choice(n, self.max_tiles, replace=False)
        else:
            sel = np.arange(n)

        probs = torch.from_numpy(slide.pattern_probs[sel])

        if self.feature_mode == "patterns":
            feat = probs
        else:
            if slide.embeddings is None:
                raise RuntimeError(f"No embeddings.npy for {slide.slide_id}")
            emb = torch.from_numpy(slide.embeddings[sel])
            if self.feature_mode == "embeddings":
                feat = emb
            elif self.feature_mode == "concat":
                if self.pattern_stats is not None:
                    mean = torch.as_tensor(self.pattern_stats["mean"], dtype=probs.dtype)
                    std  = torch.as_tensor(self.pattern_stats["std"], dtype=probs.dtype)
                    probs = (probs - mean) / std
                feat = torch.cat([emb, probs], dim=1)
            elif self.feature_mode == "onehot":
                oh   = F.one_hot(torch.from_numpy(slide.pattern_labels[sel]),
                                 num_classes=6).float()
                feat = torch.cat([emb, oh], dim=1)
            elif self.feature_mode == "choquet":
                if self.pattern_stats is None:
                    x = probs.mean(dim=0) if CHOQUET_MODE == "bag" else probs
                elif CHOQUET_MODE == "bag":
                    mu = probs.mean(dim=0)
                    x = torch.tensor(
                        [_ecdf(self.pattern_stats["ecdf"][k], float(mu[k]))
                         for k in range(mu.shape[0])], dtype=probs.dtype)
                else:
                    x = torch.from_numpy(_ecdf_columns(self.pattern_stats["ecdf_tile"],
                                                      probs.numpy()))
                feat = (emb, x)
            else:
                raise ValueError(f"Unknown feature_mode: {self.feature_mode}")

        return feat, torch.tensor(self.labels[idx], dtype=torch.float32)


def _ecdf(sorted_values: np.ndarray, x: float) -> float:
    """Membership of x in 'high for this cohort': mid-rank empirical CDF."""
    n = len(sorted_values)
    if n == 0:
        return float(x)
    lo = np.searchsorted(sorted_values, x, side="left")
    hi = np.searchsorted(sorted_values, x, side="right")
    return float((lo + hi) / (2.0 * n))


def _ecdf_columns(sorted_cols, X: np.ndarray) -> np.ndarray:
    """Column-wise mid-rank ECDF of a (T, K) array against K sorted references."""
    out = np.empty_like(X, dtype=np.float32)
    for k, ref in enumerate(sorted_cols):
        n = max(len(ref), 1)
        lo = np.searchsorted(ref, X[:, k], side="left")
        hi = np.searchsorted(ref, X[:, k], side="right")
        out[:, k] = (lo + hi) / (2.0 * n)
    return out


def pattern_stats_for(mode, slides):
    """v3 fold statistics from the training-fit slides (never from early-stop or test)."""
    if mode == "concat":
        acc = []
        for s in slides:
            s.load()
            acc.append(s.pattern_probs)
        tiles = np.concatenate(acc, axis=0)
        return {"mean": tiles.mean(0).astype(np.float32),
                "std": (tiles.std(0) + 1e-6).astype(np.float32)}
    if mode == "choquet":
        if CHOQUET_MODE == "tile":
            acc = []
            for s in slides:
                s.load()
                acc.append(s.pattern_probs)
            tiles = np.concatenate(acc, axis=0)
            return {"ecdf_tile": [np.sort(tiles[:, k]) for k in range(tiles.shape[1])]}
        means = []
        for s in slides:
            s.load()
            means.append(s.pattern_probs.mean(0))
        means = np.stack(means, axis=0)
        return {"ecdf": [np.sort(means[:, k]) for k in range(means.shape[1])]}
    return None


def collate_bags(batch):
    feats, labels = zip(*batch)
    if isinstance(feats[0], tuple):
        return list(feats), torch.stack(labels)
    return list(feats), torch.stack(labels)


# ══════════════════════════════════════════════════════════════════════════════
#  ABMIL MODEL
# ══════════════════════════════════════════════════════════════════════════════
class GatedAttention(nn.Module):
    def __init__(self, input_dim, hidden_dim=128):
        super().__init__()
        self.V = nn.Linear(input_dim, hidden_dim)
        self.U = nn.Linear(input_dim, hidden_dim)
        self.w = nn.Linear(hidden_dim, 1, bias=False)

    def forward(self, H):
        A = self.w(torch.tanh(self.V(H)) * torch.sigmoid(self.U(H)))
        A = torch.softmax(A, dim=0)
        return (A * H).sum(dim=0), A.squeeze(1)


class ABMIL(nn.Module):
    def __init__(self, input_dim, hidden_dim=256, attn_dim=128, dropout=0.25):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim), nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.attention  = GatedAttention(hidden_dim, attn_dim)
        self.classifier = nn.Linear(hidden_dim, 1)

    def forward(self, H, return_attention=False):
        h       = self.encoder(H)
        z, a    = self.attention(h)
        logit   = self.classifier(z).squeeze(-1)
        return (logit, a) if return_attention else (logit, None)


# ══════════════════════════════════════════════════════════════════════════════
#  FUZZY CHOQUET MIL
# ══════════════════════════════════════════════════════════════════════════════
class FuzzyMeasure(nn.Module):
    """2nd-order k-additive fuzzy measure over K pattern classes.

    This is the parameterisation of record: it is identical to the one in
    pattern_informed_abmil_benchmark_FuzzyChoquetAggregation.py and to
    FuzzyMeasure in the deployed LCHAI v2 inference service, so the learned
    v2 interaction indices remain comparable with the published figures and
    with the checkpoints served in production.

        mu(S) = sigmoid( sum_{i in S} sigmoid(v_i)
                         + sum_{i<j, i,j in S} v2_{ij} )

    Note that mu is a squashed score rather than a normalised capacity:
    mu(empty) != 0 and mu(full) != 1, and monotonicity is not enforced.
    The `capacity_diagnostics` method quantifies that departure so it can be
    reported instead of silently corrected.
    """

    def __init__(self, n_patterns=6):
        super().__init__()
        self.K  = n_patterns
        # singleton importances - initialise near uniform
        self.v  = nn.Parameter(torch.ones(n_patterns) / n_patterns)
        # pairwise interaction indices - initialise at zero (additive prior)
        self.v2 = nn.Parameter(torch.zeros(n_patterns, n_patterns))
        masks = torch.tensor([
            [(bits >> index) & 1 for index in range(n_patterns)]
            for bits in range(2**n_patterns)
        ], dtype=torch.float32)
        edges = [
            (bits, bits | (1 << index))
            for bits in range(2**n_patterns)
            for index in range(n_patterns)
            if not (bits & (1 << index))
        ]
        self.register_buffer("_all_masks", masks)
        self.register_buffer(
            "_edge_from", torch.tensor([edge[0] for edge in edges])
        )
        self.register_buffer(
            "_edge_to", torch.tensor([edge[1] for edge in edges])
        )

    def singleton_values(self):
        """Singleton coefficients as entered into mu, i.e. sigmoid(v)."""
        return torch.sigmoid(self.v)

    def interaction_values(self):
        """Learned pairwise interaction indices I_jk, i.e. raw upper-tri v2."""
        return torch.triu(self.v2, diagonal=1)

    def measure(self, subset_mask):
        singleton   = (subset_mask * torch.sigmoid(self.v)).sum(dim=-1)
        v2_upper    = torch.triu(self.v2, diagonal=1)
        outer       = subset_mask.unsqueeze(-1) * subset_mask.unsqueeze(-2)
        interaction = (outer * v2_upper).sum(dim=(-1, -2))
        return torch.sigmoid(singleton + interaction)

    @torch.no_grad()
    def capacity_diagnostics(self):
        """Report, never correct, how far mu is from a normalised capacity.

        Returns mu(empty), mu(full) and the total monotonicity violation
        summed over all 2^K - 1 covering edges of the subset lattice.
        """
        values = self.measure(self._all_masks)
        violation = F.relu(
            values[self._edge_from] - values[self._edge_to]
        ).sum()
        empty = self.measure(torch.zeros(self.K, device=self.v.device))
        full  = self.measure(torch.ones(self.K, device=self.v.device))
        return float(empty), float(full), float(violation)


class FuzzyChoquetAggregation(nn.Module):
    def __init__(self, embed_dim, n_patterns=6, hidden_dim=256, attn_dim=128,
                 dropout=0.25, choquet_max_tiles=512):
        super().__init__()
        self.K                 = n_patterns
        self.choquet_max_tiles = choquet_max_tiles
        self.fuzzy_measure     = FuzzyMeasure(n_patterns)
        self.encoder       = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.LayerNorm(hidden_dim), nn.ReLU(inplace=True), nn.Dropout(dropout),
        )
        self.V_attn = nn.Linear(hidden_dim, attn_dim)
        self.U_attn = nn.Linear(hidden_dim, attn_dim)
        self.w_attn = nn.Linear(attn_dim, 1, bias=False)
        # v3: no projection of [cv, z_attn]; the contributions get their own
        # linear head in FuzzyChoquetMIL and the embedding branch is exactly B2.

    def choquet_integral_bag(self, pattern_vector):
        """v3 bag mode: six contribution terms of the discrete Choquet integral
        of the ECDF-calibrated bag membership vector (commensurable criteria)."""
        sorted_values, order = torch.sort(pattern_vector)
        previous = torch.cat([
            torch.zeros(1, device=pattern_vector.device),
            sorted_values[:-1],
        ])
        deltas = sorted_values - previous
        contributions = torch.zeros_like(pattern_vector)
        for rank in range(pattern_vector.shape[0]):
            subset = torch.zeros_like(pattern_vector)
            subset[order[rank:]] = 1.0
            contributions[order[rank]] = deltas[rank] * self.fuzzy_measure.measure(subset)
        return contributions

    def choquet_integral(self, pattern_probs):
        """[record integral; v3 tile mode feeds it ECDF-calibrated tile memberships]
        Choquet integral over N tiles, computed per pattern class.

        Implementation of record, identical to
        pattern_informed_abmil_benchmark_FuzzyChoquetAggregation.py: for each
        class k the tiles are sorted by membership p_{ik} descending and the
        fuzzy subset A_{(i)} is represented by the cumulative mean membership
        vector of the top-i tiles.

            C_k = sum_i p_{(i)k} * [ mu(A_{(i)}) - mu(A_{(i+1)}) ]

        Bags larger than `choquet_max_tiles` are subsampled, as in the
        published runs. The draw is reproducible because every experimental
        unit seeds all RNGs via _seed_everything before training starts.
        """
        N, K = pattern_probs.shape

        if N > self.choquet_max_tiles:
            idx = torch.randperm(N, device=pattern_probs.device)[
                : self.choquet_max_tiles
            ]
            pattern_probs = pattern_probs[idx]
            N = self.choquet_max_tiles

        choquet_vals = torch.zeros(K, device=pattern_probs.device)

        for k in range(K):
            order    = torch.argsort(pattern_probs[:, k], descending=True)
            sorted_p = pattern_probs[order]                       # (N, K)

            cumsum   = torch.cumsum(sorted_p, dim=0)              # (N, K)
            ranks    = torch.arange(
                1, N + 1, device=pattern_probs.device
            ).float().unsqueeze(1)                                # (N, 1)
            cum_mean = cumsum / ranks              # (N, K) - A_{(i)} indicator

            mu_i  = self.fuzzy_measure.measure(cum_mean)          # (N,)
            mu_i1 = torch.cat([
                mu_i[1:], torch.zeros(1, device=pattern_probs.device)
            ])                                                    # (N,)

            f_sorted = sorted_p[:, k]                             # (N,)
            choquet_vals[k] = (f_sorted * (mu_i - mu_i1)).sum()

        return choquet_vals                                       # (K,)

    def forward(self, H, x):
        h      = self.encoder(H)
        A      = self.w_attn(torch.tanh(self.V_attn(h)) * torch.sigmoid(self.U_attn(h)))
        A      = torch.softmax(A, dim=0)
        z_attn = (A * h).sum(dim=0)
        cv     = self.choquet_integral_bag(x) if x.dim() == 1 else self.choquet_integral(x)
        return z_attn, cv, A.squeeze(1)


class FuzzyChoquetMIL(nn.Module):
    def __init__(
        self, embed_dim, n_patterns=6, hidden_dim=256, attn_dim=128,
        dropout=0.25, choquet_max_tiles=512,
    ):
        super().__init__()
        self.aggregator = FuzzyChoquetAggregation(
            embed_dim, n_patterns, hidden_dim, attn_dim, dropout,
            choquet_max_tiles,
        )
        self.classifier = nn.Linear(hidden_dim, 1)
        # v3: linear head on the six Choquet contributions. Initialised to ones,
        # not zeros: with w = 0 the gradient reaching the fuzzy measure is exactly
        # zero (it only flows through w), so a measure that starts additive could
        # never grow the interaction that reads a conjunction. The bias is set at
        # -gain/2 so the initial pattern logit is centred.
        self.choquet_head = nn.Linear(n_patterns, 1, bias=True)
        nn.init.ones_(self.choquet_head.weight)
        nn.init.constant_(self.choquet_head.bias, -5.0)
        self.choquet_gain = 10.0

    def param_groups(self, lr, weight_decay):
        """v3: the pattern channel (measure + head) trains at 10x the base lr;
        the embedding branch keeps the B2 schedule."""
        fast = [p for n, p in self.named_parameters()
                if n.startswith("aggregator.fuzzy_measure") or n.startswith("choquet_head")]
        fast_ids = {id(p) for p in fast}
        slow = [p for p in self.parameters() if id(p) not in fast_ids]
        return [{"params": slow, "lr": lr, "weight_decay": weight_decay},
                {"params": fast, "lr": 10 * lr, "weight_decay": 0.0}]

    def forward(self, inputs, return_attention=False):
        H, x     = inputs
        z, cv, a = self.aggregator(H, x)
        logit    = (self.classifier(z).squeeze(-1)
                    + self.choquet_head(self.choquet_gain * cv).squeeze(-1))
        return (logit, a) if return_attention else (logit, None)


# ══════════════════════════════════════════════════════════════════════════════
#  TRAINING UTILITIES
# ══════════════════════════════════════════════════════════════════════════════
def _to_device(feat, device):
    if isinstance(feat, (tuple, list)):
        return (feat[0].to(device), feat[1].to(device))
    return feat.to(device)


def train_one_epoch(model, loader, optimizer, device, pos_weight):
    model.train()
    criterion  = nn.BCEWithLogitsLoss(pos_weight=pos_weight.to(device))
    total_loss = 0.0
    n_slides   = 0

    for feats_list, labels in loader:
        labels = labels.to(device)
        optimizer.zero_grad()
        batch_loss = torch.tensor(0.0, device=device, requires_grad=True)
        for feat, label in zip(feats_list, labels):
            feat      = _to_device(feat, device)
            logit, _  = model(feat)
            loss      = criterion(logit.unsqueeze(0), label.unsqueeze(0))
            batch_loss = batch_loss + loss
            n_slides  += 1
        batch_loss = batch_loss / len(feats_list)
        batch_loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        total_loss += batch_loss.item()

    return total_loss / max(len(loader), 1)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    all_probs, all_labels = [], []
    for feats_list, labels in loader:
        for feat, label in zip(feats_list, labels):
            feat     = _to_device(feat, device)
            logit, _ = model(feat)
            all_probs.append(torch.sigmoid(logit).item())
            all_labels.append(label.item())

    probs  = np.array(all_probs)
    labels = np.array(all_labels)
    preds  = (probs >= 0.5).astype(int)
    m: Dict = {}
    try:    m["auroc"] = roc_auc_score(labels, probs)
    except: m["auroc"] = float("nan")
    try:    m["auprc"] = average_precision_score(labels, probs)
    except: m["auprc"] = float("nan")
    m["f1"]     = f1_score(labels, preds, zero_division=0)
    m["probs"]  = probs.tolist()
    m["labels"] = labels.tolist()
    return m


def _make_loaders(tr_slides, va_slides, tr_labels, va_labels, mode, training=True,
                  pattern_stats=None):
    tr_ds = BagDataset(tr_slides, tr_labels, mode, training=True, pattern_stats=pattern_stats)
    va_ds = BagDataset(va_slides, va_labels, mode, training=False, pattern_stats=pattern_stats)
    tr_ld = DataLoader(tr_ds, batch_size=1, shuffle=True,  collate_fn=collate_bags)
    va_ld = DataLoader(va_ds, batch_size=1, shuffle=False, collate_fn=collate_bags)
    return tr_ld, va_ld


def _patient_id(slide_id):
    parts = str(slide_id).split("-")
    return "-".join(parts[:3]) if len(parts) >= 3 else str(slide_id)


def _site_id(slide_id):
    parts = _patient_id(slide_id).split("-")
    return parts[1] if len(parts) >= 3 and parts[0] == "TCGA" else ""


def _groups(slides, mode):
    fn = _site_id if mode == "site" else _patient_id
    return np.asarray([fn(slide.slide_id) for slide in slides])


def _inner_split(slides, labels, cfg, gene, fold):
    """Reserve group-disjoint early-stopping data from outer training only."""
    groups = _groups(slides, cfg.split_mode)
    n_groups = len(np.unique(groups))
    target_splits = max(2, round(1 / cfg.inner_val_frac))
    chosen = None
    split_seed = _stable_seed(cfg.seed, cfg.split_mode, gene, fold, "inner")
    for n_splits in range(min(target_splits, n_groups), 1, -1):
        for attempt in range(50):
            splitter = StratifiedGroupKFold(
                n_splits=n_splits,
                shuffle=True,
                random_state=split_seed + attempt,
            )
            valid = [
                pair for pair in splitter.split(np.zeros(len(labels)), labels, groups)
                if np.unique(labels[pair[0]]).size == 2
                and np.unique(labels[pair[1]]).size == 2
            ]
            if valid:
                chosen = valid[fold % len(valid)]
                break
        if chosen is not None:
            break
    if chosen is None:
        raise ValueError("Could not construct a two-class inner early-stop split")
    tr_idx, es_idx = chosen
    return (
        [slides[i] for i in tr_idx],
        [slides[i] for i in es_idx],
        labels[tr_idx],
        labels[es_idx],
    )


def _outer_splits(slides, labels, cfg, gene):
    """Generate patient- or site-preserved folds, avoiding single-class tests."""
    groups = _groups(slides, cfg.split_mode)
    candidates = [cfg.n_folds]
    if cfg.split_mode == "site" and not cfg.strict_n_folds:
        candidates += [n for n in range(cfg.n_folds - 1, 1, -1)]

    for n_splits in candidates:
        split_seed = _stable_seed(
            cfg.seed, cfg.split_mode, gene, n_splits, "outer"
        )
        for attempt in range(50):
            splitter = StratifiedGroupKFold(
                n_splits=n_splits,
                shuffle=True,
                random_state=split_seed + attempt,
            )
            splits = list(splitter.split(np.zeros(len(labels)), labels, groups))
            if all(np.unique(labels[test_idx]).size == 2 for _, test_idx in splits):
                return splits
    raise ValueError(
        f"Could not construct {cfg.split_mode}-preserved folds with both "
        "classes in every outer test fold"
    )


def _eval_loader(slides, labels, mode, pattern_stats=None):
    dataset = BagDataset(slides, labels, mode, training=False, pattern_stats=pattern_stats)
    return DataLoader(
        dataset, batch_size=1, shuffle=False, collate_fn=collate_bags
    )


def _abmil_loop(model, tr_ld, es_ld, cfg, pos_weight, tag, condition, gene, fold):
    """Train with early stopping on an inner split, never the outer test fold."""
    params = (model.param_groups(cfg.abmil_lr, cfg.abmil_wd)
              if hasattr(model, "param_groups") else model.parameters())
    optimizer = torch.optim.AdamW(params, lr=cfg.abmil_lr, weight_decay=cfg.abmil_wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.abmil_epochs, eta_min=1e-6)

    best_auroc, best_state, best_val = -1.0, None, {}
    patience, no_improve = 15, 0
    t0 = time.time()

    print(f"  {tag}  ┌─ {condition} | {gene} fold{fold+1} | {cfg.abmil_epochs} epochs", flush=True)

    for epoch in range(cfg.abmil_epochs):
        loss  = train_one_epoch(model, tr_ld, optimizer, cfg.device, pos_weight)
        val_m = evaluate(model, es_ld, cfg.device)
        scheduler.step()

        auroc = val_m.get("auroc", float("nan"))
        f1    = val_m.get("f1", float("nan"))
        mark  = " ★" if (not np.isnan(auroc) and auroc > best_auroc) else ""

        print(
            f"  {tag}  │  ep {epoch+1:3d}/{cfg.abmil_epochs}"
            f"  loss={loss:.4f}"
            f"  AUROC={auroc:.4f}"
            f"  F1={f1:.4f}"
            f"  lr={scheduler.get_last_lr()[0]:.2e}"
            f"{mark}",
            flush=True
        )

        if not np.isnan(auroc) and auroc > best_auroc:
            best_auroc = auroc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_val   = val_m
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"  {tag}  │  Early stop at epoch {epoch+1}", flush=True)
                break

    elapsed = time.time() - t0
    print(
        f"  {tag}  └─ Best AUROC={best_auroc:.4f}  ({elapsed:.0f}s)",
        flush=True
    )
    if best_state:
        model.load_state_dict(best_state)
    return model


# ══════════════════════════════════════════════════════════════════════════════
#  CONDITION TRAINERS
# ══════════════════════════════════════════════════════════════════════════════
def train_abmil(tr_slides, va_slides, tr_labels, va_labels, mode, cfg, tag, gene, fold):
    embed_dim = next((s.embed_dim for s in tr_slides if s.embed_dim is not None), 512)
    input_dim = {"embeddings": embed_dim, "patterns": 6,
                 "concat": embed_dim+6, "onehot": embed_dim+6}[mode]

    model = ABMIL(input_dim, cfg.abmil_hidden, cfg.abmil_attn_dim, cfg.abmil_dropout).to(cfg.device)
    fit_slides, es_slides, fit_labels, es_labels = _inner_split(
        tr_slides, tr_labels, cfg, gene, fold
    )
    pos_frac   = fit_labels.mean()
    pos_weight = torch.tensor([(1 - pos_frac) / max(pos_frac, 1e-6)])
    stats = pattern_stats_for(mode, fit_slides)
    tr_ld, es_ld = _make_loaders(
        fit_slides, es_slides, fit_labels, es_labels, mode, pattern_stats=stats
    )

    cond_name = {"embeddings": "baseline2_abmil_embeddings", "patterns": "baseline3_abmil_patterns",
                 "concat": "proposed_abmil_concat", "onehot": "ablation_abmil_onehot"}[mode]
    model = _abmil_loop(
        model, tr_ld, es_ld, cfg, pos_weight, tag, cond_name, gene, fold
    )
    return model, evaluate(
        model, _eval_loader(va_slides, va_labels, mode, pattern_stats=stats), cfg.device
    )


def train_fuzzy_choquet(tr_slides, va_slides, tr_labels, va_labels, cfg, tag, gene, fold):
    embed_dim  = next((s.embed_dim for s in tr_slides if s.embed_dim is not None), 512)
    model      = FuzzyChoquetMIL(
        embed_dim,
        6,
        cfg.abmil_hidden,
        cfg.abmil_attn_dim,
        cfg.abmil_dropout,
        cfg.choquet_max_tiles,
    ).to(cfg.device)
    fit_slides, es_slides, fit_labels, es_labels = _inner_split(
        tr_slides, tr_labels, cfg, gene, fold
    )
    n_pos      = fit_labels.sum()
    n_neg      = len(fit_labels) - n_pos
    pos_weight = torch.tensor([n_neg / max(n_pos, 1)], dtype=torch.float32)
    stats = pattern_stats_for("choquet", fit_slides)
    tr_ld, es_ld = _make_loaders(
        fit_slides, es_slides, fit_labels, es_labels, "choquet", pattern_stats=stats
    )

    model = _abmil_loop(
        model, tr_ld, es_ld, cfg, pos_weight, tag,
        "proposed_fuzzy_choquet", gene, fold
    )
    best_val = evaluate(
        model, _eval_loader(va_slides, va_labels, "choquet", pattern_stats=stats), cfg.device
    )

    # Save fuzzy measure for interpretability. Field names and definitions
    # match the published runs so that the new results are directly
    # comparable with the thesis artefacts and the LCHAI v2 checkpoints.
    fm  = model.aggregator.fuzzy_measure
    shv = fm.singleton_values().detach().cpu().numpy()
    v2u = fm.interaction_values().detach().cpu().numpy()
    best_val["fuzzy_shapley_values"] = dict(zip(PATTERN_NAMES, shv.tolist()))
    best_val["fuzzy_interactions"]   = {
        f"{PATTERN_NAMES[i]}×{PATTERN_NAMES[j]}": float(v2u[i, j])
        for i in range(6) for j in range(i+1, 6)
    }
    # Departure from a normalised capacity, reported rather than corrected.
    empty, full, violation = fm.capacity_diagnostics()
    best_val["fuzzy_capacity_empty"]         = empty
    best_val["fuzzy_capacity_full"]          = full
    best_val["fuzzy_monotonicity_violation"] = violation
    best_val["choquet_mode"] = CHOQUET_MODE
    best_val["choquet_head_weights"] = dict(zip(
        PATTERN_NAMES, model.choquet_head.weight.detach().cpu().numpy().ravel().tolist()))
    best_val["choquet_head_bias"] = float(model.choquet_head.bias.detach().cpu())
    return model, best_val


def train_xgboost(tr_slides, va_slides, tr_labels, va_labels, cfg, tag, gene, fold):
    t0 = time.time()
    print(f"  {tag}  ┌─ baseline1_xgboost | {gene} fold{fold+1}", flush=True)
    X_tr = np.vstack([s.xgboost_features() for s in tr_slides])
    X_va = np.vstack([s.xgboost_features() for s in va_slides])
    spw  = (tr_labels == 0).sum() / max((tr_labels == 1).sum(), 1)
    clf  = xgb.XGBClassifier(
        n_estimators=cfg.xgb_n_estimators, max_depth=cfg.xgb_max_depth,
        learning_rate=cfg.xgb_lr, scale_pos_weight=spw,
        use_label_encoder=False, eval_metric="logloss",
        random_state=_stable_seed(
            cfg.seed, cfg.split_mode, gene, fold, "baseline1_xgboost"
        ),
        verbosity=0,
    )
    clf.fit(X_tr, tr_labels)
    probs = clf.predict_proba(X_va)[:, 1]
    preds = (probs >= 0.5).astype(int)
    m: Dict = {}
    try:    m["auroc"] = roc_auc_score(va_labels, probs)
    except: m["auroc"] = float("nan")
    try:    m["auprc"] = average_precision_score(va_labels, probs)
    except: m["auprc"] = float("nan")
    m["f1"]                   = f1_score(va_labels, preds, zero_division=0)
    m["probs"]                = probs.tolist()
    m["labels"]               = va_labels.tolist()
    m["feature_importances"]  = dict(zip(PATTERN_NAMES + ["entropy"], clf.feature_importances_.tolist()))
    elapsed = time.time() - t0
    print(f"  {tag}  └─ AUROC={m['auroc']:.4f}  F1={m['f1']:.4f}  ({elapsed:.0f}s)", flush=True)
    return m


def train_logistic(tr_slides, va_slides, tr_labels, va_labels, cfg, tag, gene, fold):
    """Linear control on the same six fractions plus entropy used by B1."""
    t0 = time.time()
    print(f"  {tag}  ┌─ baseline0_logistic | {gene} fold{fold+1}", flush=True)
    X_tr = np.vstack([s.xgboost_features() for s in tr_slides])
    X_va = np.vstack([s.xgboost_features() for s in va_slides])
    clf = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=1.0,
            class_weight="balanced",
            max_iter=2000,
            random_state=_stable_seed(
                cfg.seed, cfg.split_mode, gene, fold, "baseline0_logistic"
            ),
        ),
    )
    clf.fit(X_tr, tr_labels)
    probs = clf.predict_proba(X_va)[:, 1]
    preds = (probs >= 0.5).astype(int)
    m: Dict = {}
    try:    m["auroc"] = roc_auc_score(va_labels, probs)
    except: m["auroc"] = float("nan")
    try:    m["auprc"] = average_precision_score(va_labels, probs)
    except: m["auprc"] = float("nan")
    m["f1"] = f1_score(va_labels, preds, zero_division=0)
    m["probs"] = probs.tolist()
    m["labels"] = va_labels.tolist()
    elapsed = time.time() - t0
    print(f"  {tag}  └─ AUROC={m['auroc']:.4f}  F1={m['f1']:.4f}  ({elapsed:.0f}s)", flush=True)
    return m


def _train_condition(
    condition, tr_slides, va_slides, tr_labels, va_labels, cfg, tag, gene, fold
):
    """Train one order-independent condition and attach its seed receipt."""
    unit_seed = _stable_seed(cfg.seed, cfg.split_mode, gene, fold, condition)
    _seed_everything(unit_seed)
    if condition == "baseline0_logistic":
        metrics = train_logistic(
            tr_slides, va_slides, tr_labels, va_labels, cfg, tag, gene, fold
        )
    elif condition == "baseline1_xgboost":
        metrics = train_xgboost(
            tr_slides, va_slides, tr_labels, va_labels, cfg, tag, gene, fold
        )
    elif condition in {
        "baseline2_abmil_embeddings",
        "baseline3_abmil_patterns",
        "proposed_abmil_concat",
        "ablation_abmil_onehot",
    }:
        mode = {
            "baseline2_abmil_embeddings": "embeddings",
            "baseline3_abmil_patterns": "patterns",
            "proposed_abmil_concat": "concat",
            "ablation_abmil_onehot": "onehot",
        }[condition]
        _, metrics = train_abmil(
            tr_slides, va_slides, tr_labels, va_labels,
            mode, cfg, tag, gene, fold,
        )
    elif condition == "proposed_fuzzy_choquet":
        _, metrics = train_fuzzy_choquet(
            tr_slides, va_slides, tr_labels, va_labels, cfg, tag, gene, fold
        )
    else:
        raise ValueError(f"Unknown condition: {condition}")
    metrics["unit_seed"] = unit_seed
    metrics["run_fingerprint"] = cfg.run_fingerprint
    return metrics


# ══════════════════════════════════════════════════════════════════════════════
#  SAVE / AGGREGATE / PLOT
# ══════════════════════════════════════════════════════════════════════════════
def _fold_paths(results_dir, condition, gene, fold):
    results_dir = Path(results_dir)
    return (
        results_dir / f"metrics_{condition}_{gene}_fold{fold}.json",
        results_dir / "oof" / f"oof_{condition}_{gene}_fold{fold}.csv",
    )


def _load_completed_fold(
    results_dir, condition, gene, fold, val_slides,
    expected_seed=None, expected_fingerprint=None,
):
    """Return saved metrics only when JSON and OOF form one valid unit."""
    metrics_path, oof_path = _fold_paths(
        results_dir, condition, gene, fold
    )
    if not metrics_path.exists() or not oof_path.exists():
        return None
    try:
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        oof = pd.read_csv(oof_path)
    except (OSError, ValueError, json.JSONDecodeError):
        return None
    required = {
        "slide_id", "patient_id", "site", "gene", "condition",
        "fold", "label", "prob",
    }
    expected_ids = [slide.slide_id for slide in val_slides]
    if (
        not required.issubset(oof.columns)
        or len(oof) != len(expected_ids)
        or oof["slide_id"].astype(str).tolist() != expected_ids
        or not oof["gene"].eq(gene).all()
        or not oof["condition"].eq(condition).all()
        or not oof["fold"].eq(fold).all()
        or not np.isfinite(oof["prob"].to_numpy(dtype=float)).all()
        or not {"auroc", "auprc", "f1"}.issubset(metrics)
        or (
            expected_seed is not None
            and metrics.get("unit_seed") != expected_seed
        )
        or (
            expected_fingerprint is not None
            and metrics.get("run_fingerprint") != expected_fingerprint
        )
    ):
        return None
    return metrics


def _save_fold(results_dir, condition, gene, fold, metrics, val_slides):
    """Persist summary metrics and the patient-addressable OOF predictions.

    The original runner discarded ``probs`` and ``labels``.  That made paired
    patient bootstrap contrasts impossible to reconstruct after training.
    Keep the compact JSON for backwards compatibility and write one tidy OOF
    CSV per condition/gene/fold alongside it.
    """
    out, oof_out = _fold_paths(results_dir, condition, gene, fold)
    clean = {k: v for k, v in metrics.items() if k not in ("probs", "labels")}

    probs = metrics.get("probs", [])
    labels = metrics.get("labels", [])
    if len(probs) != len(labels) or len(probs) != len(val_slides):
        raise ValueError(
            f"OOF length mismatch for {condition}/{gene}/fold{fold}: "
            f"{len(probs)} probabilities, {len(labels)} labels, "
            f"{len(val_slides)} validation slides"
        )

    def tcga_patient(slide_id):
        parts = str(slide_id).split("-")
        return "-".join(parts[:3]) if len(parts) >= 3 else str(slide_id)

    rows = []
    for slide, label, prob in zip(val_slides, labels, probs):
        slide_id = slide.slide_id
        patient_id = tcga_patient(slide_id)
        parts = patient_id.split("-")
        rows.append({
            "slide_id": slide_id,
            "patient_id": patient_id,
            "site": parts[1] if len(parts) >= 3 and parts[0] == "TCGA" else "",
            "gene": gene,
            "condition": condition,
            "fold": fold,
            "label": int(label),
            "prob": float(prob),
        })

    oof_out.parent.mkdir(parents=True, exist_ok=True)
    oof_tmp = oof_out.with_name(f".{oof_out.name}.{os.getpid()}.tmp")
    pd.DataFrame(rows).to_csv(oof_tmp, index=False)
    os.replace(oof_tmp, oof_out)
    _atomic_json(out, clean)


def build_summary(all_results, cfg, active_conditions=None):
    rows = []
    for condition in (active_conditions or CONDITION_NAMES):
        for gene in cfg.genes:
            fold_metrics = all_results.get(condition, {}).get(gene, [])
            if not fold_metrics:
                continue
            aurocs = [m.get("auroc", np.nan) for m in fold_metrics]
            auprc  = [m.get("auprc", np.nan) for m in fold_metrics]
            f1s    = [m.get("f1",    np.nan) for m in fold_metrics]
            rows.append({
                "condition":  condition,
                "gene":       gene,
                "n_folds":    len(fold_metrics),
                "auroc_mean": np.nanmean(aurocs),
                "auroc_std":  np.nanstd(aurocs),
                "auprc_mean": np.nanmean(auprc),
                "auprc_std":  np.nanstd(auprc),
                "f1_mean":    np.nanmean(f1s),
                "f1_std":     np.nanstd(f1s),
            })
    return pd.DataFrame(rows)


def _write_unit_manifest(results_dir, conditions, genes, n_folds):
    rows = []
    for gene in genes:
        for condition in conditions:
            for fold in range(n_folds):
                metrics_path, oof_path = _fold_paths(
                    results_dir, condition, gene, fold
                )
                complete = metrics_path.exists() and oof_path.exists()
                rows.append({
                    "gene": gene,
                    "condition": condition,
                    "fold": fold,
                    "status": "complete" if complete else "missing",
                    "metrics_file": metrics_path.name,
                    "oof_file": str(oof_path.relative_to(Path(results_dir))),
                    "metrics_sha256": (
                        hashlib.sha256(metrics_path.read_bytes()).hexdigest()
                        if metrics_path.exists() else ""
                    ),
                    "oof_sha256": (
                        hashlib.sha256(oof_path.read_bytes()).hexdigest()
                        if oof_path.exists() else ""
                    ),
                })
    manifest = pd.DataFrame(rows)
    manifest.to_csv(Path(results_dir) / "unit_manifest.csv", index=False)
    return manifest


def plot_summary(summary, results_dir):
    results_dir = Path(results_dir)
    if summary.empty or "gene" not in summary.columns:
        print("plot_summary: empty summary — skipping.")
        return
    genes       = sorted(summary["gene"].unique())
    conditions  = [c for c in CONDITION_NAMES if c in summary["condition"].values]
    n_genes     = len(genes)
    n_cond      = len(conditions)
    bar_w       = 0.13

    fig, axes = plt.subplots(1, n_genes, figsize=(4.5 * n_genes, 5.5), sharey=True)
    if n_genes == 1:
        axes = [axes]

    for ax, gene in zip(axes, genes):
        gene_df = summary[summary["gene"] == gene]
        for i, cond in enumerate(conditions):
            row = gene_df[gene_df["condition"] == cond]
            if row.empty:
                continue
            auroc = row["auroc_mean"].values[0]
            std   = row["auroc_std"].values[0]
            x     = i * (bar_w + 0.01)
            color = CONDITION_COLORS[cond]
            ax.bar(x, auroc, bar_w, yerr=std, color=color, capsize=3,
                   label=CONDITION_LABELS[cond] if gene == genes[0] else "")
            ax.text(x, auroc + std + 0.005, f"{auroc:.2f}",
                    ha="center", fontsize=7.5, rotation=0)
        ax.set_title(gene, fontsize=12, fontweight="bold")
        ax.set_ylim(0.4, 1.05)
        ax.set_ylabel("AUROC" if gene == genes[0] else "")
        ax.set_xticks([])
        ax.axhline(0.5, color="gray", ls="--", lw=0.8)

    handles = [plt.Rectangle((0,0),1,1, color=CONDITION_COLORS[c]) for c in conditions]
    labels  = [CONDITION_LABELS[c] for c in conditions]
    fig.legend(handles, labels, loc="lower center", ncol=len(conditions),
               fontsize=8, frameon=False, bbox_to_anchor=(0.5, -0.05))
    fig.suptitle(
        "Pattern-Informed ABMIL Benchmark — AUROC per Gene (mean ± std, 5-fold CV)",
        fontsize=12, fontweight="bold", y=1.02
    )
    plt.tight_layout()
    fig.savefig(results_dir / "auroc_by_gene.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Heatmap
    pivot = summary.pivot(index="condition", columns="gene", values="auroc_mean")
    pivot = pivot.reindex([c for c in CONDITION_NAMES if c in pivot.index])
    fig2, ax2 = plt.subplots(figsize=(len(genes)*1.5+1, len(conditions)*0.7+1))
    im = ax2.imshow(pivot.values, cmap="RdYlGn", vmin=0.5, vmax=0.9, aspect="auto")
    ax2.set_xticks(range(len(pivot.columns)));  ax2.set_xticklabels(pivot.columns, fontsize=10)
    ax2.set_yticks(range(len(pivot.index)));
    ax2.set_yticklabels([c.replace("_", "\n") for c in pivot.index], fontsize=8)
    for r in range(pivot.shape[0]):
        for c in range(pivot.shape[1]):
            val = pivot.values[r, c]
            if not np.isnan(val):
                ax2.text(c, r, f"{val:.3f}", ha="center", va="center", fontsize=9)
    plt.colorbar(im, ax=ax2, label="AUROC")
    ax2.set_title("AUROC Heatmap: Condition × Gene", fontsize=11)
    plt.tight_layout()
    fig2.savefig(results_dir / "auroc_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close(fig2)
    print(f"Plots saved → {results_dir}/auroc_by_gene.png  auroc_heatmap.png")


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN BENCHMARK LOOP
# ══════════════════════════════════════════════════════════════════════════════
def run_benchmark(cfg: Config):
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    data_dir    = Path(cfg.data_dir)
    results_dir = Path(cfg.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    tag = _tag(cfg)

    # Load labels
    labels_df = pd.read_csv(data_dir / "labels.csv")
    labels_df.set_index("slide_id", inplace=True)

    # Determine slide list
    if cfg.slide_list and Path(cfg.slide_list).exists():
        with open(cfg.slide_list) as f:
            allowed = set(l.strip() for l in f if l.strip())
        print(f"{tag}Using slide_list: {len(allowed)} slides from {cfg.slide_list}", flush=True)
    else:
        allowed = None

    # Discover slides
    slide_ids = [
        d.name for d in (data_dir / "slides").iterdir()
        if d.is_dir()
        and (d / "embeddings.npy").exists()
        and (d / "pattern_probs.npy").exists()
        and (allowed is None or d.name in allowed)
    ]
    slide_ids = [s for s in slide_ids if s in labels_df.index]
    print(f"{tag}Slides found: {len(slide_ids)}", flush=True)

    # Load slide data
    all_slides = []
    for sid in slide_ids:
        try:
            all_slides.append(SlideData(sid, cfg.data_dir))
        except Exception as e:
            print(f"{tag}WARNING: skip {sid}: {e}", flush=True)
    slide_ids = [s.slide_id for s in all_slides]
    print(f"{tag}Slides loaded: {len(all_slides)}", flush=True)

    has_embeddings = any(s._emb_path is not None for s in all_slides[:5])
    needs_emb = {"baseline2_abmil_embeddings", "proposed_abmil_concat",
                 "ablation_abmil_onehot", "proposed_fuzzy_choquet"}
    unknown = set(cfg.conditions) - set(CONDITION_NAMES)
    if unknown:
        raise ValueError(f"Unknown conditions: {sorted(unknown)}")
    active_conditions = [
        c for c in cfg.conditions if has_embeddings or c not in needs_emb
    ]
    print(f"{tag}Active conditions: {active_conditions}\n", flush=True)

    all_results = {c: {} for c in active_conditions}
    preflight_rows = []

    for gene in cfg.genes:
        if gene not in labels_df.columns:
            print(f"{tag}Gene {gene} not in labels.csv — skip", flush=True)
            continue

        gene_labels_raw = labels_df.loc[slide_ids, gene]
        valid_mask      = ~gene_labels_raw.isna()
        valid_slides    = [s for s, m in zip(all_slides, valid_mask) if m]
        valid_labels    = gene_labels_raw[valid_mask].values.astype(int)
        pos_frac        = valid_labels.mean()

        print(f"\n{tag}{'='*60}", flush=True)
        print(f"{tag}Gene: {gene}  slides={len(valid_slides)}  pos={pos_frac:.1%}", flush=True)
        print(f"{tag}{'='*60}", flush=True)

        if pos_frac < cfg.min_positive_frac or pos_frac > 1 - cfg.min_positive_frac:
            print(f"{tag}SKIP {gene}: extreme imbalance ({pos_frac:.1%})", flush=True)
            continue

        splits = _outer_splits(valid_slides, valid_labels, cfg, gene)
        print(
            f"{tag}Outer split: {cfg.split_mode}-preserved, "
            f"{len(splits)} folds",
            flush=True,
        )
        groups = _groups(valid_slides, cfg.split_mode)
        for fold_idx, (tr_idx, va_idx) in enumerate(splits):
            overlap = set(groups[tr_idx]).intersection(groups[va_idx])
            if overlap:
                raise RuntimeError(
                    f"{gene} fold {fold_idx}: leaked {cfg.split_mode} groups "
                    f"{sorted(overlap)[:5]}"
                )
            sites = sorted({_site_id(valid_slides[i].slide_id) for i in va_idx})
            preflight_rows.append({
                "split_mode": cfg.split_mode,
                "seed": cfg.seed,
                "gene": gene,
                "fold": fold_idx,
                "n_train": len(tr_idx),
                "n_test": len(va_idx),
                "n_positive_test": int(valid_labels[va_idx].sum()),
                "n_negative_test": int(len(va_idx) - valid_labels[va_idx].sum()),
                "n_sites_test": len(sites),
                "sites_test": ";".join(sites),
                "group_overlap": 0,
            })
        if cfg.preflight_only:
            continue

        for c in active_conditions:
            all_results[c][gene] = []

        for fold_idx, (tr_idx, va_idx) in enumerate(splits):
            print(f"\n{tag}── Fold {fold_idx+1}/{len(splits)} "
                  f"(train={len(tr_idx)}, val={len(va_idx)}) ──", flush=True)
            tr_sl = [valid_slides[i] for i in tr_idx]
            va_sl = [valid_slides[i] for i in va_idx]
            tr_lb = valid_labels[tr_idx]
            va_lb = valid_labels[va_idx]

            # Load only this fold's slides into RAM (~2GB max), unload after
            print(f"{tag}  Loading fold {fold_idx+1} slides...", flush=True)
            for s in tr_sl + va_sl:
                s.load()
            print(f"{tag}  Fold loaded ({len(tr_sl)+len(va_sl)} slides)", flush=True)

            for condition in active_conditions:
                saved = (
                    _load_completed_fold(
                        results_dir,
                        condition,
                        gene,
                        fold_idx,
                        va_sl,
                        _stable_seed(
                            cfg.seed, cfg.split_mode, gene, fold_idx, condition
                        ),
                        cfg.run_fingerprint,
                    )
                    if cfg.resume else None
                )
                if saved is not None:
                    print(
                        f"  {tag}  RESUME {condition} | {gene} "
                        f"fold{fold_idx + 1}",
                        flush=True,
                    )
                    all_results[condition][gene].append(saved)
                    continue
                metrics = _train_condition(
                    condition, tr_sl, va_sl, tr_lb, va_lb,
                    cfg, tag, gene, fold_idx,
                )
                all_results[condition][gene].append(metrics)
                _save_fold(
                    results_dir, condition, gene, fold_idx, metrics, va_sl
                )

            # Unload fold slides from RAM
            for s in tr_sl + va_sl:
                s.unload()

            # Fold summary
            print(f"\n{tag}── Fold {fold_idx+1} summary for {gene}:", flush=True)
            for c in active_conditions:
                fold_list = all_results[c][gene]
                if fold_list:
                    last = fold_list[-1]
                    print(f"  {tag}  {c:<36} AUROC={last.get('auroc', float('nan')):.4f}"
                          f"  F1={last.get('f1', float('nan')):.4f}", flush=True)

    fold_audit = pd.DataFrame(preflight_rows)
    fold_audit.to_csv(results_dir / "fold_audit.csv", index=False)
    if cfg.preflight_only:
        print(
            f"\n{tag}Preflight OK: {len(fold_audit)} folds → "
            f"{results_dir / 'fold_audit.csv'}",
            flush=True,
        )
        return

    summary      = build_summary(all_results, cfg, active_conditions)
    summary_path = results_dir / "summary_table.csv"
    summary.to_csv(summary_path, index=False)
    manifest = _write_unit_manifest(
        results_dir, active_conditions, cfg.genes, cfg.n_folds
    )
    print(f"\n{tag}Summary → {summary_path}", flush=True)
    print(
        f"{tag}Units complete: "
        f"{int(manifest['status'].eq('complete').sum())}/{len(manifest)}",
        flush=True,
    )
    print(summary.to_string(index=False), flush=True)
    plot_summary(summary, results_dir)


# ══════════════════════════════════════════════════════════════════════════════
#  CLI & PARALLEL LAUNCHER
# ══════════════════════════════════════════════════════════════════════════════
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir",         default="/home/rapids/notebooks/slima/data")
    p.add_argument("--results_dir",      default="/home/rapids/notebooks/slima/results_luad_full")
    p.add_argument("--slide_list",       default=None,
                   help="Path to txt file with one slide_id per line (e.g. luad_slide_ids_available.txt)")
    p.add_argument("--cohort_fingerprint", default=None,
                   help="Precomputed full-content cohort hash from the launcher")
    p.add_argument("--n_folds",          type=int,   default=5)
    p.add_argument("--seed",             type=int,   default=42)
    p.add_argument("--abmil_epochs",     type=int,   default=50)
    p.add_argument("--abmil_lr",         type=float, default=1e-4)
    p.add_argument("--abmil_hidden",     type=int,   default=256)
    p.add_argument("--abmil_attn_dim",   type=int,   default=128)
    p.add_argument("--abmil_dropout",    type=float, default=0.25)
    p.add_argument("--inner_val_frac",   type=float, default=0.15,
                   help="Fraction of each outer training fold used only for early stopping")
    p.add_argument("--choquet_max_tiles", type=int, default=512,
                   help="Tile cap for the Choquet integral, as in the published runs")
    p.add_argument("--split_mode", choices=("patient", "site"), default="patient",
                   help="Keep TCGA patients or entire submitting sites out of each test fold")
    p.add_argument("--xgb_n_estimators", type=int,   default=300)
    p.add_argument("--conditions", nargs="+", default=CONDITION_NAMES,
                   choices=CONDITION_NAMES)
    p.add_argument("--genes",            nargs="+",  default=GENES)
    p.add_argument("--gene_parallel",    type=int,   default=0,
                   help="Number of GPUs — spawns one subprocess per gene. 0=sequential.")
    p.add_argument("--resume", action="store_true",
                   help="Reuse only fold units with valid JSON and matching OOF")
    p.add_argument("--preflight_only", action="store_true",
                   help="Audit requested folds without loading arrays or training")
    p.add_argument("--allow_fold_reduction", action="store_true",
                   help="Allow site CV to fall below --n_folds (not recommended)")
    p.add_argument("--_gene_worker",     default=None, help=argparse.SUPPRESS)
    p.add_argument("--_gpu_id",          type=int,   default=None, help=argparse.SUPPRESS)
    return p.parse_args()


if __name__ == "__main__":
    import subprocess, sys
    args = parse_args()
    Path(args.results_dir).mkdir(parents=True, exist_ok=True)
    script_path = Path(__file__).resolve()
    code_sha256 = _sha256_file(script_path)
    cohort_sha256 = args.cohort_fingerprint or _cohort_fingerprint(
        Path(args.data_dir), args.slide_list
    )
    environment = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cudnn": (
            torch.backends.cudnn.version()
            if torch.backends.cudnn.is_available() else None
        ),
        "sklearn": sklearn.__version__,
        "xgboost": xgb.__version__,
    }
    method_config = {
        "n_folds": args.n_folds,
        "abmil_epochs": args.abmil_epochs,
        "abmil_lr": args.abmil_lr,
        "abmil_hidden": args.abmil_hidden,
        "abmil_attn_dim": args.abmil_attn_dim,
        "abmil_dropout": args.abmil_dropout,
        "inner_val_frac": args.inner_val_frac,
        "choquet_max_tiles": args.choquet_max_tiles,
        "choquet_mode": CHOQUET_MODE,
        "runner_variant": "v3",
        "pattern_names": PATTERN_NAMES,
        "xgb_n_estimators": args.xgb_n_estimators,
        "conditions": sorted(args.conditions),
        "strict_n_folds": not args.allow_fold_reduction,
        "code_sha256": code_sha256,
        "cohort_fingerprint": cohort_sha256,
        "environment": environment,
    }
    method_fingerprint = hashlib.sha256(
        json.dumps(method_config, sort_keys=True).encode("utf-8")
    ).hexdigest()
    run_fingerprint = hashlib.sha256(
        f"{method_fingerprint}:{args.split_mode}:{args.seed}".encode("utf-8")
    ).hexdigest()
    receipt = {
        key: value for key, value in vars(args).items()
        if not key.startswith("_")
    }
    receipt.update({
        "early_stopping_data": "inner training split",
        "outer_test_evaluations_per_model": 1,
        "strict_n_folds": not args.allow_fold_reduction,
        "script_path": str(script_path),
        "script_sha256": code_sha256,
        "cohort_fingerprint": cohort_sha256,
        "method_fingerprint": method_fingerprint,
        "run_fingerprint": run_fingerprint,
        "environment": environment,
    })
    config_path = Path(args.results_dir) / "run_config.json"
    if config_path.exists():
        existing = json.loads(config_path.read_text(encoding="utf-8"))
        has_units = any(Path(args.results_dir).glob("metrics_*.json"))
        if has_units and existing.get("run_fingerprint") != run_fingerprint:
            raise SystemExit(
                "Refusing to mix incompatible units in results_dir: "
                f"existing={existing.get('run_fingerprint', 'legacy')} "
                f"requested={run_fingerprint}"
            )
    _atomic_json(config_path, receipt)

    # ── Gene-parallel orchestrator ──────────────────────────────────────────
    if args.gene_parallel > 0 and args._gene_worker is None:
        n_gpus   = args.gene_parallel
        log_dir  = Path(args.results_dir) / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        procs    = {}

        print(f"[ORCHESTRATOR] {len(args.genes)} genes across {n_gpus} GPUs")
        for i, gene in enumerate(args.genes):
            gpu_id   = i % n_gpus
            log_path = log_dir / f"worker_{gene}.txt"
            cmd = [
                sys.executable, sys.argv[0],
                "--data_dir",         args.data_dir,
                "--results_dir",      args.results_dir,
                "--n_folds",          str(args.n_folds),
                "--seed",             str(args.seed),
                "--abmil_epochs",     str(args.abmil_epochs),
                "--abmil_lr",         str(args.abmil_lr),
                "--abmil_hidden",     str(args.abmil_hidden),
                "--abmil_attn_dim",   str(args.abmil_attn_dim),
                "--abmil_dropout",    str(args.abmil_dropout),
                "--inner_val_frac",   str(args.inner_val_frac),
                "--choquet_max_tiles", str(args.choquet_max_tiles),
                "--split_mode",       args.split_mode,
                "--xgb_n_estimators", str(args.xgb_n_estimators),
                "--conditions",       *args.conditions,
                "--genes",            gene,
                "--_gene_worker",     gene,
                "--_gpu_id",          str(gpu_id),
            ]
            if args.slide_list:
                cmd += ["--slide_list", args.slide_list]
            if args.cohort_fingerprint:
                cmd += ["--cohort_fingerprint", args.cohort_fingerprint]
            if args.resume:
                cmd += ["--resume"]
            if args.preflight_only:
                cmd += ["--preflight_only"]
            if args.allow_fold_reduction:
                cmd += ["--allow_fold_reduction"]
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
            fh = open(log_path, "w")
            pr = subprocess.Popen(cmd, stdout=fh, stderr=fh, env=env)
            procs[gene] = (pr, fh, log_path)
            print(f"  [GPU {gpu_id}] {gene} → PID {pr.pid}  log: {log_path}")
            time.sleep(0.5)

        print(f"\nMonitor all genes:  tail -f {log_dir}/worker_*.txt")
        print(f"Monitor one gene:   tail -f {log_dir}/worker_TP53.txt\n")

        while True:
            time.sleep(30)
            done      = {g: pr.poll() for g, (pr, _, _) in procs.items()}
            n_run     = sum(1 for rc in done.values() if rc is None)
            n_ok      = sum(1 for rc in done.values() if rc == 0)
            n_fail    = sum(1 for rc in done.values() if rc not in (None, 0))
            n_json    = len(list(Path(args.results_dir).glob("metrics_*.json")))
            expected  = len(args.genes) * args.n_folds * len(args.conditions)
            print(f"  [{time.strftime('%H:%M:%S')}]  "
                  f"Running={n_run}  OK={n_ok}  Failed={n_fail}  "
                  f"JSONs={n_json}/{expected}", flush=True)
            if all(rc is not None for rc in done.values()):
                break

        for g, (pr, fh, _) in procs.items():
            fh.close()

        failed = [g for g, (pr, _, _) in procs.items() if pr.returncode != 0]
        if failed:
            print(f"\n[ORCHESTRATOR] WARNING: failed genes: {failed}")
        else:
            print(f"\n[ORCHESTRATOR] All genes completed!")

        # Aggregate all JSON results
        print("\n[ORCHESTRATOR] Aggregating results …")
        all_results = {c: {} for c in args.conditions}
        for jp in sorted(Path(args.results_dir).glob("metrics_*.json")):
            stem  = jp.stem
            gene  = next((g for g in GENES if g in stem), None)
            if gene is None: continue
            fold  = int(stem.split("_fold")[-1])
            cend  = stem.rfind(f"_{gene}_fold")
            cond  = stem[len("metrics_"):cend]
            if cond not in all_results: continue
            if gene not in all_results[cond]:
                all_results[cond][gene] = []
            with open(jp) as f:
                all_results[cond][gene].append(json.load(f))

        active = [c for c in args.conditions if any(all_results[c].values())]
        cfg = Config(
            data_dir=args.data_dir, results_dir=args.results_dir,
            n_folds=args.n_folds, seed=args.seed,
            abmil_epochs=args.abmil_epochs, abmil_lr=args.abmil_lr,
            abmil_hidden=args.abmil_hidden, abmil_attn_dim=args.abmil_attn_dim,
            abmil_dropout=args.abmil_dropout, xgb_n_estimators=args.xgb_n_estimators,
            inner_val_frac=args.inner_val_frac,
            choquet_max_tiles=args.choquet_max_tiles,
            split_mode=args.split_mode, conditions=args.conditions,
            genes=args.genes,
            resume=args.resume, preflight_only=args.preflight_only,
            strict_n_folds=not args.allow_fold_reduction,
            run_fingerprint=run_fingerprint,
        )
        summary = build_summary(all_results, cfg, active)
        summary.to_csv(Path(args.results_dir) / "summary_table.csv", index=False)
        print(summary.to_string(index=False))
        plot_summary(summary, args.results_dir)
        sys.exit(0)

    # ── Worker / sequential mode ────────────────────────────────────────────
    if args._gpu_id is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args._gpu_id)

    cfg = Config(
        data_dir         = args.data_dir,
        results_dir      = args.results_dir,
        slide_list       = args.slide_list,
        n_folds          = args.n_folds,
        seed             = args.seed,
        abmil_epochs     = args.abmil_epochs,
        abmil_lr         = args.abmil_lr,
        abmil_hidden     = args.abmil_hidden,
        abmil_attn_dim   = args.abmil_attn_dim,
        abmil_dropout    = args.abmil_dropout,
        inner_val_frac   = args.inner_val_frac,
        choquet_max_tiles = args.choquet_max_tiles,
        split_mode       = args.split_mode,
        xgb_n_estimators = args.xgb_n_estimators,
        conditions       = args.conditions,
        genes            = args.genes,
        device           = "cuda" if torch.cuda.is_available() else "cpu",
        gpu_id           = args._gpu_id,
        resume            = args.resume,
        preflight_only    = args.preflight_only,
        strict_n_folds    = not args.allow_fold_reduction,
        run_fingerprint   = run_fingerprint,
    )

    print(f"Device: {cfg.device}  GPU: {cfg.gpu_id}  Genes: {cfg.genes}")
    run_benchmark(cfg)
