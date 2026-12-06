#!/usr/bin/env python
"""Derive pattern_informed_abmil_benchmark_v3.py from the v2 runner.

v3 changes exactly two conditions and leaves B0-B3 and the ablation untouched:

proposed_abmil_concat (PI)
    The six pattern-probability dimensions are z-scored with the mean and SD of
    the training-fit tiles of the fold before concatenation. In v2 they entered
    the 518-d encoder on their raw [0,1] scale next to CTransPath features,
    i.e. with ranges 10-50x smaller for the rare patterns, and the semi-
    synthetic test (P1) showed the head read almost none of a vocabulary signal
    that B3 read at 0.82.

proposed_fuzzy_choquet (FC)
    (a) The Choquet integral is taken over cohort-calibrated memberships
        mu_k = ECDF_k(mean_k) estimated on the training-fit bags of the fold,
        instead of over the raw bag-mean simplex. A Choquet integral assumes
        commensurable criteria; raw bag means are not (micropapillary 0.74 vs
        lepidic 0.015 in LUAD), so the sort inside the integral was dominated
        by the high-baseline patterns and the rare-pattern contributions were
        ~0.01-0.06. The 2-additive measure, its Shapley values and interactions
        are unchanged objects, now read on a common [0,1] scale.
    (b) The six Choquet contributions enter the logit through their own linear
        head, added to the embedding-only ABMIL logit:
            logit = classifier(z_attn) + w . cv + b
        instead of being concatenated with the 256-d attention vector and
        projected. The embedding branch is therefore exactly B2, FC - B2 is the
        contribution of the Choquet term, and the pattern channel cannot be
        drowned by the 256-d embedding activations before early stopping. The\n        contributions carry a fixed gain of 10 and the pattern channel (measure\n        + head) trains at 10x the base learning rate.

Usage:
    python make_runner_v3.py "pattern_informed_abmil_benchmark_v2 (3).py" pattern_informed_abmil_benchmark_v3.py
"""
from __future__ import annotations

import sys
from pathlib import Path

EDITS: list[tuple[str, str]] = [
    # ---- header -------------------------------------------------------------
    (
        '"""\nPattern-Informed ABMIL Benchmark — v2 LUAD Full Cohort\n',
        '"""\nPattern-Informed ABMIL Benchmark — v3 (cohort-calibrated pattern channel)\n'
        '=========================================================================\n'
        'Derived from v2 by make_runner_v3.py. Only proposed_abmil_concat and\n'
        'proposed_fuzzy_choquet change: PI z-scores the six pattern dimensions with\n'
        'training-fit statistics; FC integrates ECDF-calibrated memberships and adds\n'
        'the Choquet contributions to the embedding-only logit through a linear head.\n'
        'B0-B3 and the one-hot ablation are byte-for-byte the v2 conditions.\n\n'
        'v2 header follows.\n',
    ),
    # ---- dataset: optional per-fold statistics --------------------------------
    (
        "class BagDataset(Dataset):\n"
        "    def __init__(self, slides, labels, feature_mode, max_tiles=4096, training=True):\n"
        "        self.slides       = slides\n"
        "        self.labels       = labels\n"
        "        self.feature_mode = feature_mode\n"
        "        self.max_tiles    = max_tiles\n"
        "        self.training     = training\n",
        "class BagDataset(Dataset):\n"
        "    def __init__(self, slides, labels, feature_mode, max_tiles=4096, training=True,\n"
        "                 pattern_stats=None):\n"
        "        self.slides       = slides\n"
        "        self.labels       = labels\n"
        "        self.feature_mode = feature_mode\n"
        "        self.max_tiles    = max_tiles\n"
        "        self.training     = training\n"
        "        # v3: fold-level statistics estimated on the training-fit slides only.\n"
        "        #   concat : {'mean': (6,), 'std': (6,)} tile-level z-score\n"
        "        #   choquet: {'ecdf': [sorted bag means per pattern]} -> memberships\n"
        "        self.pattern_stats = pattern_stats\n",
    ),
    (
        "            elif self.feature_mode == \"concat\":\n"
        "                feat = torch.cat([emb, probs], dim=1)\n",
        "            elif self.feature_mode == \"concat\":\n"
        "                if self.pattern_stats is not None:\n"
        "                    mean = torch.as_tensor(self.pattern_stats[\"mean\"], dtype=probs.dtype)\n"
        "                    std  = torch.as_tensor(self.pattern_stats[\"std\"], dtype=probs.dtype)\n"
        "                    probs = (probs - mean) / std\n"
        "                feat = torch.cat([emb, probs], dim=1)\n",
    ),
    (
        "            elif self.feature_mode == \"choquet\":\n"
        "                feat = (emb, probs)\n",
        "            elif self.feature_mode == \"choquet\":\n"
        "                mu = probs.mean(dim=0)\n"
        "                if self.pattern_stats is not None:\n"
        "                    mu = torch.tensor(\n"
        "                        [_ecdf(self.pattern_stats[\"ecdf\"][k], float(mu[k]))\n"
        "                         for k in range(mu.shape[0])], dtype=probs.dtype)\n"
        "                feat = (emb, mu)\n",
    ),
    (
        "def collate_bags(batch):\n",
        "def _ecdf(sorted_values: np.ndarray, x: float) -> float:\n"
        "    \"\"\"Membership of x in 'high for this cohort': mid-rank empirical CDF.\"\"\"\n"
        "    n = len(sorted_values)\n"
        "    if n == 0:\n"
        "        return float(x)\n"
        "    lo = np.searchsorted(sorted_values, x, side=\"left\")\n"
        "    hi = np.searchsorted(sorted_values, x, side=\"right\")\n"
        "    return float((lo + hi) / (2.0 * n))\n\n\n"
        "def pattern_stats_for(mode, slides):\n"
        "    \"\"\"v3 fold statistics from the training-fit slides (never from early-stop or test).\"\"\"\n"
        "    if mode == \"concat\":\n"
        "        acc = []\n"
        "        for s in slides:\n"
        "            s.load()\n"
        "            acc.append(s.pattern_probs)\n"
        "        tiles = np.concatenate(acc, axis=0)\n"
        "        return {\"mean\": tiles.mean(0).astype(np.float32),\n"
        "                \"std\": (tiles.std(0) + 1e-6).astype(np.float32)}\n"
        "    if mode == \"choquet\":\n"
        "        means = []\n"
        "        for s in slides:\n"
        "            s.load()\n"
        "            means.append(s.pattern_probs.mean(0))\n"
        "        means = np.stack(means, axis=0)\n"
        "        return {\"ecdf\": [np.sort(means[:, k]) for k in range(means.shape[1])]}\n"
        "    return None\n\n\n"
        "def collate_bags(batch):\n",
    ),
    # ---- Choquet aggregation: memberships in, contributions out --------------
    (
        "        self.proj   = nn.Sequential(\n"
        "            nn.Linear(n_patterns + hidden_dim, hidden_dim),\n"
        "            nn.LayerNorm(hidden_dim), nn.ReLU(inplace=True), nn.Dropout(dropout),\n"
        "        )\n"
        "        self.choquet_scale = nn.Parameter(torch.tensor(10.0))\n\n"
        "    def choquet_integral(self, pattern_probs):\n"
        "        \"\"\"Six contribution terms of the discrete Choquet integral of P.\"\"\"\n"
        "        pattern_vector = pattern_probs.mean(dim=0)\n"
        "        sorted_values, order = torch.sort(pattern_vector)\n"
        "        previous = torch.cat([\n"
        "            torch.zeros(1, device=pattern_probs.device),\n",
        "        # v3: no projection of [cv, z_attn]; the contributions get their own\n"
        "        # linear head in FuzzyChoquetMIL and the embedding branch is exactly B2.\n\n"
        "    def choquet_integral(self, pattern_vector):\n"
        "        \"\"\"Six contribution terms of the discrete Choquet integral of the\n"
        "        bag membership vector (v3: ECDF-calibrated, commensurable).\"\"\"\n"
        "        sorted_values, order = torch.sort(pattern_vector)\n"
        "        previous = torch.cat([\n"
        "            torch.zeros(1, device=pattern_vector.device),\n",
    ),
    (
        "    def forward(self, H, probs):\n"
        "        h      = self.encoder(H)\n"
        "        A      = self.w_attn(torch.tanh(self.V_attn(h)) * torch.sigmoid(self.U_attn(h)))\n"
        "        A      = torch.softmax(A, dim=0)\n"
        "        z_attn = (A * h).sum(dim=0)\n"
        "        cv     = self.choquet_integral(probs) * self.choquet_scale\n"
        "        z      = self.proj(torch.cat([cv, z_attn]))\n"
        "        return z, A.squeeze(1)\n",
        "    def forward(self, H, mu):\n"
        "        h      = self.encoder(H)\n"
        "        A      = self.w_attn(torch.tanh(self.V_attn(h)) * torch.sigmoid(self.U_attn(h)))\n"
        "        A      = torch.softmax(A, dim=0)\n"
        "        z_attn = (A * h).sum(dim=0)\n"
        "        cv     = self.choquet_integral(mu)\n"
        "        return z_attn, cv, A.squeeze(1)\n",
    ),
    (
        "        self.aggregator = FuzzyChoquetAggregation(embed_dim, n_patterns, hidden_dim, attn_dim, dropout)\n"
        "        self.classifier = nn.Linear(hidden_dim, 1)\n",
        "        self.aggregator = FuzzyChoquetAggregation(embed_dim, n_patterns, hidden_dim, attn_dim, dropout)\n"
        "        self.classifier = nn.Linear(hidden_dim, 1)\n"
        "        # v3: linear head on the six Choquet contributions. Initialised to ones,\n"
        "        # not zeros: with w = 0 the gradient reaching the fuzzy measure is exactly\n"
        "        # zero (it only flows through w), so a measure that starts additive could\n"
        "        # never grow the interaction that reads a conjunction. With w = 1 the head\n"
        "        # starts as gain x Choquet(mu); the bias is initialised at -gain/2 so the\n"
        "        # initial pattern logit is centred (the integral of uniform memberships\n"
        "        # under the initial uniform additive measure is about 1/2).\n"
        "        self.choquet_head = nn.Linear(n_patterns, 1, bias=True)\n"
        "        nn.init.ones_(self.choquet_head.weight)\n"
        "        nn.init.constant_(self.choquet_head.bias, -5.0)\n",
    ),
    (
        "        self.interaction_l1 = interaction_l1\n"
        "        self.monotonicity_weight = monotonicity_weight\n",
        "        self.interaction_l1 = interaction_l1\n"
        "        self.monotonicity_weight = monotonicity_weight\n"
        "        # Fixed gain on the contributions (their sum lies in [0,1]) so the head\n"
        "        # can reach logit scale within the early-stopping horizon; v2 used the\n"
        "        # same value as the initial learnable choquet_scale.\n"
        "        self.choquet_gain = 10.0\n\n"
        "    def param_groups(self, lr, weight_decay):\n"
        "        \"\"\"v3: the pattern channel (measure + head) trains at 10x the base lr;\n"
        "        the embedding branch keeps the B2 schedule.\"\"\"\n"
        "        fast = [p for n, p in self.named_parameters()\n"
        "                if n.startswith(\"aggregator.fuzzy_measure\") or n.startswith(\"choquet_head\")]\n"
        "        fast_ids = {id(p) for p in fast}\n"
        "        slow = [p for p in self.parameters() if id(p) not in fast_ids]\n"
        "        return [{\"params\": slow, \"lr\": lr, \"weight_decay\": weight_decay},\n"
        "                {\"params\": fast, \"lr\": 10 * lr, \"weight_decay\": 0.0}]\n",
    ),
    (
        "        H, probs = inputs\n"
        "        z, a     = self.aggregator(H, probs)\n"
        "        logit    = self.classifier(z).squeeze(-1)\n",
        "        H, mu    = inputs\n"
        "        z, cv, a = self.aggregator(H, mu)\n"
        "        logit    = (self.classifier(z).squeeze(-1)\n"
        "                    + self.choquet_head(self.choquet_gain * cv).squeeze(-1))\n",
    ),
    # ---- optimiser honours per-model parameter groups --------------------------
    (
        "    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.abmil_lr, weight_decay=cfg.abmil_wd)\n",
        "    params = (model.param_groups(cfg.abmil_lr, cfg.abmil_wd)\n"
        "              if hasattr(model, \"param_groups\") else model.parameters())\n"
        "    optimizer = torch.optim.AdamW(params, lr=cfg.abmil_lr, weight_decay=cfg.abmil_wd)\n",
    ),
    # ---- loaders carry the statistics ----------------------------------------
    (
        "def _make_loaders(tr_slides, va_slides, tr_labels, va_labels, mode, training=True):\n"
        "    tr_ds = BagDataset(tr_slides, tr_labels, mode, training=True)\n"
        "    va_ds = BagDataset(va_slides, va_labels, mode, training=False)\n",
        "def _make_loaders(tr_slides, va_slides, tr_labels, va_labels, mode, training=True,\n"
        "                  pattern_stats=None):\n"
        "    tr_ds = BagDataset(tr_slides, tr_labels, mode, training=True, pattern_stats=pattern_stats)\n"
        "    va_ds = BagDataset(va_slides, va_labels, mode, training=False, pattern_stats=pattern_stats)\n",
    ),
    (
        "def _eval_loader(slides, labels, mode):\n"
        "    dataset = BagDataset(slides, labels, mode, training=False)\n",
        "def _eval_loader(slides, labels, mode, pattern_stats=None):\n"
        "    dataset = BagDataset(slides, labels, mode, training=False, pattern_stats=pattern_stats)\n",
    ),
    # ---- PI: z-score from the fit slides ---------------------------------------
    (
        "    pos_frac   = fit_labels.mean()\n"
        "    pos_weight = torch.tensor([(1 - pos_frac) / max(pos_frac, 1e-6)])\n"
        "    tr_ld, es_ld = _make_loaders(\n"
        "        fit_slides, es_slides, fit_labels, es_labels, mode\n"
        "    )\n",
        "    pos_frac   = fit_labels.mean()\n"
        "    pos_weight = torch.tensor([(1 - pos_frac) / max(pos_frac, 1e-6)])\n"
        "    stats = pattern_stats_for(mode, fit_slides)\n"
        "    tr_ld, es_ld = _make_loaders(\n"
        "        fit_slides, es_slides, fit_labels, es_labels, mode, pattern_stats=stats\n"
        "    )\n",
    ),
    (
        "    return model, evaluate(\n"
        "        model, _eval_loader(va_slides, va_labels, mode), cfg.device\n"
        "    )\n",
        "    return model, evaluate(\n"
        "        model, _eval_loader(va_slides, va_labels, mode, pattern_stats=stats), cfg.device\n"
        "    )\n",
    ),
    # ---- FC: ECDF memberships from the fit slides ------------------------------
    (
        "    pos_weight = torch.tensor([n_neg / max(n_pos, 1)], dtype=torch.float32)\n"
        "    tr_ld, es_ld = _make_loaders(\n"
        "        fit_slides, es_slides, fit_labels, es_labels, \"choquet\"\n"
        "    )\n",
        "    pos_weight = torch.tensor([n_neg / max(n_pos, 1)], dtype=torch.float32)\n"
        "    stats = pattern_stats_for(\"choquet\", fit_slides)\n"
        "    tr_ld, es_ld = _make_loaders(\n"
        "        fit_slides, es_slides, fit_labels, es_labels, \"choquet\", pattern_stats=stats\n"
        "    )\n",
    ),
    (
        "    best_val = evaluate(\n"
        "        model, _eval_loader(va_slides, va_labels, \"choquet\"), cfg.device\n"
        "    )\n",
        "    best_val = evaluate(\n"
        "        model, _eval_loader(va_slides, va_labels, \"choquet\", pattern_stats=stats), cfg.device\n"
        "    )\n",
    ),
    (
        "    best_val[\"fuzzy_interaction_l1\"] = float(l1.detach().cpu())\n",
        "    best_val[\"fuzzy_interaction_l1\"] = float(l1.detach().cpu())\n"
        "    best_val[\"choquet_head_weights\"] = dict(zip(\n"
        "        PATTERN_NAMES, model.choquet_head.weight.detach().cpu().numpy().ravel().tolist()))\n",
    ),
]


# ---------------------------------------------------------------------------
# Edit set for the DGX runner (the implementation of record, sha256 d3b5c830...):
# tile-level Choquet integral per pattern class with choquet_max_tiles
# subsampling, capacity diagnostics instead of a regularisation loss. Same three
# ingredients. CHOQUET_MODE=bag (default, validated on P1: S read 5/5) takes the
# 2-additive Choquet integral of the ECDF-calibrated bag membership vector;
# CHOQUET_MODE=tile keeps the record integral but feeds it ECDF-calibrated tile
# memberships. The mode is recorded in the method fingerprint.
# ---------------------------------------------------------------------------
_HELPERS = (
    "def _ecdf(sorted_values: np.ndarray, x: float) -> float:\n"
    "    \"\"\"Membership of x in 'high for this cohort': mid-rank empirical CDF.\"\"\"\n"
    "    n = len(sorted_values)\n"
    "    if n == 0:\n"
    "        return float(x)\n"
    "    lo = np.searchsorted(sorted_values, x, side=\"left\")\n"
    "    hi = np.searchsorted(sorted_values, x, side=\"right\")\n"
    "    return float((lo + hi) / (2.0 * n))\n\n\n"
    "def _ecdf_columns(sorted_cols, X: np.ndarray) -> np.ndarray:\n"
    "    \"\"\"Column-wise mid-rank ECDF of a (T, K) array against K sorted references.\"\"\"\n"
    "    out = np.empty_like(X, dtype=np.float32)\n"
    "    for k, ref in enumerate(sorted_cols):\n"
    "        n = max(len(ref), 1)\n"
    "        lo = np.searchsorted(ref, X[:, k], side=\"left\")\n"
    "        hi = np.searchsorted(ref, X[:, k], side=\"right\")\n"
    "        out[:, k] = (lo + hi) / (2.0 * n)\n"
    "    return out\n\n\n"
    "def pattern_stats_for(mode, slides):\n"
    "    \"\"\"v3 fold statistics from the training-fit slides (never from early-stop or test).\"\"\"\n"
    "    if mode == \"concat\":\n"
    "        acc = []\n"
    "        for s in slides:\n"
    "            s.load()\n"
    "            acc.append(s.pattern_probs)\n"
    "        tiles = np.concatenate(acc, axis=0)\n"
    "        return {\"mean\": tiles.mean(0).astype(np.float32),\n"
    "                \"std\": (tiles.std(0) + 1e-6).astype(np.float32)}\n"
    "    if mode == \"choquet\":\n"
    "        if CHOQUET_MODE == \"tile\":\n"
    "            acc = []\n"
    "            for s in slides:\n"
    "                s.load()\n"
    "                acc.append(s.pattern_probs)\n"
    "            tiles = np.concatenate(acc, axis=0)\n"
    "            return {\"ecdf_tile\": [np.sort(tiles[:, k]) for k in range(tiles.shape[1])]}\n"
    "        means = []\n"
    "        for s in slides:\n"
    "            s.load()\n"
    "            means.append(s.pattern_probs.mean(0))\n"
    "        means = np.stack(means, axis=0)\n"
    "        return {\"ecdf\": [np.sort(means[:, k]) for k in range(means.shape[1])]}\n"
    "    return None\n\n\n"
)

EDITS_DGX: list[tuple[str, str]] = [
    (
        "class BagDataset(Dataset):\n"
        "    def __init__(self, slides, labels, feature_mode, max_tiles=4096, training=True):\n"
        "        self.slides       = slides\n"
        "        self.labels       = labels\n"
        "        self.feature_mode = feature_mode\n"
        "        self.max_tiles    = max_tiles\n"
        "        self.training     = training\n",
        "# v3 (derived from the implementation of record by make_runner_v3.py).\n"
        "# Only proposed_abmil_concat and proposed_fuzzy_choquet change: PI z-scores the\n"
        "# six pattern dimensions with training-fit statistics; FC takes the Choquet\n"
        "# integral over ECDF-calibrated memberships and adds its contributions to the\n"
        "# embedding-only logit through a linear head. B0-B3 and the one-hot ablation\n"
        "# are byte-for-byte the v2 conditions.\n"
        "CHOQUET_MODE = os.environ.get(\"CHOQUET_MODE\", \"bag\")   # 'bag' (validated) | 'tile' (record integral)\n"
        "assert CHOQUET_MODE in (\"bag\", \"tile\"), CHOQUET_MODE\n\n\n"
        "class BagDataset(Dataset):\n"
        "    def __init__(self, slides, labels, feature_mode, max_tiles=4096, training=True,\n"
        "                 pattern_stats=None):\n"
        "        self.slides       = slides\n"
        "        self.labels       = labels\n"
        "        self.feature_mode = feature_mode\n"
        "        self.max_tiles    = max_tiles\n"
        "        self.training     = training\n"
        "        # v3: fold-level statistics estimated on the training-fit slides only.\n"
        "        #   concat : {'mean': (6,), 'std': (6,)} tile-level z-score\n"
        "        #   choquet: {'ecdf': [sorted bag means per pattern]} (bag mode) or\n"
        "        #            {'ecdf_tile': [sorted tile probs per pattern]} (tile mode)\n"
        "        self.pattern_stats = pattern_stats\n",
    ),
    (
        "            elif self.feature_mode == \"concat\":\n"
        "                feat = torch.cat([emb, probs], dim=1)\n",
        "            elif self.feature_mode == \"concat\":\n"
        "                if self.pattern_stats is not None:\n"
        "                    mean = torch.as_tensor(self.pattern_stats[\"mean\"], dtype=probs.dtype)\n"
        "                    std  = torch.as_tensor(self.pattern_stats[\"std\"], dtype=probs.dtype)\n"
        "                    probs = (probs - mean) / std\n"
        "                feat = torch.cat([emb, probs], dim=1)\n",
    ),
    (
        "            elif self.feature_mode == \"choquet\":\n"
        "                feat = (emb, probs)\n",
        "            elif self.feature_mode == \"choquet\":\n"
        "                if self.pattern_stats is None:\n"
        "                    x = probs.mean(dim=0) if CHOQUET_MODE == \"bag\" else probs\n"
        "                elif CHOQUET_MODE == \"bag\":\n"
        "                    mu = probs.mean(dim=0)\n"
        "                    x = torch.tensor(\n"
        "                        [_ecdf(self.pattern_stats[\"ecdf\"][k], float(mu[k]))\n"
        "                         for k in range(mu.shape[0])], dtype=probs.dtype)\n"
        "                else:\n"
        "                    x = torch.from_numpy(_ecdf_columns(self.pattern_stats[\"ecdf_tile\"],\n"
        "                                                      probs.numpy()))\n"
        "                feat = (emb, x)\n",
    ),
    (
        "def collate_bags(batch):\n",
        _HELPERS + "def collate_bags(batch):\n",
    ),
    (
        "        self.proj   = nn.Sequential(\n"
        "            nn.Linear(n_patterns + hidden_dim, hidden_dim),\n"
        "            nn.LayerNorm(hidden_dim), nn.ReLU(inplace=True), nn.Dropout(dropout),\n"
        "        )\n"
        "        self.choquet_scale = nn.Parameter(torch.tensor(10.0))\n\n"
        "    def choquet_integral(self, pattern_probs):\n"
        "        \"\"\"Choquet integral over N tiles, computed per pattern class.\n",
        "        # v3: no projection of [cv, z_attn]; the contributions get their own\n"
        "        # linear head in FuzzyChoquetMIL and the embedding branch is exactly B2.\n\n"
        "    def choquet_integral_bag(self, pattern_vector):\n"
        "        \"\"\"v3 bag mode: six contribution terms of the discrete Choquet integral\n"
        "        of the ECDF-calibrated bag membership vector (commensurable criteria).\"\"\"\n"
        "        sorted_values, order = torch.sort(pattern_vector)\n"
        "        previous = torch.cat([\n"
        "            torch.zeros(1, device=pattern_vector.device),\n"
        "            sorted_values[:-1],\n"
        "        ])\n"
        "        deltas = sorted_values - previous\n"
        "        contributions = torch.zeros_like(pattern_vector)\n"
        "        for rank in range(pattern_vector.shape[0]):\n"
        "            subset = torch.zeros_like(pattern_vector)\n"
        "            subset[order[rank:]] = 1.0\n"
        "            contributions[order[rank]] = deltas[rank] * self.fuzzy_measure.measure(subset)\n"
        "        return contributions\n\n"
        "    def choquet_integral(self, pattern_probs):\n"
        "        \"\"\"[record integral; v3 tile mode feeds it ECDF-calibrated tile memberships]\n"
        "        Choquet integral over N tiles, computed per pattern class.\n",
    ),
    (
        "    def forward(self, H, probs):\n"
        "        h      = self.encoder(H)\n"
        "        A      = self.w_attn(torch.tanh(self.V_attn(h)) * torch.sigmoid(self.U_attn(h)))\n"
        "        A      = torch.softmax(A, dim=0)\n"
        "        z_attn = (A * h).sum(dim=0)\n"
        "        cv     = self.choquet_integral(probs) * self.choquet_scale\n"
        "        z      = self.proj(torch.cat([cv, z_attn]))\n"
        "        return z, A.squeeze(1)\n",
        "    def forward(self, H, x):\n"
        "        h      = self.encoder(H)\n"
        "        A      = self.w_attn(torch.tanh(self.V_attn(h)) * torch.sigmoid(self.U_attn(h)))\n"
        "        A      = torch.softmax(A, dim=0)\n"
        "        z_attn = (A * h).sum(dim=0)\n"
        "        cv     = self.choquet_integral_bag(x) if x.dim() == 1 else self.choquet_integral(x)\n"
        "        return z_attn, cv, A.squeeze(1)\n",
    ),
    (
        "        self.classifier = nn.Linear(hidden_dim, 1)\n\n"
        "    def forward(self, inputs, return_attention=False):\n"
        "        H, probs = inputs\n"
        "        z, a     = self.aggregator(H, probs)\n"
        "        logit    = self.classifier(z).squeeze(-1)\n",
        "        self.classifier = nn.Linear(hidden_dim, 1)\n"
        "        # v3: linear head on the six Choquet contributions. Initialised to ones,\n"
        "        # not zeros: with w = 0 the gradient reaching the fuzzy measure is exactly\n"
        "        # zero (it only flows through w), so a measure that starts additive could\n"
        "        # never grow the interaction that reads a conjunction. The bias is set at\n"
        "        # -gain/2 so the initial pattern logit is centred.\n"
        "        self.choquet_head = nn.Linear(n_patterns, 1, bias=True)\n"
        "        nn.init.ones_(self.choquet_head.weight)\n"
        "        nn.init.constant_(self.choquet_head.bias, -5.0)\n"
        "        self.choquet_gain = 10.0\n\n"
        "    def param_groups(self, lr, weight_decay):\n"
        "        \"\"\"v3: the pattern channel (measure + head) trains at 10x the base lr;\n"
        "        the embedding branch keeps the B2 schedule.\"\"\"\n"
        "        fast = [p for n, p in self.named_parameters()\n"
        "                if n.startswith(\"aggregator.fuzzy_measure\") or n.startswith(\"choquet_head\")]\n"
        "        fast_ids = {id(p) for p in fast}\n"
        "        slow = [p for p in self.parameters() if id(p) not in fast_ids]\n"
        "        return [{\"params\": slow, \"lr\": lr, \"weight_decay\": weight_decay},\n"
        "                {\"params\": fast, \"lr\": 10 * lr, \"weight_decay\": 0.0}]\n\n"
        "    def forward(self, inputs, return_attention=False):\n"
        "        H, x     = inputs\n"
        "        z, cv, a = self.aggregator(H, x)\n"
        "        logit    = (self.classifier(z).squeeze(-1)\n"
        "                    + self.choquet_head(self.choquet_gain * cv).squeeze(-1))\n",
    ),
    (
        "    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.abmil_lr, weight_decay=cfg.abmil_wd)\n",
        "    params = (model.param_groups(cfg.abmil_lr, cfg.abmil_wd)\n"
        "              if hasattr(model, \"param_groups\") else model.parameters())\n"
        "    optimizer = torch.optim.AdamW(params, lr=cfg.abmil_lr, weight_decay=cfg.abmil_wd)\n",
    ),
    (
        "def _make_loaders(tr_slides, va_slides, tr_labels, va_labels, mode, training=True):\n"
        "    tr_ds = BagDataset(tr_slides, tr_labels, mode, training=True)\n"
        "    va_ds = BagDataset(va_slides, va_labels, mode, training=False)\n",
        "def _make_loaders(tr_slides, va_slides, tr_labels, va_labels, mode, training=True,\n"
        "                  pattern_stats=None):\n"
        "    tr_ds = BagDataset(tr_slides, tr_labels, mode, training=True, pattern_stats=pattern_stats)\n"
        "    va_ds = BagDataset(va_slides, va_labels, mode, training=False, pattern_stats=pattern_stats)\n",
    ),
    (
        "def _eval_loader(slides, labels, mode):\n"
        "    dataset = BagDataset(slides, labels, mode, training=False)\n",
        "def _eval_loader(slides, labels, mode, pattern_stats=None):\n"
        "    dataset = BagDataset(slides, labels, mode, training=False, pattern_stats=pattern_stats)\n",
    ),
    (
        "    pos_frac   = fit_labels.mean()\n"
        "    pos_weight = torch.tensor([(1 - pos_frac) / max(pos_frac, 1e-6)])\n"
        "    tr_ld, es_ld = _make_loaders(\n"
        "        fit_slides, es_slides, fit_labels, es_labels, mode\n"
        "    )\n",
        "    pos_frac   = fit_labels.mean()\n"
        "    pos_weight = torch.tensor([(1 - pos_frac) / max(pos_frac, 1e-6)])\n"
        "    stats = pattern_stats_for(mode, fit_slides)\n"
        "    tr_ld, es_ld = _make_loaders(\n"
        "        fit_slides, es_slides, fit_labels, es_labels, mode, pattern_stats=stats\n"
        "    )\n",
    ),
    (
        "    return model, evaluate(\n"
        "        model, _eval_loader(va_slides, va_labels, mode), cfg.device\n"
        "    )\n",
        "    return model, evaluate(\n"
        "        model, _eval_loader(va_slides, va_labels, mode, pattern_stats=stats), cfg.device\n"
        "    )\n",
    ),
    (
        "    pos_weight = torch.tensor([n_neg / max(n_pos, 1)], dtype=torch.float32)\n"
        "    tr_ld, es_ld = _make_loaders(\n"
        "        fit_slides, es_slides, fit_labels, es_labels, \"choquet\"\n"
        "    )\n",
        "    pos_weight = torch.tensor([n_neg / max(n_pos, 1)], dtype=torch.float32)\n"
        "    stats = pattern_stats_for(\"choquet\", fit_slides)\n"
        "    tr_ld, es_ld = _make_loaders(\n"
        "        fit_slides, es_slides, fit_labels, es_labels, \"choquet\", pattern_stats=stats\n"
        "    )\n",
    ),
    (
        "    best_val = evaluate(\n"
        "        model, _eval_loader(va_slides, va_labels, \"choquet\"), cfg.device\n"
        "    )\n",
        "    best_val = evaluate(\n"
        "        model, _eval_loader(va_slides, va_labels, \"choquet\", pattern_stats=stats), cfg.device\n"
        "    )\n",
    ),
    (
        "    best_val[\"fuzzy_monotonicity_violation\"] = violation\n",
        "    best_val[\"fuzzy_monotonicity_violation\"] = violation\n"
        "    best_val[\"choquet_mode\"] = CHOQUET_MODE\n"
        "    best_val[\"choquet_head_weights\"] = dict(zip(\n"
        "        PATTERN_NAMES, model.choquet_head.weight.detach().cpu().numpy().ravel().tolist()))\n"
        "    best_val[\"choquet_head_bias\"] = float(model.choquet_head.bias.detach().cpu())\n",
    ),
]

# run_config.json fingerprint (indentation-agnostic): record the v3 variant.
_DGX_REGEX_EDITS = [
    (r'^([ \t]*)"choquet_max_tiles": args\.choquet_max_tiles,\n',
     r'\1"choquet_max_tiles": args.choquet_max_tiles,\n'
     r'\1"choquet_mode": CHOQUET_MODE,\n'
     r'\1"runner_variant": "v3",\n'),
]

# When an anchor fails, show the source lines around these tokens so a single
# round-trip is enough to re-anchor.
_CONTEXT_TOKENS = ["def _make_loaders", "def _eval_loader", "pos_frac", "return model, evaluate",
                   "self.classifier = nn.Linear", "args.choquet_max_tiles"]


def main(src: Path, dst: Path) -> None:
    import re
    text = src.read_text(encoding="utf-8")
    dgx = "choquet_max_tiles" in text
    edits = EDITS_DGX if dgx else EDITS
    variant = "DGX (record)" if dgx else "local (bag-mean v2)"
    failures = []
    for i, (old, new) in enumerate(edits):
        n = text.count(old)
        if n != 1:
            failures.append(f"edit {i}: anchor found {n} times (expected 1):\n{old}")
            continue
        text = text.replace(old, new)
    if dgx:
        for i, (pat, rep) in enumerate(_DGX_REGEX_EDITS):
            text, n = re.subn(pat, rep, text, flags=re.M)
            if n != 1:
                failures.append(f"regex edit {i}: matched {n} times (expected 1): {pat}")
    if failures:
        lines = src.read_text(encoding="utf-8").splitlines()
        ctx = []
        for tok in _CONTEXT_TOKENS:
            for j, ln in enumerate(lines):
                if tok in ln:
                    ctx.append(f"--- {tok} @ {j+1}")
                    ctx.extend(f"{k+1:5d}| {lines[k]}" for k in range(max(0, j-2), min(len(lines), j+8)))
        raise SystemExit("\n\n".join(failures) + "\n\n=== source context ===\n" + "\n".join(ctx))
    dst.write_text(text, encoding="utf-8")
    print(f"wrote {dst} ({len(edits)} edits, source variant: {variant})")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(Path(sys.argv[1]), Path(sys.argv[2]))
