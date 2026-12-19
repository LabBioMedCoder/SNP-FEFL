import argparse
import copy
import json
import random
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression, Ridge, SGDClassifier
from sklearn.metrics import accuracy_score, f1_score, r2_score, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler

import config

warnings.filterwarnings("ignore", category=ConvergenceWarning)


@dataclass
class SNPFEFLConfig:
    seeds: Tuple[int, ...] = (42, 100, 2024, 2025, 2026)
    call_rate_min: float = 0.95
    maf_min: float = 0.01
    var_min: float = 1e-6
    ld_window_kb: int = 500
    ld_r2_thresh: float = 0.20
    king_kinship_thresh: float = 0.0442
    ancestry_mad_thresh: float = 6.0
    n_pcs: int = 10
    top_m: int = 50000
    candidate_m_list: Tuple[int, ...] = (10000, 30000, 50000, 70000, 90000)
    encoder_hidden: Tuple[int, int] = (1024, 512)
    decoder_hidden: Tuple[int, int] = (512, 1024)
    latent_dim: int = 256
    proj_hidden: int = 256
    proj_dim: int = 128
    mask_prob: float = 0.30
    tau: float = 0.20
    lambda_con: float = 0.10
    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 64
    epochs: int = 50
    k_shot: int = 5
    q_query: int = 20
    n_episodes: int = 200
    n_calib_episodes: int = 200
    candidate_k_list: Tuple[int, ...] = (1, 3, 5, 10, 20)
    n_mix: int = 3
    mixup_alpha: float = 0.40
    stability_runs: int = 20
    stability_top_n: int = 100
    stability_delta: float = 0.60
    gscnn_epochs: int = 25
    gcn_epochs: int = 80
    gcl_epochs: int = 40
    knn_k: int = 10
    oof_folds: int = 5
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


def build_demo_config() -> SNPFEFLConfig:
    return SNPFEFLConfig(
        top_m=240,
        candidate_m_list=(80, 160, 240, 320, 400),
        encoder_hidden=(128, 64),
        decoder_hidden=(64, 128),
        latent_dim=64,
        proj_hidden=64,
        proj_dim=32,
        epochs=8,
        batch_size=32,
        k_shot=5,
        q_query=10,
        n_episodes=30,
        n_calib_episodes=40,
        candidate_k_list=(1, 3, 5, 10, 15),
        stability_runs=6,
        stability_top_n=25,
        stability_delta=0.60,
        gscnn_epochs=8,
        gcn_epochs=15,
        gcl_epochs=10,
        oof_folds=3,
    )


def set_random_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_autosome_numbers(chromosomes: Sequence) -> np.ndarray:
    s = pd.Series(chromosomes).astype(str).str.strip().str.upper()
    s = s.str.replace("^CHR", "", regex=True)
    num = pd.to_numeric(s, errors="coerce").fillna(-1).astype(np.int64)
    return num.to_numpy()


def compute_variant_qc_metrics(
    X_raw: np.ndarray,
    chunk_size: int = 16384,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_samples, n_snps = X_raw.shape
    call_rate = np.empty(n_snps, dtype=np.float32)
    maf = np.empty(n_snps, dtype=np.float32)
    variance = np.empty(n_snps, dtype=np.float32)

    for s in range(0, n_snps, chunk_size):
        e = min(s + chunk_size, n_snps)
        xc = np.asarray(X_raw[:, s:e], dtype=np.float32)
        valid = (~np.isnan(xc)) & (xc >= 0.0)
        cnt = valid.sum(axis=0)
        call_rate[s:e] = cnt / max(float(n_samples), 1.0)
        denom = np.maximum(cnt, 1)
        g_sum = np.where(valid, xc, 0.0).sum(axis=0)
        mean_d = g_sum / denom
        af = np.clip(mean_d / 2.0, 0.0, 1.0)
        maf[s:e] = np.minimum(af, 1.0 - af)
        centered_sq = np.where(valid, (xc - mean_d[None, :]) ** 2, 0.0)
        variance[s:e] = centered_sq.sum(axis=0) / denom

    return call_rate, maf, variance


def filter_autosomal_qc_variants(
    X_raw: np.ndarray,
    chromosomes: Sequence,
    call_rate_min: float = 0.95,
    maf_min: float = 0.01,
    var_min: float = 1e-6,
) -> np.ndarray:
    call_rate, maf, variance = compute_variant_qc_metrics(X_raw)
    chrom_int = parse_autosome_numbers(chromosomes)
    is_autosomal = (chrom_int >= 1) & (chrom_int <= 22)
    return (
        is_autosomal
        & (call_rate >= call_rate_min)
        & (maf >= maf_min)
        & (variance >= var_min)
    )


def ld_prune_autosomal_sliding_window(
    X_raw: np.ndarray,
    chromosomes: Sequence,
    positions_bp: Sequence,
    window_kb: int = 500,
    r2_thresh: float = 0.20,
) -> np.ndarray:
    n_samples, n_snps = X_raw.shape
    keep = np.zeros(n_snps, dtype=bool)
    win_bp = int(window_kb) * 1000
    chrom_int = parse_autosome_numbers(chromosomes)
    pos_int = np.asarray(positions_bp, dtype=np.int64)

    for c in range(1, 23):
        idx = np.where(chrom_int == c)[0]
        if len(idx) == 0:
            continue
        order = np.argsort(pos_int[idx], kind="mergesort")
        idx = idx[order]
        c_pos = pos_int[idx]

        xc = np.asarray(X_raw[:, idx], dtype=np.float32).copy()
        miss = np.isnan(xc) | (xc < 0.0)
        if np.any(miss):
            vcnt = np.maximum((~miss).sum(axis=0), 1)
            mu = np.where(miss, 0.0, xc).sum(axis=0) / vcnt
            xc = np.where(miss, mu[None, :], xc)

        xc -= xc.mean(axis=0, keepdims=True)
        norms = np.linalg.norm(xc, axis=0)
        valid_var = norms > 1e-8
        idx = idx[valid_var]
        c_pos = c_pos[valid_var]
        xc = xc[:, valid_var] / norms[valid_var][None, :]

        kept_global: List[int] = []
        active_vecs = np.empty((n_samples, 256), dtype=np.float32)
        active_pos = np.empty(256, dtype=np.int64)
        a_start = 0
        a_end = 0

        for j in range(len(idx)):
            pj = int(c_pos[j])
            vj = xc[:, j]
            while a_start < a_end and (pj - active_pos[a_start]) > win_bp:
                a_start += 1

            is_indep = True
            if a_end > a_start:
                r = vj @ active_vecs[:, a_start:a_end]
                if float(np.max(r * r)) >= r2_thresh:
                    is_indep = False

            if is_indep:
                kept_global.append(int(idx[j]))
                if a_end == active_vecs.shape[1]:
                    cur_len = a_end - a_start
                    if cur_len > active_vecs.shape[1] // 2:
                        new_cap = active_vecs.shape[1] * 2
                        new_vecs = np.empty((n_samples, new_cap), dtype=np.float32)
                        new_pos = np.empty(new_cap, dtype=np.int64)
                        new_vecs[:, :cur_len] = active_vecs[:, a_start:a_end]
                        new_pos[:cur_len] = active_pos[a_start:a_end]
                        active_vecs, active_pos = new_vecs, new_pos
                    else:
                        active_vecs[:, :cur_len] = active_vecs[:, a_start:a_end]
                        active_pos[:cur_len] = active_pos[a_start:a_end]
                    a_start = 0
                    a_end = cur_len
                active_vecs[:, a_end] = vj
                active_pos[a_end] = pj
                a_end += 1

        keep[kept_global] = True
    return keep


def compute_king_robust_kinship(
    X_ld_pruned: np.ndarray,
    chunk_size: int = 25000,
) -> np.ndarray:
    n_samples, n_snps = X_ld_pruned.shape
    n_het = np.zeros(n_samples, dtype=np.float64)
    n_het_shared = np.zeros((n_samples, n_samples), dtype=np.float64)
    n_opp_hom = np.zeros((n_samples, n_samples), dtype=np.float64)

    for s in range(0, n_snps, chunk_size):
        e = min(s + chunk_size, n_snps)
        raw_chunk = np.asarray(X_ld_pruned[:, s:e])
        g = np.rint(np.where(np.isnan(raw_chunk), -1.0, raw_chunk)).astype(np.int8)
        het = (g == 1).astype(np.float32)
        hom0 = (g == 0).astype(np.float32)
        hom2 = (g == 2).astype(np.float32)
        n_het += het.sum(axis=1)
        n_het_shared += het @ het.T
        n_opp_hom += hom0 @ hom2.T + hom2 @ hom0.T

    denom = np.maximum(n_het[:, None] + n_het[None, :], 1.0)
    kinship = ((n_het_shared - 2.0 * n_opp_hom) / denom).astype(np.float32)
    np.fill_diagonal(kinship, 0.5)
    return kinship


def filter_unrelated_king(
    X_ld_pruned: np.ndarray,
    kinship_thresh: float = 0.0442,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, object]]:
    kinship = compute_king_robust_kinship(X_ld_pruned)
    n_samples = kinship.shape[0]
    upper_i, upper_j = np.triu_indices(n_samples, k=1)
    offdiag_vals = kinship[upper_i, upper_j]
    rel_mask = offdiag_vals >= kinship_thresh
    pairs = list(zip(upper_i[rel_mask].tolist(), upper_j[rel_mask].tolist(), offdiag_vals[rel_mask].tolist()))

    excluded = set()
    active_pairs = [(u, v) for (u, v, _) in pairs]
    while active_pairs:
        deg: Dict[int, int] = {}
        for u, v in active_pairs:
            deg[u] = deg.get(u, 0) + 1
            deg[v] = deg.get(v, 0) + 1
        remove_node = max(sorted(deg.keys()), key=lambda k: deg[k])
        excluded.add(remove_node)
        active_pairs = [(u, v) for (u, v) in active_pairs if u != remove_node and v != remove_node]

    unrelated_mask = np.ones(n_samples, dtype=bool)
    if excluded:
        unrelated_mask[list(excluded)] = False

    kin_unrel = kinship[np.ix_(unrelated_mask, unrelated_mask)]
    ui_u, uj_u = np.triu_indices(int(unrelated_mask.sum()), k=1)
    post_max = float(np.max(kin_unrel[ui_u, uj_u])) if len(ui_u) > 0 else 0.0
    pre_max = float(np.max(offdiag_vals)) if len(offdiag_vals) > 0 else 0.0

    diagnostics = {
        "n_raw_samples": int(n_samples),
        "n_pairs_ge_thresh": int(len(pairs)),
        "n_pairs_duplicate_mz": int(np.sum(offdiag_vals >= 0.354)),
        "n_pairs_first_degree": int(np.sum((offdiag_vals >= 0.177) & (offdiag_vals < 0.354))),
        "n_pairs_second_degree": int(np.sum((offdiag_vals >= 0.0884) & (offdiag_vals < 0.177))),
        "n_pairs_third_degree": int(np.sum((offdiag_vals >= kinship_thresh) & (offdiag_vals < 0.0884))),
        "pre_filter_max_phi": pre_max,
        "n_excluded_individuals": int(len(excluded)),
        "n_unrelated_samples": int(unrelated_mask.sum()),
        "post_filter_max_phi": post_max,
    }
    return unrelated_mask, kinship, diagnostics


def compute_genomewide_pca_and_ancestry(
    X_ld_pruned: np.ndarray,
    n_components: int = 20,
    mad_thresh: float = 6.0,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    xf = np.asarray(X_ld_pruned, dtype=np.float32).copy()
    miss = np.isnan(xf) | (xf < 0.0)
    if np.any(miss):
        vcnt = np.maximum((~miss).sum(axis=0), 1)
        mu = np.where(miss, 0.0, xf).sum(axis=0) / vcnt
        xf = np.where(miss, mu[None, :], xf)
    else:
        mu = xf.mean(axis=0)
    sd = xf.std(axis=0)
    sd = np.where(sd < 1e-6, 1.0, sd)
    x_std = (xf - mu[None, :]) / sd[None, :]

    k_eff = min(n_components, x_std.shape[0] - 1, x_std.shape[1])
    pca = PCA(n_components=k_eff, svd_solver="randomized", random_state=seed)
    pcs = pca.fit_transform(x_std).astype(np.float32)
    var_ratio = pca.explained_variance_ratio_.astype(np.float32)

    n_anc_axes = min(4, pcs.shape[1])
    pc4 = pcs[:, :n_anc_axes]
    med = np.median(pc4, axis=0)
    mad = np.median(np.abs(pc4 - med), axis=0) * 1.4826 + 1e-8
    z_dist = np.sqrt(np.sum(((pc4 - med) / mad) ** 2, axis=1)).astype(np.float32)
    is_eur_like = z_dist <= mad_thresh
    return pcs, var_ratio, is_eur_like, z_dist


def stratified_split_60_20_20(
    y: np.ndarray,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    indices = np.arange(len(y))
    tr_idx, temp_idx = train_test_split(
        indices,
        test_size=0.40,
        random_state=seed,
        stratify=y,
    )
    va_idx, te_idx = train_test_split(
        temp_idx,
        test_size=0.50,
        random_state=seed,
        stratify=y[temp_idx],
    )
    return tr_idx, va_idx, te_idx


def impute_with_train_mean(
    X_raw: np.ndarray,
    tr_idx: np.ndarray,
    other_indices: Sequence[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray, List[np.ndarray], np.ndarray]:
    xtr = np.asarray(X_raw[tr_idx], dtype=np.float32).copy()
    miss_tr = np.isnan(xtr) | (xtr < 0.0)
    obs_tr = (~miss_tr).astype(np.float32)
    valid_cnt = np.maximum(obs_tr.sum(axis=0), 1.0)
    means = np.where(miss_tr, 0.0, xtr).sum(axis=0) / valid_cnt
    if np.any(miss_tr):
        xtr[miss_tr] = np.take(means, np.where(miss_tr)[1])

    imputed_others: List[np.ndarray] = []
    for idx in other_indices:
        arr = np.asarray(X_raw[idx], dtype=np.float32).copy()
        miss = np.isnan(arr) | (arr < 0.0)
        if np.any(miss):
            arr[miss] = np.take(means, np.where(miss)[1])
        imputed_others.append(arr)
    return xtr, obs_tr, imputed_others, means


def fit_train_pca_and_project(
    X_pruned_raw: np.ndarray,
    tr_idx: np.ndarray,
    other_indices: Sequence[np.ndarray],
    n_pcs: int = 10,
    device: str = "cpu",
) -> Tuple[np.ndarray, List[np.ndarray]]:
    xtr, _, others, means = impute_with_train_mean(X_pruned_raw, tr_idx, other_indices)
    stds = np.std(xtr, axis=0)
    stds[stds < 1e-6] = 1.0
    xtr_std = (xtr - means) / stds
    others_std = [(arr - means) / stds for arr in others]

    k_eff = min(n_pcs, xtr_std.shape[0] - 1, xtr_std.shape[1])
    with torch.no_grad():
        xtr_t = torch.tensor(xtr_std, dtype=torch.float32, device=device)
        gram = xtr_t @ xtr_t.T
        eigvals, eigvecs = torch.linalg.eigh(gram)
        order = torch.argsort(eigvals, descending=True)[:k_eff]
        sing_vals = torch.sqrt(torch.clamp(eigvals[order], min=1e-8))
        u_mat = eigvecs[:, order]
        loadings = (xtr_t.T @ u_mat) / sing_vals.unsqueeze(0)
        pc_tr = (u_mat * sing_vals.unsqueeze(0)).cpu().numpy()

        pc_others: List[np.ndarray] = []
        for arr_std in others_std:
            arr_t = torch.tensor(arr_std, dtype=torch.float32, device=device)
            pc_others.append((arr_t @ loadings).cpu().numpy())

    pc_scaler = StandardScaler()
    pc_tr_s = pc_scaler.fit_transform(pc_tr).astype(np.float32)
    pc_others_s = [pc_scaler.transform(p).astype(np.float32) for p in pc_others]
    return pc_tr_s, pc_others_s


def fit_nested_pc_residualized_top_m(
    X_source_raw: np.ndarray,
    tr_idx: np.ndarray,
    other_indices: Sequence[np.ndarray],
    pc_tr: np.ndarray,
    pc_others: Sequence[np.ndarray],
    top_m: int = 50000,
    chunk_size: int = 16384,
    device: str = "cpu",
) -> Tuple[np.ndarray, np.ndarray, List[np.ndarray], np.ndarray]:
    n_tr, n_snps = len(tr_idx), X_source_raw.shape[1]
    m_eff = min(top_m, n_snps)
    c_tr_aug = np.column_stack([np.ones(n_tr, dtype=np.float32), pc_tr.astype(np.float32)])
    c_others_aug = [
        np.column_stack([np.ones(len(idx), dtype=np.float32), pc.astype(np.float32)])
        for idx, pc in zip(other_indices, pc_others)
    ]

    with torch.no_grad():
        ctr_t = torch.tensor(c_tr_aug, dtype=torch.float32, device=device)
        cothers_t = [torch.tensor(c, dtype=torch.float32, device=device) for c in c_others_aug]
        pinv_ctr = torch.linalg.pinv(ctr_t)

        res_var = np.empty(n_snps, dtype=np.float32)
        for s in range(0, n_snps, chunk_size):
            e = min(s + chunk_size, n_snps)
            x_chunk = np.asarray(X_source_raw[tr_idx, s:e], dtype=np.float32).copy()
            miss = np.isnan(x_chunk) | (x_chunk < 0.0)
            vcnt = np.maximum((~miss).sum(axis=0), 1)
            mu = np.where(miss, 0.0, x_chunk).sum(axis=0) / vcnt
            if np.any(miss):
                x_chunk[miss] = np.take(mu, np.where(miss)[1])
            xt = torch.tensor(x_chunk, dtype=torch.float32, device=device)
            beta = pinv_ctr @ xt
            r_tr = xt - ctr_t @ beta
            res_var[s:e] = torch.var(r_tr, dim=0, unbiased=False).cpu().numpy()

        selected_idx = np.argsort(-res_var)[:m_eff]
        selected_idx.sort()

        x_sel = X_source_raw[:, selected_idx]
        xtr_imp, obs_tr_sel, others_imp, _ = impute_with_train_mean(x_sel, tr_idx, other_indices)

        xt = torch.tensor(xtr_imp, dtype=torch.float32, device=device)
        beta = pinv_ctr @ xt
        r_tr = xt - ctr_t @ beta
        r_mu = torch.mean(r_tr, dim=0, keepdim=True)
        r_sd = torch.std(r_tr, dim=0, unbiased=False, keepdim=True).clamp(min=1e-6)
        xtr_out = ((r_tr - r_mu) / r_sd).cpu().numpy().astype(np.float32)

        others_out: List[np.ndarray] = []
        for arr_imp, co_t in zip(others_imp, cothers_t):
            xo = torch.tensor(arr_imp, dtype=torch.float32, device=device)
            r_o = xo - co_t @ beta
            others_out.append(((r_o - r_mu) / r_sd).cpu().numpy().astype(np.float32))

    return xtr_out, obs_tr_sel, others_out, selected_idx


def fit_nested_unadjusted_top_m(
    X_source_raw: np.ndarray,
    tr_idx: np.ndarray,
    other_indices: Sequence[np.ndarray],
    top_m: int = 50000,
    chunk_size: int = 16384,
) -> Tuple[np.ndarray, np.ndarray, List[np.ndarray], np.ndarray]:
    n_snps = X_source_raw.shape[1]
    m_eff = min(top_m, n_snps)
    tr_var = np.empty(n_snps, dtype=np.float32)

    for s in range(0, n_snps, chunk_size):
        e = min(s + chunk_size, n_snps)
        x_chunk = np.asarray(X_source_raw[tr_idx, s:e], dtype=np.float32).copy()
        miss = np.isnan(x_chunk) | (x_chunk < 0.0)
        vcnt = np.maximum((~miss).sum(axis=0), 1)
        mu = np.where(miss, 0.0, x_chunk).sum(axis=0) / vcnt
        if np.any(miss):
            x_chunk[miss] = np.take(mu, np.where(miss)[1])
        tr_var[s:e] = np.var(x_chunk, axis=0)

    selected_idx = np.argsort(-tr_var)[:m_eff]
    selected_idx.sort()

    x_sel = X_source_raw[:, selected_idx]
    xtr_imp, obs_tr_sel, others_imp, means = impute_with_train_mean(x_sel, tr_idx, other_indices)
    stds = np.std(xtr_imp, axis=0)
    stds[stds < 1e-6] = 1.0
    xtr_out = ((xtr_imp - means) / stds).astype(np.float32)
    others_out = [((arr - means) / stds).astype(np.float32) for arr in others_imp]
    return xtr_out, obs_tr_sel, others_out, selected_idx


class MLPEncoder(nn.Module):
    def __init__(
        self,
        in_dim: int,
        latent_dim: int = 256,
        hidden_dims: Tuple[int, int] = (1024, 512),
    ) -> None:
        super().__init__()
        h1, h2 = hidden_dims
        self.net = nn.Sequential(
            nn.Linear(in_dim, h1),
            nn.LayerNorm(h1),
            nn.GELU(),
            nn.Linear(h1, h2),
            nn.LayerNorm(h2),
            nn.GELU(),
            nn.Linear(h2, latent_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MLPDecoder(nn.Module):
    def __init__(
        self,
        latent_dim: int,
        out_dim: int,
        hidden_dims: Tuple[int, int] = (512, 1024),
    ) -> None:
        super().__init__()
        h1, h2 = hidden_dims
        self.net = nn.Sequential(
            nn.Linear(latent_dim, h1),
            nn.LayerNorm(h1),
            nn.GELU(),
            nn.Linear(h1, h2),
            nn.LayerNorm(h2),
            nn.GELU(),
            nn.Linear(h2, out_dim),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class ProjectionHead(nn.Module):
    def __init__(
        self,
        in_dim: int = 256,
        hidden_dim: int = 256,
        out_dim: int = 128,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class SNPFEFLSelfSupervisedModule(nn.Module):
    def __init__(
        self,
        in_dim: int,
        latent_dim: int = 256,
        encoder_hidden: Tuple[int, int] = (1024, 512),
        decoder_hidden: Tuple[int, int] = (512, 1024),
        proj_hidden: int = 256,
        proj_dim: int = 128,
    ) -> None:
        super().__init__()
        self.encoder = MLPEncoder(in_dim=in_dim, latent_dim=latent_dim, hidden_dims=encoder_hidden)
        self.decoder = MLPDecoder(latent_dim=latent_dim, out_dim=in_dim, hidden_dims=decoder_hidden)
        self.projector = ProjectionHead(in_dim=latent_dim, hidden_dim=proj_hidden, out_dim=proj_dim)

    def forward_view(self, x_masked: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z = self.encoder(x_masked)
        x_hat = self.decoder(z)
        u = self.projector(z)
        return z, x_hat, u


def masked_mse_loss(
    x_hat: torch.Tensor,
    x_true: torch.Tensor,
    mask_indicator: torch.Tensor,
    observed_indicator: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    eval_mask = mask_indicator if observed_indicator is None else (mask_indicator * observed_indicator)
    sq_err = (x_hat - x_true) ** 2
    return (sq_err * eval_mask).sum() / eval_mask.sum().clamp_min(1.0)


def nt_xent_contrastive_loss(
    u1: torch.Tensor,
    u2: torch.Tensor,
    tau: float = 0.20,
) -> torch.Tensor:
    u1_norm = F.normalize(u1, dim=1)
    u2_norm = F.normalize(u2, dim=1)
    u_all = torch.cat([u1_norm, u2_norm], dim=0)
    sim_matrix = torch.matmul(u_all, u_all.t()) / tau
    batch_n = u1.size(0)
    self_mask = torch.eye(2 * batch_n, device=u_all.device, dtype=torch.bool)
    sim_matrix = sim_matrix.masked_fill(self_mask, float("-inf"))
    pos_sim = torch.cat([torch.diag(sim_matrix, batch_n), torch.diag(sim_matrix, -batch_n)], dim=0)
    return (-pos_sim + torch.logsumexp(sim_matrix, dim=1)).mean()


def pretrain_snp_fefl_encoder(
    X_train: np.ndarray,
    cfg: SNPFEFLConfig,
    seed: int,
    obs_train: Optional[np.ndarray] = None,
    use_mr: bool = True,
    use_cl: bool = True,
) -> MLPEncoder:
    if not use_mr and not use_cl:
        raise ValueError("At least one self-supervised branch (use_mr or use_cl) must be enabled.")

    set_random_seed(seed)
    n_samples, in_dim = X_train.shape
    ssl_model = SNPFEFLSelfSupervisedModule(
        in_dim=in_dim,
        latent_dim=cfg.latent_dim,
        encoder_hidden=cfg.encoder_hidden,
        decoder_hidden=cfg.decoder_hidden,
        proj_hidden=cfg.proj_hidden,
        proj_dim=cfg.proj_dim,
    ).to(cfg.device)

    active_params = list(ssl_model.encoder.parameters())
    if use_mr:
        active_params += list(ssl_model.decoder.parameters())
    if use_cl:
        active_params += list(ssl_model.projector.parameters())

    optimizer = torch.optim.AdamW(active_params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    x_tensor = torch.from_numpy(X_train.astype(np.float32, copy=False)).to(cfg.device)
    obs_tensor = (
        torch.from_numpy(obs_train.astype(np.float32, copy=False)).to(cfg.device)
        if obs_train is not None
        else None
    )

    ssl_model.train()
    for _ in range(cfg.epochs):
        perm = torch.randperm(n_samples, device=cfg.device)
        for start in range(0, n_samples, cfg.batch_size):
            batch_idx = perm[start : start + cfg.batch_size]
            if batch_idx.numel() < 2:
                continue
            xb = x_tensor[batch_idx]
            ob = obs_tensor[batch_idx] if obs_tensor is not None else None

            m1 = (torch.rand_like(xb) < cfg.mask_prob).float()
            m2 = (torch.rand_like(xb) < cfg.mask_prob).float()
            x_tilde_1 = xb * (1.0 - m1)
            x_tilde_2 = xb * (1.0 - m2)

            z1 = ssl_model.encoder(x_tilde_1)
            z2 = ssl_model.encoder(x_tilde_2)

            total_loss = torch.tensor(0.0, device=cfg.device)
            if use_mr:
                x_hat_1 = ssl_model.decoder(z1)
                x_hat_2 = ssl_model.decoder(z2)
                loss_rec = 0.5 * (
                    masked_mse_loss(x_hat_1, xb, m1, ob) + masked_mse_loss(x_hat_2, xb, m2, ob)
                )
                total_loss = total_loss + loss_rec

            if use_cl:
                u1 = ssl_model.projector(z1)
                u2 = ssl_model.projector(z2)
                loss_con = nt_xent_contrastive_loss(u1, u2, tau=cfg.tau)
                weight_con = cfg.lambda_con if use_mr else 1.0
                total_loss = total_loss + weight_con * loss_con

            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()

    frozen_encoder = ssl_model.encoder
    frozen_encoder.eval()
    for param in frozen_encoder.parameters():
        param.requires_grad_(False)
    return frozen_encoder


@torch.no_grad()
def encode_genotypes(
    encoder: MLPEncoder,
    X: np.ndarray,
    batch_size: int = 256,
    device: Optional[str] = None,
) -> np.ndarray:
    encoder.eval()
    target_device = device if device is not None else next(encoder.parameters()).device
    outputs: List[np.ndarray] = []
    for s in range(0, len(X), batch_size):
        xb = torch.from_numpy(X[s : s + batch_size].astype(np.float32, copy=False)).to(target_device)
        outputs.append(encoder(xb).cpu().numpy())
    return np.concatenate(outputs, axis=0)


def compute_protomix_prototypes(
    z_support: np.ndarray,
    y_support: np.ndarray,
    use_mixup: bool = True,
    n_mix: int = 3,
    mixup_alpha: float = 0.40,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    if rng is None:
        rng = np.random.default_rng(42)
    prototypes: List[np.ndarray] = []
    for c in (0, 1):
        zc = z_support[y_support == c]
        k_c = len(zc)
        if k_c == 0:
            raise ValueError(f"Empty support set encountered for class {c}.")
        if use_mixup and k_c >= 2:
            collected = [zc]
            for _ in range(n_mix):
                u_idx = rng.integers(0, k_c, size=k_c)
                v_idx = rng.integers(0, k_c, size=k_c)
                alpha_r = float(rng.beta(mixup_alpha, mixup_alpha))
                z_tilde = alpha_r * zc[u_idx] + (1.0 - alpha_r) * zc[v_idx]
                collected.append(z_tilde)
            proto_c = np.concatenate(collected, axis=0).mean(axis=0)
        else:
            proto_c = zc.mean(axis=0)
        prototypes.append(proto_c)
    return np.stack(prototypes, axis=0)


def prototypical_predict(
    z_support: np.ndarray,
    y_support: np.ndarray,
    z_query: np.ndarray,
    use_mixup: bool = True,
    n_mix: int = 3,
    mixup_alpha: float = 0.40,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    prototypes = compute_protomix_prototypes(
        z_support=z_support,
        y_support=y_support,
        use_mixup=use_mixup,
        n_mix=n_mix,
        mixup_alpha=mixup_alpha,
        rng=rng,
    )
    sq_dists = np.sum((z_query[:, None, :] - prototypes[None, :, :]) ** 2, axis=2)
    neg_dists = -sq_dists
    shifted = neg_dists - np.max(neg_dists, axis=1, keepdims=True)
    exp_logits = np.exp(shifted)
    probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
    y_pred = np.argmin(sq_dists, axis=1).astype(np.int64)
    log_odds = sq_dists[:, 0] - sq_dists[:, 1]
    return probs[:, 1], y_pred, log_odds


def generate_deterministic_episodes(
    y_eval: np.ndarray,
    k_shot: int = 5,
    q_query: int = 20,
    n_episodes: int = 200,
    seed: int = 42,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(seed)
    idx_c0 = np.where(y_eval == 0)[0]
    idx_c1 = np.where(y_eval == 1)[0]
    if len(idx_c0) <= k_shot or len(idx_c1) <= k_shot:
        raise ValueError("Insufficient samples per class for requested k_shot with disjoint queries.")
    q_eff = min(q_query, len(idx_c0) - k_shot, len(idx_c1) - k_shot)

    episodes: List[Tuple[np.ndarray, np.ndarray]] = []
    for _ in range(n_episodes):
        draw0 = rng.choice(idx_c0, size=k_shot + q_eff, replace=False)
        draw1 = rng.choice(idx_c1, size=k_shot + q_eff, replace=False)
        support_idx = np.concatenate([draw0[:k_shot], draw1[:k_shot]])
        query_idx = np.concatenate([draw0[k_shot:], draw1[k_shot:]])
        episodes.append((support_idx, query_idx))
    return episodes


def compute_classification_metrics(
    y_true: np.ndarray,
    prob_pos: np.ndarray,
    y_pred: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    y_true_arr = np.asarray(y_true, dtype=np.int64)
    prob_arr = np.asarray(prob_pos, dtype=np.float64)
    pred_arr = (prob_arr >= 0.5).astype(np.int64) if y_pred is None else np.asarray(y_pred, dtype=np.int64)
    auc = float(roc_auc_score(y_true_arr, prob_arr)) if len(np.unique(y_true_arr)) == 2 else 0.5
    return {
        "ACC": float(accuracy_score(y_true_arr, pred_arr)),
        "AUC": auc,
        "F1": float(f1_score(y_true_arr, pred_arr, pos_label=1, zero_division=0)),
    }


def evaluate_episodic_prototypical(
    Z_eval: np.ndarray,
    y_eval: np.ndarray,
    episodes: Sequence[Tuple[np.ndarray, np.ndarray]],
    use_mixup: bool = True,
    n_mix: int = 3,
    mixup_alpha: float = 0.40,
    permute_support_labels: bool = False,
    seed: int = 42,
) -> Dict[str, float]:
    mix_rng = np.random.default_rng(seed + 10007)
    perm_rng = np.random.default_rng(seed + 20011)
    ep_records: List[Dict[str, float]] = []

    for s_idx, q_idx in episodes:
        y_sup = y_eval[s_idx].copy()
        if permute_support_labels:
            y_sup = perm_rng.permutation(y_sup)
        prob1, y_hat, _ = prototypical_predict(
            z_support=Z_eval[s_idx],
            y_support=y_sup,
            z_query=Z_eval[q_idx],
            use_mixup=use_mixup,
            n_mix=n_mix,
            mixup_alpha=mixup_alpha,
            rng=mix_rng,
        )
        ep_records.append(compute_classification_metrics(y_eval[q_idx], prob1, y_hat))

    return {
        metric: float(np.mean([rec[metric] for rec in ep_records]))
        for metric in ("ACC", "AUC", "F1")
    }


def compute_train_oof_prototypical_log_odds(
    Z_train: np.ndarray,
    y_train: np.ndarray,
    cfg: SNPFEFLConfig,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed + 3001)
    n_train = len(y_train)
    idx_c0 = np.where(y_train == 0)[0]
    idx_c1 = np.where(y_train == 1)[0]
    k_eff = min(cfg.k_shot, len(idx_c0) - 1, len(idx_c1) - 1)
    if k_eff < 1:
        raise ValueError("Training split requires at least 2 samples per class for out-of-support calibration.")

    log_odds_sum = np.zeros(n_train, dtype=np.float64)
    counts = np.zeros(n_train, dtype=np.int64)
    all_idx = np.arange(n_train)

    for _ in range(cfg.n_calib_episodes):
        s0 = rng.choice(idx_c0, size=k_eff, replace=False)
        s1 = rng.choice(idx_c1, size=k_eff, replace=False)
        s_idx = np.concatenate([s0, s1])
        mask_q = np.ones(n_train, dtype=bool)
        mask_q[s_idx] = False
        q_idx = all_idx[mask_q]
        _, _, lo_q = prototypical_predict(
            z_support=Z_train[s_idx],
            y_support=y_train[s_idx],
            z_query=Z_train[q_idx],
            use_mixup=True,
            n_mix=cfg.n_mix,
            mixup_alpha=cfg.mixup_alpha,
            rng=rng,
        )
        log_odds_sum[q_idx] += lo_q
        counts[q_idx] += 1

    unsampled = np.where(counts == 0)[0]
    for idx_i in unsampled:
        pool0 = idx_c0[idx_c0 != idx_i]
        pool1 = idx_c1[idx_c1 != idx_i]
        s0 = rng.choice(pool0, size=min(k_eff, len(pool0)), replace=False)
        s1 = rng.choice(pool1, size=min(k_eff, len(pool1)), replace=False)
        s_idx = np.concatenate([s0, s1])
        _, _, lo_i = prototypical_predict(
            z_support=Z_train[s_idx],
            y_support=y_train[s_idx],
            z_query=Z_train[idx_i : idx_i + 1],
            use_mixup=True,
            n_mix=cfg.n_mix,
            mixup_alpha=cfg.mixup_alpha,
            rng=rng,
        )
        log_odds_sum[idx_i] = float(lo_i[0])
        counts[idx_i] = 1

    return (log_odds_sum / counts).astype(np.float32)


def evaluate_pc_covariate_adjusted_episodic(
    Z_train: np.ndarray,
    y_train: np.ndarray,
    pc_train: np.ndarray,
    Z_test: np.ndarray,
    y_test: np.ndarray,
    pc_test: np.ndarray,
    episodes_test: Sequence[Tuple[np.ndarray, np.ndarray]],
    cfg: SNPFEFLConfig,
    seed: int,
) -> Dict[str, float]:
    log_odds_train = compute_train_oof_prototypical_log_odds(
        Z_train=Z_train,
        y_train=y_train,
        cfg=cfg,
        seed=seed,
    )
    cal_features_train = np.column_stack([log_odds_train, pc_train])
    cal_scaler = StandardScaler()
    cal_train_s = cal_scaler.fit_transform(cal_features_train)
    cal_clf = LogisticRegression(C=1.0, max_iter=1000)
    cal_clf.fit(cal_train_s, y_train)

    mix_rng = np.random.default_rng(seed + 10007)
    ep_records: List[Dict[str, float]] = []
    for s_idx, q_idx in episodes_test:
        _, _, log_odds_q = prototypical_predict(
            z_support=Z_test[s_idx],
            y_support=y_test[s_idx],
            z_query=Z_test[q_idx],
            use_mixup=True,
            n_mix=cfg.n_mix,
            mixup_alpha=cfg.mixup_alpha,
            rng=mix_rng,
        )
        feat_q = cal_scaler.transform(np.column_stack([log_odds_q, pc_test[q_idx]]))
        prob1 = cal_clf.predict_proba(feat_q)[:, 1]
        ep_records.append(compute_classification_metrics(y_test[q_idx], prob1))

    return {
        metric: float(np.mean([rec[metric] for rec in ep_records]))
        for metric in ("ACC", "AUC", "F1")
    }


def probs_to_log_odds(probs: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    p = np.clip(np.asarray(probs, dtype=np.float64), eps, 1.0 - eps)
    return np.log(p / (1.0 - p)).astype(np.float32)


def fit_train_pc_covariate_calibration(
    oof_probs_train: np.ndarray,
    pc_train: np.ndarray,
    y_train: np.ndarray,
    probs_test: np.ndarray,
    pc_test: np.ndarray,
) -> np.ndarray:
    lo_train = probs_to_log_odds(oof_probs_train)
    lo_test = probs_to_log_odds(probs_test)
    feat_train = np.column_stack([lo_train, pc_train])
    feat_test = np.column_stack([lo_test, pc_test])
    scaler = StandardScaler()
    feat_train_s = scaler.fit_transform(feat_train)
    feat_test_s = scaler.transform(feat_test)
    clf = LogisticRegression(C=1.0, max_iter=1000)
    clf.fit(feat_train_s, y_train)
    return clf.predict_proba(feat_test_s)[:, 1]


def run_pc_only_logistic(
    pc_train: np.ndarray,
    y_train: np.ndarray,
    pc_test: np.ndarray,
) -> np.ndarray:
    clf = LogisticRegression(C=1.0, max_iter=1000)
    clf.fit(pc_train, y_train)
    return clf.predict_proba(pc_test)[:, 1]


def run_ld_aware_ct_prs(
    X_qc_auto: np.ndarray,
    chromosomes: Sequence,
    positions_bp: Sequence,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    te_idx: np.ndarray,
    y: np.ndarray,
    pc_tr: np.ndarray,
    pc_va: np.ndarray,
    pc_te: np.ndarray,
    window_kb: int = 500,
    r2_thresh: float = 0.20,
    max_candidates: int = 25000,
    chunk_size: int = 25000,
    device: str = "cpu",
) -> Tuple[np.ndarray, float, int]:
    p_grid = (1e-5, 1e-4, 5e-4, 1e-3, 5e-3, 1e-2, 5e-2, 0.1, 0.5)
    n_tr, n_snps = len(tr_idx), X_qc_auto.shape[1]
    c_aug = np.column_stack([np.ones(n_tr, dtype=np.float32), pc_tr.astype(np.float32)])
    df_res = max(n_tr - c_aug.shape[1] - 1, 1)
    y_tr = y[tr_idx].astype(np.float32)

    with torch.no_grad():
        ct = torch.tensor(c_aug, dtype=torch.float32, device=device)
        pinv_ct = torch.linalg.pinv(ct)
        yt = torch.tensor(y_tr, dtype=torch.float32, device=device)
        y_res = yt - ct @ (pinv_ct @ yt)
        y_ss = torch.sum(y_res * y_res)

        betas = np.zeros(n_snps, dtype=np.float64)
        tvals = np.zeros(n_snps, dtype=np.float64)
        for s in range(0, n_snps, chunk_size):
            e = min(s + chunk_size, n_snps)
            xc = np.asarray(X_qc_auto[tr_idx, s:e], dtype=np.float32).copy()
            miss = np.isnan(xc) | (xc < 0.0)
            vcnt = np.maximum((~miss).sum(axis=0), 1)
            mu = np.where(miss, 0.0, xc).sum(axis=0) / vcnt
            if np.any(miss):
                xc[miss] = np.take(mu, np.where(miss)[1])
            xt = torch.tensor(xc, dtype=torch.float32, device=device)
            x_res = xt - ct @ (pinv_ct @ xt)
            x_ss = torch.sum(x_res * x_res, dim=0)
            xy = torch.sum(x_res * y_res.unsqueeze(1), dim=0)
            valid = x_ss > 1e-6
            b = torch.where(valid, xy / torch.clamp(x_ss, min=1e-6), torch.zeros_like(xy))
            rss = torch.clamp(y_ss - b * xy, min=1e-8)
            se = torch.sqrt((rss / df_res) / torch.clamp(x_ss, min=1e-6))
            tv = torch.where(valid, b / torch.clamp(se, min=1e-8), torch.zeros_like(b))
            betas[s:e] = b.cpu().numpy()
            tvals[s:e] = tv.cpu().numpy()

    pvals = np.clip(2.0 * stats.t.sf(np.abs(tvals), df=df_res), 1e-300, 1.0)
    cand_order = np.argsort(pvals)[: min(max_candidates, n_snps)]
    x_cand = np.asarray(X_qc_auto[tr_idx][:, cand_order], dtype=np.float32).copy()
    miss_c = np.isnan(x_cand) | (x_cand < 0.0)
    vcnt_c = np.maximum((~miss_c).sum(axis=0), 1)
    mu_c = np.where(miss_c, 0.0, x_cand).sum(axis=0) / vcnt_c
    if np.any(miss_c):
        x_cand[miss_c] = np.take(mu_c, np.where(miss_c)[1])
    x_cand -= x_cand.mean(axis=0, keepdims=True)
    norms_c = np.linalg.norm(x_cand, axis=0, keepdims=True)
    norms_c[norms_c < 1e-6] = 1.0
    x_cand /= norms_c

    chrom_int = parse_autosome_numbers(chromosomes)
    pos_int = np.asarray(positions_bp, dtype=np.int64)
    cand_chr = chrom_int[cand_order]
    cand_pos = pos_int[cand_order]
    win_bp = int(window_kb) * 1000

    kept_local: List[int] = []
    chr_to_kept: Dict[int, List[int]] = {}
    for loc_i in range(len(cand_order)):
        c = int(cand_chr[loc_i])
        pos = int(cand_pos[loc_i])
        prev_list = chr_to_kept.get(c, [])
        is_clumped = False
        if prev_list:
            nearby = [j for j in prev_list if abs(pos - int(cand_pos[j])) <= win_bp]
            if nearby:
                r = x_cand[:, nearby].T @ x_cand[:, loc_i]
                if np.any((r * r) >= r2_thresh):
                    is_clumped = True
        if not is_clumped:
            kept_local.append(loc_i)
            chr_to_kept.setdefault(c, []).append(loc_i)

    clumped_idx = cand_order[np.array(kept_local, dtype=np.int64)]
    x_cl = X_qc_auto[:, clumped_idx]
    xtr_cl, _, [xva_cl, xte_cl], _ = impute_with_train_mean(x_cl, tr_idx, [va_idx, te_idx])
    p_cl = pvals[clumped_idx]
    b_cl = betas[clumped_idx].astype(np.float32)

    best_va_auc = -1.0
    best_pt = 0.1
    best_nsnp = 1
    best_prob_te = np.full(len(te_idx), 0.5, dtype=np.float64)

    for pt in p_grid:
        mask = p_cl <= pt
        if not np.any(mask):
            mask = np.zeros_like(p_cl, dtype=bool)
            mask[int(np.argmin(p_cl))] = True
        prs_tr = xtr_cl[:, mask] @ b_cl[mask]
        prs_va = xva_cl[:, mask] @ b_cl[mask]
        prs_te = xte_cl[:, mask] @ b_cl[mask]

        feat_tr = np.column_stack([prs_tr, pc_tr])
        feat_va = np.column_stack([prs_va, pc_va])
        feat_te = np.column_stack([prs_te, pc_te])
        sc = StandardScaler()
        feat_tr_s = sc.fit_transform(feat_tr)
        feat_va_s = sc.transform(feat_va)
        feat_te_s = sc.transform(feat_te)

        clf = LogisticRegression(C=1.0, max_iter=1000)
        clf.fit(feat_tr_s, y[tr_idx])
        pva = clf.predict_proba(feat_va_s)[:, 1]
        va_auc = float(roc_auc_score(y[va_idx], pva)) if len(np.unique(y[va_idx])) == 2 else 0.5
        if va_auc > best_va_auc:
            best_va_auc = va_auc
            best_pt = float(pt)
            best_nsnp = int(np.sum(mask))
            best_prob_te = clf.predict_proba(feat_te_s)[:, 1]

    return best_prob_te, best_pt, best_nsnp


def run_elasticnet_baseline(
    Xtr: np.ndarray,
    y_tr: np.ndarray,
    Xva: np.ndarray,
    y_va: np.ndarray,
    Xte: np.ndarray,
    seed: int,
    compute_oof: bool = False,
    oof_folds: int = 5,
) -> Tuple[np.ndarray, Optional[np.ndarray], Tuple[float, float]]:
    best_auc = -1.0
    best_cfg = (1e-2, 0.15)
    best_clf = None

    for alpha in (1e-3, 1e-2, 1e-1, 1.0):
        for l1_ratio in (0.15, 0.50):
            clf = SGDClassifier(
                loss="log_loss",
                penalty="elasticnet",
                alpha=alpha,
                l1_ratio=l1_ratio,
                max_iter=1000,
                tol=1e-3,
                random_state=seed,
            )
            clf.fit(Xtr, y_tr)
            pva = clf.predict_proba(Xva)[:, 1]
            auc = float(roc_auc_score(y_va, pva)) if len(np.unique(y_va)) == 2 else 0.5
            if auc > best_auc:
                best_auc = auc
                best_cfg = (alpha, l1_ratio)
                best_clf = clf

    prob_te = best_clf.predict_proba(Xte)[:, 1]
    oof_tr = None
    if compute_oof:
        oof_tr = np.zeros(len(y_tr), dtype=np.float64)
        skf = StratifiedKFold(n_splits=oof_folds, shuffle=True, random_state=seed)
        for f_tr, f_va in skf.split(Xtr, y_tr):
            clf_f = SGDClassifier(
                loss="log_loss",
                penalty="elasticnet",
                alpha=best_cfg[0],
                l1_ratio=best_cfg[1],
                max_iter=1000,
                tol=1e-3,
                random_state=seed,
            )
            clf_f.fit(Xtr[f_tr], y_tr[f_tr])
            oof_tr[f_va] = clf_f.predict_proba(Xtr[f_va])[:, 1]
    return prob_te, oof_tr, best_cfg


def run_random_forest_baseline(
    Xtr: np.ndarray,
    y_tr: np.ndarray,
    Xva: np.ndarray,
    y_va: np.ndarray,
    Xte: np.ndarray,
    seed: int,
    compute_oof: bool = False,
    oof_folds: int = 5,
) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[int]]:
    best_auc = -1.0
    best_md: Optional[int] = 6
    best_clf = None

    for md in (6, 12, None):
        clf = RandomForestClassifier(
            n_estimators=300,
            max_depth=md,
            max_features="sqrt",
            min_samples_leaf=3,
            n_jobs=-1,
            random_state=seed,
        )
        clf.fit(Xtr, y_tr)
        pva = clf.predict_proba(Xva)[:, 1]
        auc = float(roc_auc_score(y_va, pva)) if len(np.unique(y_va)) == 2 else 0.5
        if auc > best_auc:
            best_auc = auc
            best_md = md
            best_clf = clf

    prob_te = best_clf.predict_proba(Xte)[:, 1]
    oof_tr = None
    if compute_oof:
        oof_tr = np.zeros(len(y_tr), dtype=np.float64)
        skf = StratifiedKFold(n_splits=oof_folds, shuffle=True, random_state=seed)
        for f_tr, f_va in skf.split(Xtr, y_tr):
            clf_f = RandomForestClassifier(
                n_estimators=300,
                max_depth=best_md,
                max_features="sqrt",
                min_samples_leaf=3,
                n_jobs=-1,
                random_state=seed,
            )
            clf_f.fit(Xtr[f_tr], y_tr[f_tr])
            oof_tr[f_va] = clf_f.predict_proba(Xtr[f_va])[:, 1]
    return prob_te, oof_tr, best_md


class GSCNNModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=15, stride=5, padding=7),
            nn.BatchNorm1d(16),
            nn.GELU(),
            nn.MaxPool1d(4),
            nn.Conv1d(16, 32, kernel_size=9, stride=3, padding=4),
            nn.BatchNorm1d(32),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(32),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(32 * 32, 64),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.conv(x.unsqueeze(1))).squeeze(1)


def _train_gscnn_single(
    Xtr: np.ndarray,
    y_tr: np.ndarray,
    Xva: Optional[np.ndarray],
    y_va: Optional[np.ndarray],
    Xeval: np.ndarray,
    seed: int,
    max_epochs: int,
    device: str,
) -> Tuple[np.ndarray, int]:
    set_random_seed(seed)
    model = GSCNNModel().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    xt = torch.from_numpy(Xtr.astype(np.float32, copy=False)).to(device)
    yt = torch.from_numpy(y_tr.astype(np.float32, copy=False)).to(device)
    xv = torch.from_numpy(Xva.astype(np.float32, copy=False)).to(device) if Xva is not None else None

    best_auc = -1.0
    best_epoch = max_epochs
    best_state = copy.deepcopy(model.state_dict())

    for ep in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(len(Xtr), device=device)
        for s in range(0, len(Xtr), 64):
            b_idx = perm[s : s + 64]
            if b_idx.numel() < 2:
                continue
            xb = xt[b_idx]
            yb = yt[b_idx]
            mask = (torch.rand_like(xb) > 0.10).float()
            logits = model(xb * mask)
            loss = F.binary_cross_entropy_with_logits(logits, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()

        if xv is not None and y_va is not None:
            model.eval()
            with torch.no_grad():
                pva = torch.sigmoid(model(xv)).cpu().numpy()
            auc = float(roc_auc_score(y_va, pva)) if len(np.unique(y_va)) == 2 else 0.5
            if auc > best_auc:
                best_auc = auc
                best_epoch = ep
                best_state = copy.deepcopy(model.state_dict())

    if xv is not None:
        model.load_state_dict(best_state)
    model.eval()
    preds: List[np.ndarray] = []
    with torch.no_grad():
        for s in range(0, len(Xeval), 128):
            xe = torch.from_numpy(Xeval[s : s + 128].astype(np.float32, copy=False)).to(device)
            preds.append(torch.sigmoid(model(xe)).cpu().numpy())
    return np.concatenate(preds, axis=0), best_epoch


def run_gscnn_baseline(
    Xtr: np.ndarray,
    y_tr: np.ndarray,
    Xva: np.ndarray,
    y_va: np.ndarray,
    Xte: np.ndarray,
    seed: int,
    max_epochs: int = 25,
    device: str = "cpu",
    compute_oof: bool = False,
    oof_folds: int = 5,
) -> Tuple[np.ndarray, Optional[np.ndarray], int]:
    prob_te, best_ep = _train_gscnn_single(Xtr, y_tr, Xva, y_va, Xte, seed, max_epochs, device)
    oof_tr = None
    if compute_oof:
        oof_tr = np.zeros(len(y_tr), dtype=np.float64)
        skf = StratifiedKFold(n_splits=oof_folds, shuffle=True, random_state=seed)
        for fold_i, (f_tr, f_va) in enumerate(skf.split(Xtr, y_tr)):
            p_fold, _ = _train_gscnn_single(
                Xtr[f_tr],
                y_tr[f_tr],
                None,
                None,
                Xtr[f_va],
                seed + fold_i + 1,
                best_ep,
                device,
            )
            oof_tr[f_va] = p_fold
    return prob_te, oof_tr, best_ep


def build_sym_knn_adjacency(X_mat: torch.Tensor, k: int = 10) -> torch.Tensor:
    xn = F.normalize(X_mat, p=2, dim=1)
    sim = xn @ xn.t()
    n_nodes = sim.size(0)
    k_eff = min(k + 1, n_nodes)
    vals, idx = torch.topk(sim, k=k_eff, dim=1)
    adj = torch.zeros((n_nodes, n_nodes), device=X_mat.device, dtype=X_mat.dtype)
    adj.scatter_(1, idx, torch.clamp(vals, min=0.0))
    adj = 0.5 * (adj + adj.t()) + torch.eye(n_nodes, device=X_mat.device, dtype=X_mat.dtype)
    deg_inv_sqrt = adj.sum(dim=1).clamp_min(1e-6).pow(-0.5)
    return deg_inv_sqrt[:, None] * adj * deg_inv_sqrt[None, :]


class SymNormalizedGCN(nn.Module):
    def __init__(self, in_dim: int, hid1: int = 256, hid2: int = 64, dropout: float = 0.3) -> None:
        super().__init__()
        self.lin1 = nn.Linear(in_dim, hid1)
        self.norm1 = nn.LayerNorm(hid1)
        self.lin2 = nn.Linear(hid1, hid2)
        self.norm2 = nn.LayerNorm(hid2)
        self.out = nn.Linear(hid2, 1)
        self.dropout = dropout

    def encode(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.norm1(adj @ self.lin1(x)))
        h = F.dropout(h, p=self.dropout, training=self.training)
        h = F.gelu(self.norm2(adj @ self.lin2(h)))
        return h

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        return self.out(self.encode(x, adj)).squeeze(1)


def _train_hamed_gcn_single(
    Xtr: np.ndarray,
    y_tr: np.ndarray,
    Xva: Optional[np.ndarray],
    y_va: Optional[np.ndarray],
    Xeval: np.ndarray,
    seed: int,
    max_epochs: int,
    k: int,
    device: str,
) -> Tuple[np.ndarray, int]:
    set_random_seed(seed)
    n_tr = len(Xtr)
    xt_tr = torch.from_numpy(Xtr.astype(np.float32, copy=False)).to(device)
    yt_tr = torch.from_numpy(y_tr.astype(np.float32, copy=False)).to(device)
    adj_tr = build_sym_knn_adjacency(xt_tr, k=k)

    xt_tr_va = None
    adj_tr_va = None
    if Xva is not None and y_va is not None:
        xt_va = torch.from_numpy(Xva.astype(np.float32, copy=False)).to(device)
        xt_tr_va = torch.cat([xt_tr, xt_va], dim=0)
        adj_tr_va = build_sym_knn_adjacency(xt_tr_va, k=k)

    model = SymNormalizedGCN(in_dim=Xtr.shape[1], hid1=256, hid2=64, dropout=0.3).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    best_auc = -1.0
    best_epoch = max_epochs
    best_state = copy.deepcopy(model.state_dict())

    for ep in range(1, max_epochs + 1):
        model.train()
        logits_tr = model(xt_tr, adj_tr)
        loss = F.binary_cross_entropy_with_logits(logits_tr, yt_tr)
        opt.zero_grad()
        loss.backward()
        opt.step()

        if xt_tr_va is not None and adj_tr_va is not None and y_va is not None:
            model.eval()
            with torch.no_grad():
                logits_va = model(xt_tr_va, adj_tr_va)[n_tr:]
                pva = torch.sigmoid(logits_va).cpu().numpy()
            auc = float(roc_auc_score(y_va, pva)) if len(np.unique(y_va)) == 2 else 0.5
            if auc > best_auc:
                best_auc = auc
                best_epoch = ep
                best_state = copy.deepcopy(model.state_dict())

    if xt_tr_va is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        xt_eval = torch.from_numpy(Xeval.astype(np.float32, copy=False)).to(device)
        xt_comb = torch.cat([xt_tr, xt_eval], dim=0)
        adj_comb = build_sym_knn_adjacency(xt_comb, k=k)
        prob_eval = torch.sigmoid(model(xt_comb, adj_comb)[n_tr:]).cpu().numpy()
    return prob_eval, best_epoch


def run_hamed_gcn_baseline(
    Xtr: np.ndarray,
    y_tr: np.ndarray,
    Xva: np.ndarray,
    y_va: np.ndarray,
    Xte: np.ndarray,
    seed: int,
    max_epochs: int = 80,
    k: int = 10,
    device: str = "cpu",
    compute_oof: bool = False,
    oof_folds: int = 5,
) -> Tuple[np.ndarray, Optional[np.ndarray], int]:
    prob_te, best_ep = _train_hamed_gcn_single(Xtr, y_tr, Xva, y_va, Xte, seed, max_epochs, k, device)
    oof_tr = None
    if compute_oof:
        oof_tr = np.zeros(len(y_tr), dtype=np.float64)
        skf = StratifiedKFold(n_splits=oof_folds, shuffle=True, random_state=seed)
        for fold_i, (f_tr, f_va) in enumerate(skf.split(Xtr, y_tr)):
            p_fold, _ = _train_hamed_gcn_single(
                Xtr[f_tr],
                y_tr[f_tr],
                None,
                None,
                Xtr[f_va],
                seed + fold_i + 1,
                best_ep,
                k,
                device,
            )
            oof_tr[f_va] = p_fold
    return prob_te, oof_tr, best_ep


def pretrain_genograph_gcl_encoder(
    Xtr: np.ndarray,
    seed: int,
    pretrain_epochs: int = 40,
    k: int = 10,
    tau: float = 0.20,
    device: str = "cpu",
) -> SymNormalizedGCN:
    set_random_seed(seed)
    n_tr, in_dim = Xtr.shape
    xt_tr = torch.from_numpy(Xtr.astype(np.float32, copy=False)).to(device)
    adj_tr = build_sym_knn_adjacency(xt_tr, k=k)

    gcn = SymNormalizedGCN(in_dim=in_dim, hid1=256, hid2=64, dropout=0.2).to(device)
    proj = ProjectionHead(in_dim=64, hidden_dim=64, out_dim=64).to(device)
    opt = torch.optim.AdamW(list(gcn.parameters()) + list(proj.parameters()), lr=1e-3, weight_decay=1e-3)

    for _ in range(pretrain_epochs):
        gcn.train()
        proj.train()
        x1 = xt_tr * (torch.rand_like(xt_tr) >= 0.20).float()
        x2 = xt_tr * (torch.rand_like(xt_tr) >= 0.20).float()
        h1 = gcn.encode(x1, adj_tr)
        h2 = gcn.encode(x2, adj_tr)
        sub = torch.randperm(n_tr, device=device)[: min(128, n_tr)]
        loss = nt_xent_contrastive_loss(proj(h1[sub]), proj(h2[sub]), tau=tau)
        opt.zero_grad()
        loss.backward()
        opt.step()

    gcn.eval()
    for p in gcn.parameters():
        p.requires_grad_(False)
    return gcn


@torch.no_grad()
def encode_genograph_inductive(
    gcn: SymNormalizedGCN,
    X_ref_train: np.ndarray,
    X_target: Optional[np.ndarray] = None,
    k: int = 10,
    device: str = "cpu",
) -> np.ndarray:
    gcn.eval()
    xt_ref = torch.from_numpy(X_ref_train.astype(np.float32, copy=False)).to(device)
    if X_target is None:
        adj_ref = build_sym_knn_adjacency(xt_ref, k=k)
        return gcn.encode(xt_ref, adj_ref).cpu().numpy()
    xt_tgt = torch.from_numpy(X_target.astype(np.float32, copy=False)).to(device)
    xt_comb = torch.cat([xt_ref, xt_tgt], dim=0)
    adj_comb = build_sym_knn_adjacency(xt_comb, k=k)
    return gcn.encode(xt_comb, adj_comb)[len(X_ref_train) :].cpu().numpy()


def run_genograph_gcl_baseline(
    Xtr: np.ndarray,
    y_tr: np.ndarray,
    Xva: np.ndarray,
    y_va: np.ndarray,
    Xte: np.ndarray,
    seed: int,
    pretrain_epochs: int = 40,
    k: int = 10,
    tau: float = 0.20,
    device: str = "cpu",
    compute_oof: bool = False,
    oof_folds: int = 5,
) -> Tuple[np.ndarray, Optional[np.ndarray], float, SymNormalizedGCN]:
    gcn = pretrain_genograph_gcl_encoder(
        Xtr=Xtr,
        seed=seed,
        pretrain_epochs=pretrain_epochs,
        k=k,
        tau=tau,
        device=device,
    )
    h_tr = encode_genograph_inductive(gcn, Xtr, None, k=k, device=device)
    h_va = encode_genograph_inductive(gcn, Xtr, Xva, k=k, device=device)
    h_te = encode_genograph_inductive(gcn, Xtr, Xte, k=k, device=device)

    sc = StandardScaler()
    h_tr_s = sc.fit_transform(h_tr)
    h_va_s = sc.transform(h_va)
    h_te_s = sc.transform(h_te)

    best_auc = -1.0
    best_c = 1.0
    for c_val in (0.01, 0.1, 1.0, 10.0):
        clf = LogisticRegression(C=c_val, max_iter=1000)
        clf.fit(h_tr_s, y_tr)
        pva = clf.predict_proba(h_va_s)[:, 1]
        auc = float(roc_auc_score(y_va, pva)) if len(np.unique(y_va)) == 2 else 0.5
        if auc > best_auc:
            best_auc = auc
            best_c = c_val

    clf_best = LogisticRegression(C=best_c, max_iter=1000)
    clf_best.fit(h_tr_s, y_tr)
    prob_te = clf_best.predict_proba(h_te_s)[:, 1]

    oof_tr = None
    if compute_oof:
        oof_tr = np.zeros(len(y_tr), dtype=np.float64)
        skf = StratifiedKFold(n_splits=oof_folds, shuffle=True, random_state=seed)
        for f_tr, f_va in skf.split(h_tr_s, y_tr):
            clf_f = LogisticRegression(C=best_c, max_iter=1000)
            clf_f.fit(h_tr_s[f_tr], y_tr[f_tr])
            oof_tr[f_va] = clf_f.predict_proba(h_tr_s[f_va])[:, 1]
    return prob_te, oof_tr, best_c, gcn


def evaluate_matched_label_budget_episodic(
    Xte_adj: np.ndarray,
    yte: np.ndarray,
    Zte_fefl: np.ndarray,
    Hte_gcl: np.ndarray,
    episodes_test: Sequence[Tuple[np.ndarray, np.ndarray]],
    cfg: SNPFEFLConfig,
    seed: int,
    en_cfg: Tuple[float, float] = (1e-2, 0.15),
    rf_md: Optional[int] = 6,
    gcl_c: float = 1.0,
) -> Dict[str, Dict[str, float]]:
    records: Dict[str, List[Dict[str, float]]] = {
        "Random Forest": [],
        "ElasticNet Logistic": [],
        "GSCNN": [],
        "Hamed et al. (GCN-Adapted)": [],
        "GenoGraph (GCL-Adapted)": [],
        "SNP-FEFL (Ours)": [],
    }
    mix_rng = np.random.default_rng(seed + 10007)

    for ep_i, (s_idx, q_idx) in enumerate(episodes_test):
        xs, ys = Xte_adj[s_idx], yte[s_idx]
        xq, yq = Xte_adj[q_idx], yte[q_idx]
        ep_seed = seed * 1000 + ep_i

        rf = RandomForestClassifier(
            n_estimators=300,
            max_depth=rf_md,
            max_features="sqrt",
            min_samples_leaf=2,
            n_jobs=-1,
            random_state=ep_seed,
        )
        rf.fit(xs, ys)
        records["Random Forest"].append(compute_classification_metrics(yq, rf.predict_proba(xq)[:, 1]))

        en = SGDClassifier(
            loss="log_loss",
            penalty="elasticnet",
            alpha=en_cfg[0],
            l1_ratio=en_cfg[1],
            max_iter=200,
            tol=1e-3,
            random_state=ep_seed,
        )
        en.fit(xs, ys)
        records["ElasticNet Logistic"].append(compute_classification_metrics(yq, en.predict_proba(xq)[:, 1]))

        p_cnn, _ = _train_gscnn_single(
            xs,
            ys,
            None,
            None,
            xq,
            ep_seed,
            min(15, cfg.gscnn_epochs),
            cfg.device,
        )
        records["GSCNN"].append(compute_classification_metrics(yq, p_cnn))

        p_gcn, _ = _train_hamed_gcn_single(
            xs,
            ys,
            None,
            None,
            xq,
            ep_seed,
            min(25, cfg.gcn_epochs),
            min(cfg.knn_k, len(xs) - 1),
            cfg.device,
        )
        records["Hamed et al. (GCN-Adapted)"].append(compute_classification_metrics(yq, p_gcn))

        sc_h = StandardScaler()
        hs_s = sc_h.fit_transform(Hte_gcl[s_idx])
        hq_s = sc_h.transform(Hte_gcl[q_idx])
        clf_gcl = LogisticRegression(C=gcl_c, max_iter=1000)
        clf_gcl.fit(hs_s, ys)
        records["GenoGraph (GCL-Adapted)"].append(
            compute_classification_metrics(yq, clf_gcl.predict_proba(hq_s)[:, 1])
        )

        p_fefl, y_hat_fefl, _ = prototypical_predict(
            z_support=Zte_fefl[s_idx],
            y_support=ys,
            z_query=Zte_fefl[q_idx],
            use_mixup=True,
            n_mix=cfg.n_mix,
            mixup_alpha=cfg.mixup_alpha,
            rng=mix_rng,
        )
        records["SNP-FEFL (Ours)"].append(compute_classification_metrics(yq, p_fefl, y_hat_fefl))

    return {
        method: {m: float(np.mean([r[m] for r in rows])) for m in ("ACC", "AUC", "F1")}
        for method, rows in records.items()
    }


def summarize_across_seeds(records: Sequence[Dict[str, float]]) -> Dict[str, float]:
    n = len(records)
    summary: Dict[str, float] = {}
    for metric in ("ACC", "AUC", "F1"):
        vals = np.array([r[metric] for r in records], dtype=np.float64)
        mean_val = float(np.mean(vals))
        sd_val = float(np.std(vals, ddof=1)) if n > 1 else 0.0
        half_ci = float(stats.t.ppf(0.975, df=n - 1) * sd_val / np.sqrt(n)) if n > 1 else 0.0
        summary[f"{metric}_mean"] = mean_val
        summary[f"{metric}_sd"] = sd_val
        summary[f"{metric}_ci95_low"] = mean_val - half_ci
        summary[f"{metric}_ci95_high"] = mean_val + half_ci
    return summary


def probe_latent_pc_r2(
    Z: np.ndarray,
    pcs: np.ndarray,
    n_splits: int = 5,
    seed: int = 42,
) -> Dict[str, float]:
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    out: Dict[str, float] = {}
    for pc_i in range(min(2, pcs.shape[1])):
        y_pc = pcs[:, pc_i]
        preds = np.zeros_like(y_pc, dtype=np.float64)
        for tr, te in kf.split(Z):
            sc = StandardScaler()
            z_tr = sc.fit_transform(Z[tr])
            z_te = sc.transform(Z[te])
            reg = Ridge(alpha=10.0)
            reg.fit(z_tr, y_pc[tr])
            preds[te] = reg.predict(z_te)
        out[f"PC{pc_i + 1}_R2"] = float(r2_score(y_pc, preds))
    return out


def select_m_and_k_on_validation(
    X_ld_pruned: np.ndarray,
    y: np.ndarray,
    cfg: SNPFEFLConfig,
) -> Tuple[int, int, pd.DataFrame]:
    val_rows: List[Dict[str, float]] = []
    available_m = [m for m in cfg.candidate_m_list if m <= X_ld_pruned.shape[1]]
    if not available_m:
        available_m = [X_ld_pruned.shape[1]]

    for m_cand in available_m:
        for seed in cfg.seeds:
            tr_idx, va_idx, _ = stratified_split_60_20_20(y, seed)
            pc_tr, [pc_va] = fit_train_pca_and_project(
                X_ld_pruned, tr_idx, [va_idx], n_pcs=cfg.n_pcs, device=cfg.device
            )
            xtr, obs_tr, [xva], _ = fit_nested_pc_residualized_top_m(
                X_ld_pruned, tr_idx, [va_idx], pc_tr, [pc_va], top_m=m_cand, device=cfg.device
            )
            encoder = pretrain_snp_fefl_encoder(xtr, cfg, seed=seed, obs_train=obs_tr, use_mr=True, use_cl=True)
            zva = encode_genotypes(encoder, xva, device=cfg.device)
            for k_cand in cfg.candidate_k_list:
                if np.min(np.bincount(y[va_idx])) <= k_cand:
                    continue
                ep_va = generate_deterministic_episodes(
                    y[va_idx], k_shot=k_cand, q_query=cfg.q_query, n_episodes=cfg.n_episodes, seed=seed
                )
                metrics_va = evaluate_episodic_prototypical(
                    zva, y[va_idx], ep_va, use_mixup=True, n_mix=cfg.n_mix, mixup_alpha=cfg.mixup_alpha, seed=seed
                )
                val_rows.append({"Top_M": m_cand, "K_shot": k_cand, "Seed": seed, **metrics_va})

    df_val = pd.DataFrame(val_rows)
    grouped = df_val.groupby(["Top_M", "K_shot"], as_index=False)["AUC"].mean()
    k5_sub = grouped[grouped["K_shot"] == cfg.k_shot]
    if not k5_sub.empty:
        best_m = int(k5_sub.sort_values("AUC", ascending=False).iloc[0]["Top_M"])
    else:
        best_m = int(grouped.sort_values("AUC", ascending=False).iloc[0]["Top_M"])
    m_sub = grouped[grouped["Top_M"] == best_m].sort_values("K_shot")
    best_k = (
        cfg.k_shot
        if cfg.k_shot in m_sub["K_shot"].values
        else int(m_sub.sort_values("AUC", ascending=False).iloc[0]["K_shot"])
    )
    return best_m, best_k, df_val


def compute_gradient_x_input_importance(
    encoder: MLPEncoder,
    X_support: np.ndarray,
    y_support: np.ndarray,
    X_eval: np.ndarray,
    use_mixup: bool = True,
    n_mix: int = 3,
    mixup_alpha: float = 0.40,
    batch_size: int = 64,
    seed: int = 42,
) -> np.ndarray:
    encoder.eval()
    target_device = next(encoder.parameters()).device
    z_sup = encode_genotypes(encoder, X_support, device=str(target_device))
    protos = compute_protomix_prototypes(
        z_support=z_sup,
        y_support=y_support,
        use_mixup=use_mixup,
        n_mix=n_mix,
        mixup_alpha=mixup_alpha,
        rng=np.random.default_rng(seed),
    )
    p0 = torch.from_numpy(protos[0].astype(np.float32)).to(target_device)
    p1 = torch.from_numpy(protos[1].astype(np.float32)).to(target_device)

    importance_accum = np.zeros(X_eval.shape[1], dtype=np.float64)
    for s in range(0, len(X_eval), batch_size):
        xb = torch.from_numpy(X_eval[s : s + batch_size].astype(np.float32, copy=True)).to(target_device)
        xb.requires_grad_(True)
        z = encoder(xb)
        d0 = torch.sum((z - p0.unsqueeze(0)) ** 2, dim=1)
        d1 = torch.sum((z - p1.unsqueeze(0)) ** 2, dim=1)
        f_logit = d0 - d1
        f_logit.sum().backward()
        grad_x_in = torch.abs(xb * xb.grad).detach().cpu().numpy()
        importance_accum += grad_x_in.sum(axis=0)

    return (importance_accum / float(len(X_eval))).astype(np.float64)


def run_stability_selection(
    X_ld_pruned: np.ndarray,
    y: np.ndarray,
    snp_ids: Sequence[str],
    cfg: SNPFEFLConfig,
    chromosomes: Optional[Sequence] = None,
) -> pd.DataFrame:
    n_samples, n_total_snps = X_ld_pruned.shape
    snp_ids_arr = np.asarray(snp_ids, dtype=str)
    chrom_arr = (
        parse_autosome_numbers(chromosomes)
        if chromosomes is not None
        else np.zeros(n_total_snps, dtype=np.int64)
    )
    selection_counts = np.zeros(n_total_snps, dtype=np.int64)
    panel_appearances = np.zeros(n_total_snps, dtype=np.int64)
    run_importances = np.zeros((cfg.stability_runs, n_total_snps), dtype=np.float64)

    for b in range(cfg.stability_runs):
        run_seed = 1000 + b
        tr_idx, eval_idx = train_test_split(
            np.arange(n_samples),
            test_size=0.20,
            random_state=run_seed,
            stratify=y,
        )
        pc_tr, [pc_eval] = fit_train_pca_and_project(
            X_ld_pruned, tr_idx, [eval_idx], n_pcs=cfg.n_pcs, device=cfg.device
        )
        xtr, obs_tr, [xeval], sel_idx = fit_nested_pc_residualized_top_m(
            X_ld_pruned,
            tr_idx,
            [eval_idx],
            pc_tr,
            [pc_eval],
            top_m=cfg.top_m,
            device=cfg.device,
        )
        encoder = pretrain_snp_fefl_encoder(
            xtr,
            cfg,
            seed=run_seed,
            obs_train=obs_tr,
            use_mr=True,
            use_cl=True,
        )
        imp_local = compute_gradient_x_input_importance(
            encoder=encoder,
            X_support=xtr,
            y_support=y[tr_idx],
            X_eval=xeval,
            use_mixup=True,
            n_mix=cfg.n_mix,
            mixup_alpha=cfg.mixup_alpha,
            batch_size=cfg.batch_size,
            seed=run_seed,
        )
        panel_appearances[sel_idx] += 1
        run_importances[b, sel_idx] = imp_local
        top_n_eff = min(cfg.stability_top_n, len(imp_local))
        top_local = np.argsort(-imp_local)[:top_n_eff]
        selection_counts[sel_idx[top_local]] += 1

    stability_scores = selection_counts / float(cfg.stability_runs)
    mean_importance = run_importances.mean(axis=0)
    sd_importance = run_importances.std(axis=0, ddof=1) if cfg.stability_runs > 1 else np.zeros(n_total_snps)

    df_stab = pd.DataFrame(
        {
            "SNP": snp_ids_arr,
            "Chr": chrom_arr,
            "Selection_Count": selection_counts,
            "Panel_Appearances": panel_appearances,
            "Stability": stability_scores,
            "Mean_Importance": mean_importance,
            "SD_Importance": sd_importance,
            "Ij_x1e3_Mean": mean_importance * 1e3,
            "Ij_x1e3_SD": sd_importance * 1e3,
            "Stable_Selected": stability_scores >= cfg.stability_delta,
        }
    ).sort_values(["Stability", "Mean_Importance"], ascending=[False, False]).reset_index(drop=True)
    df_stab["Rank"] = np.arange(1, len(df_stab) + 1)
    return df_stab


def run_full_manuscript_experiments(
    X_raw: np.ndarray,
    y_raw: np.ndarray,
    snp_ids: Sequence[str],
    chromosomes: Sequence,
    positions_bp: Sequence,
    cfg: SNPFEFLConfig,
    skip_qc: bool = False,
    precomputed_ld_mask: Optional[np.ndarray] = None,
    precomputed_unrelated_mask: Optional[np.ndarray] = None,
    run_attribution: bool = True,
) -> Dict[str, pd.DataFrame]:
    if skip_qc:
        x_qc_auto = X_raw
        snp_qc_auto = np.asarray(snp_ids, dtype=str)
        chr_qc = parse_autosome_numbers(chromosomes)
        pos_qc = np.asarray(positions_bp, dtype=np.int64)
    else:
        qc_mask = filter_autosomal_qc_variants(
            X_raw,
            chromosomes=chromosomes,
            call_rate_min=cfg.call_rate_min,
            maf_min=cfg.maf_min,
            var_min=cfg.var_min,
        )
        x_qc_auto = X_raw[:, qc_mask]
        snp_qc_auto = np.asarray(snp_ids, dtype=str)[qc_mask]
        chr_qc = parse_autosome_numbers(chromosomes)[qc_mask]
        pos_qc = np.asarray(positions_bp, dtype=np.int64)[qc_mask]

    if precomputed_ld_mask is not None and len(precomputed_ld_mask) == x_qc_auto.shape[1]:
        ld_mask = np.asarray(precomputed_ld_mask, dtype=bool)
    else:
        ld_mask = ld_prune_autosomal_sliding_window(
            x_qc_auto,
            chromosomes=chr_qc,
            positions_bp=pos_qc,
            window_kb=cfg.ld_window_kb,
            r2_thresh=cfg.ld_r2_thresh,
        )
    x_ld = x_qc_auto[:, ld_mask]
    snp_ld = snp_qc_auto[ld_mask]
    chr_ld = chr_qc[ld_mask]

    if precomputed_unrelated_mask is not None and len(precomputed_unrelated_mask) == len(y_raw):
        unrel_mask = np.asarray(precomputed_unrelated_mask, dtype=bool)
    else:
        unrel_mask, _, _ = filter_unrelated_king(x_ld, kinship_thresh=cfg.king_kinship_thresh)

    x_qc_u = x_qc_auto[unrel_mask]
    x_ld_u = x_ld[unrel_mask]
    y_u = np.asarray(y_raw, dtype=np.int64)[unrel_mask]

    table3_seed_rows: List[Dict[str, object]] = []
    ablation_seed_rows: List[Dict[str, object]] = []
    kshot_seed_rows: List[Dict[str, object]] = []
    topm_seed_rows: List[Dict[str, object]] = []
    budget_seed_rows: List[Dict[str, object]] = []
    audit_seed_rows: List[Dict[str, object]] = []

    for seed in cfg.seeds:
        tr_idx, va_idx, te_idx = stratified_split_60_20_20(y_u, seed)
        y_tr, y_va, y_te = y_u[tr_idx], y_u[va_idx], y_u[te_idx]

        pc_tr, [pc_va, pc_te] = fit_train_pca_and_project(
            x_ld_u, tr_idx, [va_idx, te_idx], n_pcs=cfg.n_pcs, device=cfg.device
        )

        pc_prob_te = run_pc_only_logistic(pc_tr, y_tr, pc_te)
        table3_seed_rows.append(
            {
                "Regime": "Covariate-Only Null",
                "Method": "PC-Only Logistic (Top-10 PCs)",
                "Seed": seed,
                **compute_classification_metrics(y_te, pc_prob_te),
            }
        )

        ep_te_primary = generate_deterministic_episodes(
            y_te, k_shot=cfg.k_shot, q_query=cfg.q_query, n_episodes=cfg.n_episodes, seed=seed
        )

        xtr_unadj, obs_tr_unadj, [xva_unadj, xte_unadj], _ = fit_nested_unadjusted_top_m(
            x_qc_u, tr_idx, [va_idx, te_idx], top_m=cfg.top_m
        )

        pte_rf_u, oof_rf_u, _ = run_random_forest_baseline(
            xtr_unadj, y_tr, xva_unadj, y_va, xte_unadj, seed, compute_oof=True, oof_folds=cfg.oof_folds
        )
        pte_en_u, oof_en_u, _ = run_elasticnet_baseline(
            xtr_unadj, y_tr, xva_unadj, y_va, xte_unadj, seed, compute_oof=True, oof_folds=cfg.oof_folds
        )
        pte_cnn_u, oof_cnn_u, _ = run_gscnn_baseline(
            xtr_unadj,
            y_tr,
            xva_unadj,
            y_va,
            xte_unadj,
            seed,
            max_epochs=cfg.gscnn_epochs,
            device=cfg.device,
            compute_oof=True,
            oof_folds=cfg.oof_folds,
        )
        pte_gcl_u, oof_gcl_u, _, _ = run_genograph_gcl_baseline(
            xtr_unadj,
            y_tr,
            xva_unadj,
            y_va,
            xte_unadj,
            seed,
            pretrain_epochs=cfg.gcl_epochs,
            k=cfg.knn_k,
            tau=cfg.tau,
            device=cfg.device,
            compute_oof=True,
            oof_folds=cfg.oof_folds,
        )
        pte_gcn_u, oof_gcn_u, _ = run_hamed_gcn_baseline(
            xtr_unadj,
            y_tr,
            xva_unadj,
            y_va,
            xte_unadj,
            seed,
            max_epochs=cfg.gcn_epochs,
            k=cfg.knn_k,
            device=cfg.device,
            compute_oof=True,
            oof_folds=cfg.oof_folds,
        )

        enc_unadj = pretrain_snp_fefl_encoder(
            xtr_unadj, cfg, seed=seed, obs_train=obs_tr_unadj, use_mr=True, use_cl=True
        )
        ztr_unadj = encode_genotypes(enc_unadj, xtr_unadj, device=cfg.device)
        zte_unadj = encode_genotypes(enc_unadj, xte_unadj, device=cfg.device)

        m_fefl_unadj = evaluate_episodic_prototypical(
            zte_unadj, y_te, ep_te_primary, use_mixup=True, n_mix=cfg.n_mix, mixup_alpha=cfg.mixup_alpha, seed=seed
        )

        for method_name, pte_val in [
            ("Random Forest", pte_rf_u),
            ("ElasticNet Logistic", pte_en_u),
            ("GSCNN", pte_cnn_u),
            ("GenoGraph (GCL-Adapted)", pte_gcl_u),
            ("Hamed et al. (GCN-Adapted)", pte_gcn_u),
        ]:
            table3_seed_rows.append(
                {
                    "Regime": "Unadjusted Top-50k",
                    "Method": method_name,
                    "Seed": seed,
                    **compute_classification_metrics(y_te, pte_val),
                }
            )
        table3_seed_rows.append(
            {
                "Regime": "Unadjusted Top-50k",
                "Method": "SNP-FEFL (K = 5, Full)",
                "Seed": seed,
                **m_fefl_unadj,
            }
        )

        for method_name, oof_tr_val, pte_val in [
            ("Random Forest (+ PC Cov)", oof_rf_u, pte_rf_u),
            ("ElasticNet Logistic (+ PC Cov)", oof_en_u, pte_en_u),
            ("GSCNN (+ PC Cov)", oof_cnn_u, pte_cnn_u),
            ("GenoGraph (+ PC Cov)", oof_gcl_u, pte_gcl_u),
            ("Hamed et al. (+ PC Cov)", oof_gcn_u, pte_gcn_u),
        ]:
            pte_cal = fit_train_pc_covariate_calibration(oof_tr_val, pc_tr, y_tr, pte_val, pc_te)
            table3_seed_rows.append(
                {
                    "Regime": "PC-Covariate (+10 PCs)",
                    "Method": method_name,
                    "Seed": seed,
                    **compute_classification_metrics(y_te, pte_cal),
                }
            )

        m_fefl_pccov = evaluate_pc_covariate_adjusted_episodic(
            Z_train=ztr_unadj,
            y_train=y_tr,
            pc_train=pc_tr,
            Z_test=zte_unadj,
            y_test=y_te,
            pc_test=pc_te,
            episodes_test=ep_te_primary,
            cfg=cfg,
            seed=seed,
        )
        table3_seed_rows.append(
            {
                "Regime": "PC-Covariate (+10 PCs)",
                "Method": "SNP-FEFL (+ Top-10 PC Cov)",
                "Seed": seed,
                **m_fefl_pccov,
            }
        )

        pte_prs, _, _ = run_ld_aware_ct_prs(
            x_qc_u,
            chr_qc,
            pos_qc,
            tr_idx,
            va_idx,
            te_idx,
            y_u,
            pc_tr,
            pc_va,
            pc_te,
            window_kb=cfg.ld_window_kb,
            r2_thresh=cfg.ld_r2_thresh,
            device=cfg.device,
        )
        table3_seed_rows.append(
            {
                "Regime": "LD-Pruned + PC-Resid",
                "Method": "LD-Aware C+T PRS (+ Top-10 PCs)",
                "Seed": seed,
                **compute_classification_metrics(y_te, pte_prs),
            }
        )

        xtr_adj, obs_tr_adj, [xva_adj, xte_adj], _ = fit_nested_pc_residualized_top_m(
            x_ld_u, tr_idx, [va_idx, te_idx], pc_tr, [pc_va, pc_te], top_m=cfg.top_m, device=cfg.device
        )

        pte_rf_a, _, best_rf_md = run_random_forest_baseline(
            xtr_adj, y_tr, xva_adj, y_va, xte_adj, seed, compute_oof=False
        )
        pte_en_a, _, best_en_cfg = run_elasticnet_baseline(
            xtr_adj, y_tr, xva_adj, y_va, xte_adj, seed, compute_oof=False
        )
        pte_cnn_a, _, _ = run_gscnn_baseline(
            xtr_adj, y_tr, xva_adj, y_va, xte_adj, seed, max_epochs=cfg.gscnn_epochs, device=cfg.device
        )
        pte_gcl_a, _, best_gcl_c, gcn_adj = run_genograph_gcl_baseline(
            xtr_adj,
            y_tr,
            xva_adj,
            y_va,
            xte_adj,
            seed,
            pretrain_epochs=cfg.gcl_epochs,
            k=cfg.knn_k,
            tau=cfg.tau,
            device=cfg.device,
        )
        pte_gcn_a, _, _ = run_hamed_gcn_baseline(
            xtr_adj,
            y_tr,
            xva_adj,
            y_va,
            xte_adj,
            seed,
            max_epochs=cfg.gcn_epochs,
            k=cfg.knn_k,
            device=cfg.device,
        )

        enc_full = pretrain_snp_fefl_encoder(
            xtr_adj, cfg, seed=seed, obs_train=obs_tr_adj, use_mr=True, use_cl=True
        )
        ztr_adj = encode_genotypes(enc_full, xtr_adj, device=cfg.device)
        zte_adj = encode_genotypes(enc_full, xte_adj, device=cfg.device)

        r2_before = probe_latent_pc_r2(ztr_unadj, pc_tr, seed=seed)
        r2_after = probe_latent_pc_r2(ztr_adj, pc_tr, seed=seed)
        audit_seed_rows.append(
            {
                "Seed": seed,
                "Unadj_PC1_R2": r2_before.get("PC1_R2", 0.0),
                "Unadj_PC2_R2": r2_before.get("PC2_R2", 0.0),
                "Adjusted_PC1_R2": r2_after.get("PC1_R2", 0.0),
                "Adjusted_PC2_R2": r2_after.get("PC2_R2", 0.0),
            }
        )

        m_full = evaluate_episodic_prototypical(
            zte_adj, y_te, ep_te_primary, use_mixup=True, n_mix=cfg.n_mix, mixup_alpha=cfg.mixup_alpha, seed=seed
        )

        for method_name, pte_val in [
            ("Random Forest", pte_rf_a),
            ("ElasticNet Logistic", pte_en_a),
            ("GSCNN", pte_cnn_a),
            ("GenoGraph (GCL-Adapted)", pte_gcl_a),
            ("Hamed et al. (GCN-Adapted)", pte_gcn_a),
        ]:
            table3_seed_rows.append(
                {
                    "Regime": "LD-Pruned + PC-Resid",
                    "Method": method_name,
                    "Seed": seed,
                    **compute_classification_metrics(y_te, pte_val),
                }
            )
        table3_seed_rows.append(
            {
                "Regime": "LD-Pruned + PC-Resid",
                "Method": "SNP-FEFL (LD-Pruned + PC-Resid)",
                "Seed": seed,
                **m_full,
            }
        )

        hte_gcl = encode_genograph_inductive(gcn_adj, xtr_adj, xte_adj, k=cfg.knn_k, device=cfg.device)
        matched_budget_res = evaluate_matched_label_budget_episodic(
            Xte_adj=xte_adj,
            yte=y_te,
            Zte_fefl=zte_adj,
            Hte_gcl=hte_gcl,
            episodes_test=ep_te_primary,
            cfg=cfg,
            seed=seed,
            en_cfg=best_en_cfg,
            rf_md=best_rf_md,
            gcl_c=best_gcl_c,
        )
        for method_name, mb_metrics in matched_budget_res.items():
            budget_seed_rows.append({"Method": method_name, "Seed": seed, **mb_metrics})

        m_perm_null = evaluate_episodic_prototypical(
            zte_adj,
            y_te,
            ep_te_primary,
            use_mixup=True,
            n_mix=cfg.n_mix,
            mixup_alpha=cfg.mixup_alpha,
            permute_support_labels=True,
            seed=seed,
        )
        m_wo_mixup = evaluate_episodic_prototypical(
            zte_adj,
            y_te,
            ep_te_primary,
            use_mixup=False,
            n_mix=cfg.n_mix,
            mixup_alpha=cfg.mixup_alpha,
            seed=seed,
        )

        enc_wo_cl = pretrain_snp_fefl_encoder(
            xtr_adj, cfg, seed=seed, obs_train=obs_tr_adj, use_mr=True, use_cl=False
        )
        zte_wo_cl = encode_genotypes(enc_wo_cl, xte_adj, device=cfg.device)
        m_wo_cl = evaluate_episodic_prototypical(
            zte_wo_cl, y_te, ep_te_primary, use_mixup=True, n_mix=cfg.n_mix, mixup_alpha=cfg.mixup_alpha, seed=seed
        )

        enc_wo_mr = pretrain_snp_fefl_encoder(
            xtr_adj, cfg, seed=seed, obs_train=obs_tr_adj, use_mr=False, use_cl=True
        )
        zte_wo_mr = encode_genotypes(enc_wo_mr, xte_adj, device=cfg.device)
        m_wo_mr = evaluate_episodic_prototypical(
            zte_wo_mr, y_te, ep_te_primary, use_mixup=True, n_mix=cfg.n_mix, mixup_alpha=cfg.mixup_alpha, seed=seed
        )

        for method_name, metrics_dict in [
            ("Support-Label Permutation Null", m_perm_null),
            ("w/o CL", m_wo_cl),
            ("w/o MR", m_wo_mr),
            ("w/o mixup", m_wo_mixup),
            ("SNP-FEFL (Full)", m_full),
        ]:
            ablation_seed_rows.append({"Method": method_name, "Seed": seed, **metrics_dict})

        for k_val in cfg.candidate_k_list:
            if np.min(np.bincount(y_te)) <= k_val:
                continue
            ep_k = generate_deterministic_episodes(
                y_te, k_shot=k_val, q_query=cfg.q_query, n_episodes=cfg.n_episodes, seed=seed
            )
            mk = evaluate_episodic_prototypical(
                zte_adj, y_te, ep_k, use_mixup=True, n_mix=cfg.n_mix, mixup_alpha=cfg.mixup_alpha, seed=seed
            )
            kshot_seed_rows.append({"K_shot": k_val, "Seed": seed, **mk})

        for m_val in cfg.candidate_m_list:
            if m_val > x_ld_u.shape[1]:
                continue
            if m_val == min(cfg.top_m, x_ld_u.shape[1]):
                mm = m_full
            else:
                xtr_m, obs_tr_m, [xte_m], _ = fit_nested_pc_residualized_top_m(
                    x_ld_u, tr_idx, [te_idx], pc_tr, [pc_te], top_m=m_val, device=cfg.device
                )
                enc_m = pretrain_snp_fefl_encoder(
                    xtr_m, cfg, seed=seed, obs_train=obs_tr_m, use_mr=True, use_cl=True
                )
                zte_m = encode_genotypes(enc_m, xte_m, device=cfg.device)
                mm = evaluate_episodic_prototypical(
                    zte_m, y_te, ep_te_primary, use_mixup=True, n_mix=cfg.n_mix, mixup_alpha=cfg.mixup_alpha, seed=seed
                )
            topm_seed_rows.append({"Top_M": m_val, "Seed": seed, **mm})

    df_t3_seeds = pd.DataFrame(table3_seed_rows)
    df_t3_summary = pd.DataFrame(
        [
            {"Regime": reg, "Method": meth, **summarize_across_seeds(grp.to_dict("records"))}
            for (reg, meth), grp in df_t3_seeds.groupby(["Regime", "Method"], sort=False)
        ]
    )

    df_ablation_seeds = pd.DataFrame(ablation_seed_rows)
    df_ablation_summary = pd.DataFrame(
        [
            {"Method": meth, **summarize_across_seeds(grp.to_dict("records"))}
            for meth, grp in df_ablation_seeds.groupby("Method", sort=False)
        ]
    )

    df_kshot_seeds = pd.DataFrame(kshot_seed_rows)
    df_kshot_summary = pd.DataFrame(
        [
            {"K_shot": int(kv), **summarize_across_seeds(grp.to_dict("records"))}
            for kv, grp in df_kshot_seeds.groupby("K_shot", sort=True)
        ]
    )

    df_topm_seeds = pd.DataFrame(topm_seed_rows)
    df_topm_summary = pd.DataFrame(
        [
            {"Top_M": int(mv), **summarize_across_seeds(grp.to_dict("records"))}
            for mv, grp in df_topm_seeds.groupby("Top_M", sort=True)
        ]
    )

    df_budget_seeds = pd.DataFrame(budget_seed_rows)
    df_budget_summary = pd.DataFrame(
        [
            {"Method": meth, **summarize_across_seeds(grp.to_dict("records"))}
            for meth, grp in df_budget_seeds.groupby("Method", sort=False)
        ]
    )

    df_audit = pd.DataFrame(audit_seed_rows)

    outputs: Dict[str, pd.DataFrame] = {
        "table3_benchmarks_per_seed": df_t3_seeds,
        "table3_benchmarks_summary": df_t3_summary,
        "table4_ablation_per_seed": df_ablation_seeds,
        "table4_ablation_summary": df_ablation_summary,
        "table5a_kshot_per_seed": df_kshot_seeds,
        "table5a_kshot_summary": df_kshot_summary,
        "table5b_matched_budget_per_seed": df_budget_seeds,
        "table5b_matched_budget_summary": df_budget_summary,
        "topm_sensitivity_per_seed": df_topm_seeds,
        "topm_sensitivity_summary": df_topm_summary,
        "latent_pc_audit_per_seed": df_audit,
    }
    if run_attribution:
        outputs["table7_stability_selection"] = run_stability_selection(x_ld_u, y_u, snp_ld, cfg, chromosomes=chr_ld)
    return outputs


def generate_synthetic_cohort(
    n_samples: int = 360,
    n_snps: int = 2400,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    ancestry = rng.binomial(1, 0.22, size=n_samples)
    platform = rng.binomial(1, 0.50, size=n_samples)
    sex = rng.binomial(1, 0.52, size=n_samples)

    maf_base = rng.uniform(0.08, 0.48, size=n_snps)
    maf_shift = np.where(np.arange(n_snps) < 120, 0.22, 0.0)
    p_mat = np.clip(maf_base[None, :] + ancestry[:, None] * maf_shift[None, :], 0.02, 0.95)
    X = rng.binomial(2, p_mat).astype(np.int8)

    if n_samples >= 20:
        X[1] = X[0]
        flip = rng.random(n_snps) < 0.15
        X[1, flip] = np.clip(X[1, flip] + rng.choice([-1, 1], size=int(flip.sum())), 0, 2)

    causal_idx = np.arange(150, 190)
    xf = X[:, causal_idx].astype(np.float32)
    genetic_score = ((xf - xf.mean(axis=0)) / (xf.std(axis=0) + 1e-6)).sum(axis=1) * 0.25
    nonlinear = 0.45 * ((X[:, 150] >= 1) & (X[:, 151] >= 1)).astype(np.float32)
    logits = genetic_score + nonlinear + 0.50 * (ancestry - 0.22)
    probs = 1.0 / (1.0 + np.exp(-logits))
    y = rng.binomial(1, probs).astype(np.int64)

    miss_mask = rng.random(X.shape) < 0.01
    X[miss_mask] = -1

    chromosomes = ((np.arange(n_snps) % 22) + 1).astype(np.int64)
    positions_bp = ((np.arange(n_snps) // 22) * 300000 + 10000).astype(np.int64)
    snp_ids = np.array([f"rs_syn_{i:05d}" for i in range(n_snps)], dtype=str)

    covariates = pd.DataFrame(
        {
            "Sample_Index": np.arange(n_samples, dtype=np.int64),
            "Label": y,
            "Phase": np.where(platform == 0, "ADNI1", "ADNI2"),
            "Platform": np.where(platform == 0, "Human610_Quad", "HumanOmniExpress"),
            "Inferred_Sex": np.where(sex == 1, "Male", "Female"),
        }
    )
    return X, y, snp_ids, chromosomes, positions_bp, covariates


def load_cohort_dataset(
    prepared_dir: Path = config.PREPARED_DIR,
    geno_npy: Optional[str] = None,
    labels_npy: Optional[str] = None,
    snps_npy: Optional[str] = None,
    meta_csv: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, pd.DataFrame, Dict[str, object]]:
    if geno_npy is not None and labels_npy is not None:
        X_raw = np.load(geno_npy)
        y_raw = np.load(labels_npy).astype(np.int64)
        n_samples, n_snps = X_raw.shape
        if meta_csv is not None and Path(meta_csv).exists():
            meta_df = pd.read_csv(meta_csv)
            snp_ids = meta_df["SNP"].astype(str).to_numpy()
            chrs = parse_autosome_numbers(meta_df["Chr"].to_numpy())
            pos_bp = pd.to_numeric(meta_df["Position"], errors="coerce").fillna(0).astype(np.int64).to_numpy()
        else:
            snp_ids = (
                np.load(snps_npy, allow_pickle=True).astype(str)
                if snps_npy is not None
                else np.array([f"snp_{i}" for i in range(n_snps)], dtype=str)
            )
            chrs = ((np.arange(n_snps) % 22) + 1).astype(np.int64)
            pos_bp = (np.arange(n_snps, dtype=np.int64) * 1000000) + 1000
        cov_df = pd.DataFrame(
            {
                "Sample_Index": np.arange(n_samples, dtype=np.int64),
                "Label": y_raw,
                "Phase": np.where(np.arange(n_samples) < n_samples // 2, "ADNI1", "ADNI2"),
                "Platform": np.where(np.arange(n_samples) < n_samples // 2, "Human610_Quad", "HumanOmniExpress"),
                "Inferred_Sex": "Unknown",
            }
        )
        info = {"already_qc_autosomal": False, "n_samples_assembled": n_samples, "n_snps_loaded": n_snps}
        return X_raw, y_raw, snp_ids, chrs, pos_bp, cov_df, info

    prep_path = Path(prepared_dir)
    meta_json_path = prep_path / "prepared_meta.json"
    dat_path = prep_path / "X_qc_auto_int8.dat"
    snp_meta_path = prep_path / "snp_qc_auto_meta.csv"
    y_path = prep_path / "y.npy"
    cov_path = prep_path / "cohort_covariates.csv"

    if not (meta_json_path.exists() and dat_path.exists() and snp_meta_path.exists() and y_path.exists()):
        raise FileNotFoundError(
            f"Prepared dataset not found under {prep_path}. "
            f"Run preprocessing/snp_fewshot_pipeline.py prepare (or preprocessing/plink_qc_merge.py) first, "
            f"provide --geno-npy and --labels-npy, or pass --demo to run on a synthetic cohort."
        )

    with open(meta_json_path, "r", encoding="utf-8") as f:
        prep_meta = json.load(f)

    n_samples = int(prep_meta["n_samples_assembled"])
    n_snps = int(prep_meta["n_snps_qc_autosomal"])
    X_qc = np.memmap(dat_path, dtype=np.int8, mode="r", shape=(n_samples, n_snps))
    y_raw = np.load(y_path).astype(np.int64)
    snp_df = pd.read_csv(snp_meta_path)
    snp_ids = snp_df["SNP"].astype(str).to_numpy()
    chrs = parse_autosome_numbers(snp_df["Chr"].to_numpy())
    pos_bp = pd.to_numeric(snp_df["Position"], errors="coerce").fillna(0).astype(np.int64).to_numpy()

    if cov_path.exists():
        cov_df = pd.read_csv(cov_path)
    else:
        cov_df = pd.DataFrame(
            {
                "Sample_Index": np.arange(n_samples, dtype=np.int64),
                "Label": y_raw,
                "Phase": "Unknown",
                "Platform": "Unknown",
                "Inferred_Sex": "Unknown",
            }
        )
    prep_meta["already_qc_autosomal"] = True
    return X_qc, y_raw, snp_ids, chrs, pos_bp, cov_df, prep_meta


def parse_cli_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SNP-FEFL core model and multi-seed benchmark runner.")
    parser.add_argument("--prepared-dir", type=Path, default=config.PREPARED_DIR)
    parser.add_argument("--geno-npy", type=str, default=None)
    parser.add_argument("--labels-npy", type=str, default=None)
    parser.add_argument("--snps-npy", type=str, default=None)
    parser.add_argument("--meta-csv", type=str, default=None)
    parser.add_argument("--output-dir", type=Path, default=config.BENCH_DIR)
    parser.add_argument("--skip-qc", action="store_true")
    parser.add_argument("--validate-hyperparams", action="store_true")
    parser.add_argument("--demo", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_cli_args()
    config.ensure_dirs(args.output_dir)

    if args.demo:
        X_raw, y_raw, snp_ids, chrs, pos_bp, _ = generate_synthetic_cohort()
        cfg = build_demo_config()
        skip_qc = False
    else:
        X_raw, y_raw, snp_ids, chrs, pos_bp, _, prep_info = load_cohort_dataset(
            prepared_dir=args.prepared_dir,
            geno_npy=args.geno_npy,
            labels_npy=args.labels_npy,
            snps_npy=args.snps_npy,
            meta_csv=args.meta_csv,
        )
        cfg = SNPFEFLConfig()
        skip_qc = bool(args.skip_qc or prep_info.get("already_qc_autosomal", False))

    if args.validate_hyperparams:
        qc_m = (
            np.ones(X_raw.shape[1], dtype=bool)
            if skip_qc
            else filter_autosomal_qc_variants(X_raw, chrs, cfg.call_rate_min, cfg.maf_min, cfg.var_min)
        )
        x_qc = X_raw[:, qc_m]
        ld_m = ld_prune_autosomal_sliding_window(x_qc, chrs[qc_m], pos_bp[qc_m], cfg.ld_window_kb, cfg.ld_r2_thresh)
        x_ld = x_qc[:, ld_m]
        unrel_m, _, _ = filter_unrelated_king(x_ld, cfg.king_kinship_thresh)
        best_m, best_k, df_val = select_m_and_k_on_validation(x_ld[unrel_m], y_raw[unrel_m], cfg)
        df_val.to_csv(args.output_dir / "validation_grid_m_and_k.csv", index=False)
        print(f"Validation-selected hyperparameters: Top_M={best_m}, K_shot={best_k}")

    results = run_full_manuscript_experiments(
        X_raw=X_raw,
        y_raw=y_raw,
        snp_ids=snp_ids,
        chromosomes=chrs,
        positions_bp=pos_bp,
        cfg=cfg,
        skip_qc=skip_qc,
    )

    for name, df in results.items():
        out_csv = args.output_dir / f"{name}.csv"
        df.to_csv(out_csv, index=False)
        if name.endswith("_summary") or name == "table7_stability_selection":
            print(f"=== {name} ===")
            print(df.head(20).to_string(index=False))


if __name__ == "__main__":
    main()
