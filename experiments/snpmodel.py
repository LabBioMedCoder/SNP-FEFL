import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, f1_score, r2_score, roc_auc_score
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import StandardScaler


@dataclass
class SNPFEFLConfig:
    seeds: Tuple[int, ...] = (42, 100, 2024, 2025, 2026)
    call_rate_min: float = 0.95
    maf_min: float = 0.01
    var_min: float = 1e-6
    ld_window_kb: int = 500
    ld_r2_thresh: float = 0.20
    king_kinship_thresh: float = 0.0442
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
    candidate_k_list: Tuple[int, ...] = (1, 3, 5, 10, 20)
    n_mix: int = 3
    mixup_alpha: float = 0.40
    stability_runs: int = 20
    stability_top_n: int = 100
    stability_delta: float = 0.60
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


def set_random_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def filter_autosomal_qc_variants(
    X_raw: np.ndarray,
    chromosomes: np.ndarray,
    call_rate_min: float = 0.95,
    maf_min: float = 0.01,
    var_min: float = 1e-6,
) -> np.ndarray:
    X_flt = X_raw.astype(np.float32, copy=False)
    valid = (~np.isnan(X_flt)) & (X_flt >= 0.0)
    call_rate = valid.mean(axis=0)
    denom = np.maximum(valid.sum(axis=0), 1)
    geno_sum = np.where(valid, X_flt, 0.0).sum(axis=0)
    mean_dosage = geno_sum / denom
    af = np.clip(mean_dosage / 2.0, 0.0, 1.0)
    maf = np.minimum(af, 1.0 - af)
    centered_sq = np.where(valid, (X_flt - mean_dosage[None, :]) ** 2, 0.0)
    variance = centered_sq.sum(axis=0) / denom
    chrom_int = np.asarray(chromosomes, dtype=np.int64)
    is_autosomal = (chrom_int >= 1) & (chrom_int <= 22)
    keep_mask = (
        is_autosomal
        & (call_rate >= call_rate_min)
        & (maf >= maf_min)
        & (variance >= var_min)
    )
    return keep_mask


def ld_prune_autosomal_sliding_window(
    X_raw: np.ndarray,
    chromosomes: np.ndarray,
    positions_bp: np.ndarray,
    window_kb: int = 500,
    r2_thresh: float = 0.20,
) -> np.ndarray:
    M = X_raw.shape[1]
    keep = np.zeros(M, dtype=bool)
    win_bp = int(window_kb) * 1000
    chrom_int = np.asarray(chromosomes, dtype=np.int64)
    pos_int = np.asarray(positions_bp, dtype=np.int64)

    for c in range(1, 23):
        idx = np.where(chrom_int == c)[0]
        if len(idx) == 0:
            continue
        order = np.argsort(pos_int[idx], kind="mergesort")
        idx = idx[order]
        c_pos = pos_int[idx]

        Xc = X_raw[:, idx].astype(np.float32, copy=True)
        miss = np.isnan(Xc) | (Xc < 0.0)
        if np.any(miss):
            valid_cnt = np.maximum((~miss).sum(axis=0), 1)
            mu = np.where(miss, 0.0, Xc).sum(axis=0) / valid_cnt
            Xc = np.where(miss, mu[None, :], Xc)

        Xc -= Xc.mean(axis=0, keepdims=True)
        norms = np.linalg.norm(Xc, axis=0)
        valid_var = norms > 1e-8
        idx = idx[valid_var]
        c_pos = c_pos[valid_var]
        Xc = Xc[:, valid_var] / norms[valid_var][None, :]

        kept_global: List[int] = []
        kept_pos: List[int] = []
        kept_vecs: List[np.ndarray] = []

        for j in range(len(idx)):
            pj = int(c_pos[j])
            vj = Xc[:, j]
            while kept_pos and (pj - kept_pos[0]) > win_bp:
                kept_pos.pop(0)
                kept_vecs.pop(0)
            if not kept_vecs:
                kept_global.append(int(idx[j]))
                kept_pos.append(pj)
                kept_vecs.append(vj)
            else:
                mat = np.column_stack(kept_vecs)
                r2 = (vj @ mat) ** 2
                if float(np.max(r2)) < r2_thresh:
                    kept_global.append(int(idx[j]))
                    kept_pos.append(pj)
                    kept_vecs.append(vj)

        keep[kept_global] = True
    return keep


def compute_king_robust_kinship(X_ld_pruned: np.ndarray) -> np.ndarray:
    G = np.rint(np.where(np.isnan(X_ld_pruned), -1.0, X_ld_pruned)).astype(np.int8)
    het = (G == 1).astype(np.float32)
    hom0 = (G == 0).astype(np.float32)
    hom2 = (G == 2).astype(np.float32)
    n_het = het.sum(axis=1)
    n_het_shared = het @ het.T
    n_opp_hom = hom0 @ hom2.T + hom2 @ hom0.T
    denom = np.maximum(n_het[:, None] + n_het[None, :], 1.0)
    kinship = (n_het_shared - 2.0 * n_opp_hom) / denom
    np.fill_diagonal(kinship, 0.5)
    return kinship


def filter_unrelated_king(
    X_ld_pruned: np.ndarray,
    kinship_thresh: float = 0.0442,
) -> Tuple[np.ndarray, np.ndarray]:
    kinship = compute_king_robust_kinship(X_ld_pruned)
    n_samples = kinship.shape[0]
    upper_i, upper_j = np.triu_indices(n_samples, k=1)
    rel_mask = kinship[upper_i, upper_j] >= kinship_thresh
    pairs = list(zip(upper_i[rel_mask].tolist(), upper_j[rel_mask].tolist()))

    excluded = set()
    active_pairs = list(pairs)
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
    return unrelated_mask, kinship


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
    Xtr = X_raw[tr_idx].astype(np.float32, copy=True)
    miss_tr = np.isnan(Xtr) | (Xtr < 0.0)
    obs_tr = (~miss_tr).astype(np.float32)
    valid_cnt = np.maximum(obs_tr.sum(axis=0), 1.0)
    means = np.where(miss_tr, 0.0, Xtr).sum(axis=0) / valid_cnt
    if np.any(miss_tr):
        Xtr[miss_tr] = np.take(means, np.where(miss_tr)[1])

    imputed_others: List[np.ndarray] = []
    for idx in other_indices:
        arr = X_raw[idx].astype(np.float32, copy=True)
        miss = np.isnan(arr) | (arr < 0.0)
        if np.any(miss):
            arr[miss] = np.take(means, np.where(miss)[1])
        imputed_others.append(arr)
    return Xtr, obs_tr, imputed_others, means


def fit_train_pca_and_project(
    X_pruned_raw: np.ndarray,
    tr_idx: np.ndarray,
    other_indices: Sequence[np.ndarray],
    n_pcs: int = 10,
    device: str = "cpu",
) -> Tuple[np.ndarray, List[np.ndarray]]:
    Xtr, _, others, means = impute_with_train_mean(X_pruned_raw, tr_idx, other_indices)
    stds = np.std(Xtr, axis=0)
    stds[stds < 1e-6] = 1.0
    Xtr_std = (Xtr - means) / stds
    others_std = [(arr - means) / stds for arr in others]

    k_eff = min(n_pcs, Xtr_std.shape[0] - 1, Xtr_std.shape[1])
    with torch.no_grad():
        Xtr_t = torch.tensor(Xtr_std, dtype=torch.float32, device=device)
        gram = Xtr_t @ Xtr_t.T
        eigvals, eigvecs = torch.linalg.eigh(gram)
        order = torch.argsort(eigvals, descending=True)[:k_eff]
        sing_vals = torch.sqrt(torch.clamp(eigvals[order], min=1e-8))
        u_mat = eigvecs[:, order]
        loadings = (Xtr_t.T @ u_mat) / sing_vals.unsqueeze(0)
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
            x_chunk = X_source_raw[tr_idx, s:e].astype(np.float32, copy=True)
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

        X_sel = X_source_raw[:, selected_idx]
        Xtr_imp, obs_tr_sel, others_imp, _ = impute_with_train_mean(X_sel, tr_idx, other_indices)

        xt = torch.tensor(Xtr_imp, dtype=torch.float32, device=device)
        beta = pinv_ctr @ xt
        r_tr = xt - ctr_t @ beta
        r_mu = torch.mean(r_tr, dim=0, keepdim=True)
        r_sd = torch.std(r_tr, dim=0, unbiased=False, keepdim=True).clamp(min=1e-6)
        Xtr_out = ((r_tr - r_mu) / r_sd).cpu().numpy().astype(np.float32)

        others_out: List[np.ndarray] = []
        for arr_imp, co_t in zip(others_imp, cothers_t):
            xo = torch.tensor(arr_imp, dtype=torch.float32, device=device)
            r_o = xo - co_t @ beta
            others_out.append(((r_o - r_mu) / r_sd).cpu().numpy().astype(np.float32))

    return Xtr_out, obs_tr_sel, others_out, selected_idx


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
        x_chunk = X_source_raw[tr_idx, s:e].astype(np.float32, copy=True)
        miss = np.isnan(x_chunk) | (x_chunk < 0.0)
        vcnt = np.maximum((~miss).sum(axis=0), 1)
        mu = np.where(miss, 0.0, x_chunk).sum(axis=0) / vcnt
        if np.any(miss):
            x_chunk[miss] = np.take(mu, np.where(miss)[1])
        tr_var[s:e] = np.var(x_chunk, axis=0)

    selected_idx = np.argsort(-tr_var)[:m_eff]
    selected_idx.sort()

    X_sel = X_source_raw[:, selected_idx]
    Xtr_imp, obs_tr_sel, others_imp, means = impute_with_train_mean(X_sel, tr_idx, other_indices)
    stds = np.std(Xtr_imp, axis=0)
    stds[stds < 1e-6] = 1.0
    Xtr_out = ((Xtr_imp - means) / stds).astype(np.float32)
    others_out = [((arr - means) / stds).astype(np.float32) for arr in others_imp]
    return Xtr_out, obs_tr_sel, others_out, selected_idx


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
    sim_matrix = sim_matrix.masked_fill(self_mask, -1e9)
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


def evaluate_pc_covariate_adjusted_episodic(
    Z_val: np.ndarray,
    y_val: np.ndarray,
    pc_val: np.ndarray,
    Z_test: np.ndarray,
    y_test: np.ndarray,
    pc_test: np.ndarray,
    Z_train: np.ndarray,
    y_train: np.ndarray,
    episodes_test: Sequence[Tuple[np.ndarray, np.ndarray]],
    cfg: SNPFEFLConfig,
    seed: int,
) -> Dict[str, float]:
    rng_cal = np.random.default_rng(seed + 3001)
    _, _, log_odds_val = prototypical_predict(
        z_support=Z_train,
        y_support=y_train,
        z_query=Z_val,
        use_mixup=True,
        n_mix=cfg.n_mix,
        mixup_alpha=cfg.mixup_alpha,
        rng=rng_cal,
    )
    cal_features_val = np.column_stack([log_odds_val, pc_val])
    cal_scaler = StandardScaler()
    cal_val_s = cal_scaler.fit_transform(cal_features_val)
    cal_clf = LogisticRegression(C=1.0, max_iter=1000)
    cal_clf.fit(cal_val_s, y_val)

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
            Xtr, obs_tr, [Xva], _ = fit_nested_pc_residualized_top_m(
                X_ld_pruned, tr_idx, [va_idx], pc_tr, [pc_va], top_m=m_cand, device=cfg.device
            )
            encoder = pretrain_snp_fefl_encoder(Xtr, cfg, seed=seed, obs_train=obs_tr, use_mr=True, use_cl=True)
            Zva = encode_genotypes(encoder, Xva, device=cfg.device)
            for k_cand in cfg.candidate_k_list:
                if np.min(np.bincount(y[va_idx])) <= k_cand:
                    continue
                ep_va = generate_deterministic_episodes(
                    y[va_idx], k_shot=k_cand, q_query=cfg.q_query, n_episodes=cfg.n_episodes, seed=seed
                )
                metrics_va = evaluate_episodic_prototypical(
                    Zva, y[va_idx], ep_va, use_mixup=True, n_mix=cfg.n_mix, mixup_alpha=cfg.mixup_alpha, seed=seed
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
    best_k = cfg.k_shot if cfg.k_shot in m_sub["K_shot"].values else int(m_sub.sort_values("AUC", ascending=False).iloc[0]["K_shot"])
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
    Z_sup = encode_genotypes(encoder, X_support, device=str(target_device))
    protos = compute_protomix_prototypes(
        z_support=Z_sup,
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
) -> pd.DataFrame:
    n_samples, n_total_snps = X_ld_pruned.shape
    snp_ids_arr = np.asarray(snp_ids, dtype=str)
    selection_counts = np.zeros(n_total_snps, dtype=np.int64)
    importance_sums = np.zeros(n_total_snps, dtype=np.float64)
    panel_appearances = np.zeros(n_total_snps, dtype=np.int64)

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
        Xtr, obs_tr, [Xeval], sel_idx = fit_nested_pc_residualized_top_m(
            X_ld_pruned,
            tr_idx,
            [eval_idx],
            pc_tr,
            [pc_eval],
            top_m=cfg.top_m,
            device=cfg.device,
        )
        encoder = pretrain_snp_fefl_encoder(
            Xtr,
            cfg,
            seed=run_seed,
            obs_train=obs_tr,
            use_mr=True,
            use_cl=True,
        )
        imp_local = compute_gradient_x_input_importance(
            encoder=encoder,
            X_support=Xtr,
            y_support=y[tr_idx],
            X_eval=Xeval,
            use_mixup=True,
            n_mix=cfg.n_mix,
            mixup_alpha=cfg.mixup_alpha,
            batch_size=cfg.batch_size,
            seed=run_seed,
        )
        panel_appearances[sel_idx] += 1
        importance_sums[sel_idx] += imp_local
        top_n_eff = min(cfg.stability_top_n, len(imp_local))
        top_local = np.argsort(-imp_local)[:top_n_eff]
        selection_counts[sel_idx[top_local]] += 1

    stability_scores = selection_counts / float(cfg.stability_runs)
    mean_importance = importance_sums / float(cfg.stability_runs)
    df_stab = pd.DataFrame(
        {
            "SNP": snp_ids_arr,
            "Selection_Count": selection_counts,
            "Panel_Appearances": panel_appearances,
            "Stability": stability_scores,
            "Mean_Importance": mean_importance,
            "Stable_Selected": stability_scores >= cfg.stability_delta,
        }
    ).sort_values(["Stability", "Mean_Importance"], ascending=[False, False]).reset_index(drop=True)
    df_stab["Rank"] = np.arange(1, len(df_stab) + 1)
    return df_stab


def run_study1_experiments(
    X_raw: np.ndarray,
    y_raw: np.ndarray,
    snp_ids: Sequence[str],
    chromosomes: np.ndarray,
    positions_bp: np.ndarray,
    cfg: SNPFEFLConfig,
    skip_qc_and_ld: bool = False,
) -> Dict[str, pd.DataFrame]:
    if skip_qc_and_ld:
        X_qc_auto = X_raw
        snp_qc_auto = np.asarray(snp_ids, dtype=str)
        X_ld = X_raw
        snp_ld = snp_qc_auto
    else:
        qc_mask = filter_autosomal_qc_variants(
            X_raw,
            chromosomes=chromosomes,
            call_rate_min=cfg.call_rate_min,
            maf_min=cfg.maf_min,
            var_min=cfg.var_min,
        )
        X_qc_auto = X_raw[:, qc_mask]
        snp_qc_auto = np.asarray(snp_ids, dtype=str)[qc_mask]
        chr_qc = np.asarray(chromosomes)[qc_mask]
        pos_qc = np.asarray(positions_bp)[qc_mask]

        ld_mask = ld_prune_autosomal_sliding_window(
            X_qc_auto,
            chromosomes=chr_qc,
            positions_bp=pos_qc,
            window_kb=cfg.ld_window_kb,
            r2_thresh=cfg.ld_r2_thresh,
        )
        X_ld = X_qc_auto[:, ld_mask]
        snp_ld = snp_qc_auto[ld_mask]

    unrel_mask, _ = filter_unrelated_king(X_ld, kinship_thresh=cfg.king_kinship_thresh)
    X_qc_u = X_qc_auto[unrel_mask]
    X_ld_u = X_ld[unrel_mask]
    y_u = np.asarray(y_raw, dtype=np.int64)[unrel_mask]

    regime_seed_rows: List[Dict[str, float]] = []
    ablation_seed_rows: List[Dict[str, float]] = []
    kshot_seed_rows: List[Dict[str, float]] = []
    topm_seed_rows: List[Dict[str, float]] = []
    audit_seed_rows: List[Dict[str, float]] = []

    for seed in cfg.seeds:
        tr_idx, va_idx, te_idx = stratified_split_60_20_20(y_u, seed)
        y_tr, y_va, y_te = y_u[tr_idx], y_u[va_idx], y_u[te_idx]

        pc_tr, [pc_va, pc_te] = fit_train_pca_and_project(
            X_ld_u, tr_idx, [va_idx, te_idx], n_pcs=cfg.n_pcs, device=cfg.device
        )

        pc_clf = LogisticRegression(C=1.0, max_iter=1000)
        pc_clf.fit(pc_tr, y_tr)
        pc_prob_te = pc_clf.predict_proba(pc_te)[:, 1]
        regime_seed_rows.append(
            {
                "Regime": "Covariate_Baseline",
                "Method": "PC-Only Logistic (Top-10 PCs)",
                "Seed": seed,
                **compute_classification_metrics(y_te, pc_prob_te),
            }
        )

        ep_te_primary = generate_deterministic_episodes(
            y_te, k_shot=cfg.k_shot, q_query=cfg.q_query, n_episodes=cfg.n_episodes, seed=seed
        )

        Xtr_unadj, obs_tr_unadj, [Xva_unadj, Xte_unadj], _ = fit_nested_unadjusted_top_m(
            X_qc_u, tr_idx, [va_idx, te_idx], top_m=cfg.top_m
        )
        enc_unadj = pretrain_snp_fefl_encoder(
            Xtr_unadj, cfg, seed=seed, obs_train=obs_tr_unadj, use_mr=True, use_cl=True
        )
        Ztr_unadj = encode_genotypes(enc_unadj, Xtr_unadj, device=cfg.device)
        Zva_unadj = encode_genotypes(enc_unadj, Xva_unadj, device=cfg.device)
        Zte_unadj = encode_genotypes(enc_unadj, Xte_unadj, device=cfg.device)

        m_unadj = evaluate_episodic_prototypical(
            Zte_unadj, y_te, ep_te_primary, use_mixup=True, n_mix=cfg.n_mix, mixup_alpha=cfg.mixup_alpha, seed=seed
        )
        regime_seed_rows.append({"Regime": "Unadjusted_TopM", "Method": "SNP-FEFL", "Seed": seed, **m_unadj})

        m_pccov = evaluate_pc_covariate_adjusted_episodic(
            Z_val=Zva_unadj,
            y_val=y_va,
            pc_val=pc_va,
            Z_test=Zte_unadj,
            y_test=y_te,
            pc_test=pc_te,
            Z_train=Ztr_unadj,
            y_train=y_tr,
            episodes_test=ep_te_primary,
            cfg=cfg,
            seed=seed,
        )
        regime_seed_rows.append({"Regime": "PC_Covariate_Adjusted", "Method": "SNP-FEFL (+ Top-10 PCs)", "Seed": seed, **m_pccov})

        Xtr_adj, obs_tr_adj, [_, Xte_adj], _ = fit_nested_pc_residualized_top_m(
            X_ld_u, tr_idx, [va_idx, te_idx], pc_tr, [pc_va, pc_te], top_m=cfg.top_m, device=cfg.device
        )
        enc_full = pretrain_snp_fefl_encoder(
            Xtr_adj, cfg, seed=seed, obs_train=obs_tr_adj, use_mr=True, use_cl=True
        )
        Ztr_adj = encode_genotypes(enc_full, Xtr_adj, device=cfg.device)
        Zte_adj = encode_genotypes(enc_full, Xte_adj, device=cfg.device)

        r2_before = probe_latent_pc_r2(Ztr_unadj, pc_tr, seed=seed)
        r2_after = probe_latent_pc_r2(Ztr_adj, pc_tr, seed=seed)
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
            Zte_adj, y_te, ep_te_primary, use_mixup=True, n_mix=cfg.n_mix, mixup_alpha=cfg.mixup_alpha, seed=seed
        )
        regime_seed_rows.append({"Regime": "LDPruned_PCResid_TopM", "Method": "SNP-FEFL", "Seed": seed, **m_full})

        m_perm_null = evaluate_episodic_prototypical(
            Zte_adj,
            y_te,
            ep_te_primary,
            use_mixup=True,
            n_mix=cfg.n_mix,
            mixup_alpha=cfg.mixup_alpha,
            permute_support_labels=True,
            seed=seed,
        )
        m_wo_mixup = evaluate_episodic_prototypical(
            Zte_adj,
            y_te,
            ep_te_primary,
            use_mixup=False,
            n_mix=cfg.n_mix,
            mixup_alpha=cfg.mixup_alpha,
            seed=seed,
        )

        enc_wo_cl = pretrain_snp_fefl_encoder(
            Xtr_adj, cfg, seed=seed, obs_train=obs_tr_adj, use_mr=True, use_cl=False
        )
        Zte_wo_cl = encode_genotypes(enc_wo_cl, Xte_adj, device=cfg.device)
        m_wo_cl = evaluate_episodic_prototypical(
            Zte_wo_cl, y_te, ep_te_primary, use_mixup=True, n_mix=cfg.n_mix, mixup_alpha=cfg.mixup_alpha, seed=seed
        )

        enc_wo_mr = pretrain_snp_fefl_encoder(
            Xtr_adj, cfg, seed=seed, obs_train=obs_tr_adj, use_mr=False, use_cl=True
        )
        Zte_wo_mr = encode_genotypes(enc_wo_mr, Xte_adj, device=cfg.device)
        m_wo_mr = evaluate_episodic_prototypical(
            Zte_wo_mr, y_te, ep_te_primary, use_mixup=True, n_mix=cfg.n_mix, mixup_alpha=cfg.mixup_alpha, seed=seed
        )

        for method_name, metrics_dict in [
            ("Label-Permutation Null", m_perm_null),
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
                Zte_adj, y_te, ep_k, use_mixup=True, n_mix=cfg.n_mix, mixup_alpha=cfg.mixup_alpha, seed=seed
            )
            kshot_seed_rows.append({"K_shot": k_val, "Seed": seed, **mk})

        for m_val in cfg.candidate_m_list:
            if m_val > X_ld_u.shape[1]:
                continue
            if m_val == min(cfg.top_m, X_ld_u.shape[1]):
                mm = m_full
            else:
                Xtr_m, obs_tr_m, [Xte_m], _ = fit_nested_pc_residualized_top_m(
                    X_ld_u, tr_idx, [te_idx], pc_tr, [pc_te], top_m=m_val, device=cfg.device
                )
                enc_m = pretrain_snp_fefl_encoder(
                    Xtr_m, cfg, seed=seed, obs_train=obs_tr_m, use_mr=True, use_cl=True
                )
                Zte_m = encode_genotypes(enc_m, Xte_m, device=cfg.device)
                mm = evaluate_episodic_prototypical(
                    Zte_m, y_te, ep_te_primary, use_mixup=True, n_mix=cfg.n_mix, mixup_alpha=cfg.mixup_alpha, seed=seed
                )
            topm_seed_rows.append({"Top_M": m_val, "Seed": seed, **mm})

    df_regimes_seeds = pd.DataFrame(regime_seed_rows)
    df_regimes_summary = pd.DataFrame(
        [
            {"Regime": reg, "Method": meth, **summarize_across_seeds(grp.to_dict("records"))}
            for (reg, meth), grp in df_regimes_seeds.groupby(["Regime", "Method"], sort=False)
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

    df_stability = run_stability_selection(X_ld_u, y_u, snp_ld, cfg)
    df_audit = pd.DataFrame(audit_seed_rows)

    return {
        "regimes_summary": df_regimes_summary,
        "ablation_summary": df_ablation_summary,
        "kshot_summary": df_kshot_summary,
        "topm_summary": df_topm_summary,
        "latent_pc_audit": df_audit,
        "stability_selection": df_stability,
    }


def generate_synthetic_cohort(
    n_samples: int = 240,
    n_snps: int = 600,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    ancestry = rng.binomial(1, 0.35, size=n_samples)
    maf_base = rng.uniform(0.08, 0.48, size=n_snps)
    maf_shift = np.where(np.arange(n_snps) < 80, 0.18, 0.0)
    p_mat = np.clip(maf_base[None, :] + ancestry[:, None] * maf_shift[None, :], 0.02, 0.95)
    X = rng.binomial(2, p_mat).astype(np.float32)

    causal_idx = np.arange(100, 130)
    genetic_score = (X[:, causal_idx] - X[:, causal_idx].mean(axis=0)).sum(axis=1) * 0.35
    logits = genetic_score + 0.55 * (ancestry - 0.35)
    probs = 1.0 / (1.0 + np.exp(-logits))
    y = rng.binomial(1, probs).astype(np.int64)

    miss_mask = rng.random(X.shape) < 0.01
    X[miss_mask] = -1.0

    chromosomes = (np.arange(n_snps) % 22) + 1
    positions_bp = (np.arange(n_snps) // 22) * 250000 + 10000
    snp_ids = np.array([f"rs_syn_{i:05d}" for i in range(n_snps)], dtype=str)
    return X, y, snp_ids, chromosomes, positions_bp


def parse_cli_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--geno-npy", type=str, default=None)
    parser.add_argument("--labels-npy", type=str, default=None)
    parser.add_argument("--snps-npy", type=str, default=None)
    parser.add_argument("--meta-csv", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default="snp_fefl_outputs")
    parser.add_argument("--skip-qc-and-ld", action="store_true")
    parser.add_argument("--demo", action="store_true")
    return parser.parse_args()


def main() -> None:
    X_raw, y_raw, snp_ids, chrs, pos_bp = generate_synthetic_cohort()
    cfg = SNPFEFLConfig(
        top_m=300,
        candidate_m_list=(100, 200, 300),
        epochs=10,
        n_episodes=50,
        q_query=10,
        candidate_k_list=(1, 3, 5, 10),
        stability_runs=6,
        stability_top_n=25,
        stability_delta=0.60,
    )
    results = run_study1_experiments(
        X_raw=X_raw,
        y_raw=y_raw,
        snp_ids=snp_ids,
        chromosomes=chrs,
        positions_bp=pos_bp,
        cfg=cfg,
        skip_qc_and_ld=False,
    )

    for name, df in results.items():
        print(f"=== {name} ===")
        print(df.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
