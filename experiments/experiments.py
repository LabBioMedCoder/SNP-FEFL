import json
import os
import random
import time
import warnings
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

from pathlib import Path
import sys
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
import config
PREPARED_DIR = str(config.PREPARED_DIR)
DIAG_DIR = str(config.DIAG_DIR)
FEAT_DIR = str(config.FEAT_DIR)
BENCH_DIR = str(config.BENCH_DIR)
ATTR_DIR = str(config.ATTR_DIR)
os.makedirs(BENCH_DIR, exist_ok=True)
os.makedirs(ATTR_DIR, exist_ok=True)

SEEDS = [42, 100, 2024, 2025, 2026]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_metrics(y_true: np.ndarray, prob1: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    pred = (prob1 >= threshold).astype(int)
    auc = roc_auc_score(y_true, prob1) if len(np.unique(y_true)) == 2 else 0.5
    return {
        "ACC": float(accuracy_score(y_true, pred)),
        "AUC": float(auc),
        "F1": float(f1_score(y_true, pred, zero_division=0)),
    }


def summarize_seed_metrics(records: List[Dict[str, float]]) -> Dict[str, float]:
    out = {}
    for m in ("ACC", "AUC", "F1"):
        vals = np.array([r[m] for r in records], dtype=np.float64)
        mean = float(np.mean(vals))
        std = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        ci95 = float(stats.t.ppf(0.975, df=len(vals) - 1) * std / np.sqrt(len(vals))) if len(vals) > 1 else 0.0
        out[f"{m}_mean"] = mean
        out[f"{m}_std"] = std
        out[f"{m}_ci95"] = ci95
    return out


def split_60_20_20(N: int, y: np.ndarray, seed: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    idx = np.arange(N)
    tr_idx, tmp_idx = train_test_split(idx, test_size=0.40, random_state=seed, stratify=y)
    va_idx, te_idx = train_test_split(tmp_idx, test_size=0.50, random_state=seed, stratify=y[tmp_idx])
    return tr_idx, va_idx, te_idx


def impute_and_scale_split(X_raw: np.ndarray, tr_idx: np.ndarray, va_idx: np.ndarray, te_idx: np.ndarray):

    Xtr = X_raw[tr_idx].astype(np.float32)
    Xva = X_raw[va_idx].astype(np.float32)
    Xte = X_raw[te_idx].astype(np.float32)

    Xtr[Xtr < 0] = np.nan
    mu = np.nanmean(Xtr, axis=0)
    mu = np.where(np.isnan(mu), 0.0, mu).astype(np.float32)

    for arr in (Xtr, Xva, Xte):
        m = (arr < 0) | np.isnan(arr)
        if m.any():
            arr[m] = np.take(mu, np.where(m)[1])

    sd = Xtr.std(axis=0)
    sd = np.where(sd < 1e-6, 1.0, sd).astype(np.float32)
    Xtr = (Xtr - mu) / sd
    Xva = (Xva - mu) / sd
    Xte = (Xte - mu) / sd
    return Xtr, Xva, Xte


def residualize_split_on_pcs(Xtr: np.ndarray, Xva: np.ndarray, Xte: np.ndarray,
                             PC_tr: np.ndarray, PC_va: np.ndarray, PC_te: np.ndarray):

    Ptr = np.column_stack([np.ones(len(PC_tr), dtype=np.float64), PC_tr.astype(np.float64)])
    Pva = np.column_stack([np.ones(len(PC_va), dtype=np.float64), PC_va.astype(np.float64)])
    Pte = np.column_stack([np.ones(len(PC_te), dtype=np.float64), PC_te.astype(np.float64)])


    reg = 1e-6 * np.eye(Ptr.shape[1], dtype=np.float64)
    reg[0, 0] = 0.0
    pinv = np.linalg.solve(Ptr.T @ Ptr + reg, Ptr.T).astype(np.float32)
    beta = pinv @ Xtr

    Rtr = Xtr - Ptr.astype(np.float32) @ beta
    Rva = Xva - Pva.astype(np.float32) @ beta
    Rte = Xte - Pte.astype(np.float32) @ beta


    sd = Rtr.std(axis=0)
    sd = np.where(sd < 1e-6, 1.0, sd).astype(np.float32)
    return Rtr / sd, Rva / sd, Rte / sd


def fast_train_gwas_clump(X_qc_memmap, meta_df: pd.DataFrame, y: np.ndarray, pcs10: np.ndarray,
                          tr_idx: np.ndarray, window_kb: int = 500, r2_thresh: float = 0.2,
                          max_candidates: int = 25000):

    N_all, M = X_qc_memmap.shape
    Ntr = len(tr_idx)
    y_tr = y[tr_idx].astype(np.float64)
    P = np.column_stack([np.ones(Ntr, dtype=np.float64), pcs10[tr_idx].astype(np.float64)])
    Q, _ = np.linalg.qr(P)
    Q32 = Q.astype(np.float32)

    y_res = y_tr - Q @ (Q.T @ y_tr)
    y_res_norm = float(np.linalg.norm(y_res))
    y_res32 = (y_res / max(y_res_norm, 1e-12)).astype(np.float32)
    df_res = Ntr - P.shape[1] - 1

    r_vals = np.zeros(M, dtype=np.float32)
    betas = np.zeros(M, dtype=np.float32)

    chunk = 25000
    for s in range(0, M, chunk):
        e = min(M, s + chunk)
        Xc = X_qc_memmap[tr_idx, s:e].astype(np.float32)
        miss = Xc < 0
        if miss.any():
            Xc[miss] = np.nan
            mu = np.nanmean(Xc, axis=0)
            mu = np.where(np.isnan(mu), 0.0, mu)
            Xc = np.where(miss, mu[None, :], Xc)

        Xc_res = Xc - Q32 @ (Q32.T @ Xc)
        x_norm = np.linalg.norm(Xc_res, axis=0)
        valid = x_norm > 1e-6
        cov = y_res32 @ Xc_res
        r = np.zeros(e - s, dtype=np.float32)
        r[valid] = np.clip(cov[valid] / x_norm[valid], -0.999, 0.999)
        r_vals[s:e] = r

        b = np.zeros(e - s, dtype=np.float32)
        b[valid] = (cov[valid] * y_res_norm) / (x_norm[valid] ** 2)
        betas[s:e] = b

    t_stat = r_vals * np.sqrt(df_res / np.maximum(1.0 - r_vals ** 2, 1e-9))
    p_vals = 2.0 * stats.t.sf(np.abs(t_stat), df=df_res)


    cand_order = np.argsort(p_vals)[:max_candidates]
    chrs = meta_df["_chr_num"].to_numpy()[cand_order]
    pos = meta_df["_pos"].to_numpy()[cand_order]
    win_bp = window_kb * 1000


    Xc_cand = X_qc_memmap[tr_idx][:, cand_order].astype(np.float32)
    miss = Xc_cand < 0
    if miss.any():
        Xc_cand[miss] = np.nan
        mu = np.nanmean(Xc_cand, axis=0)
        mu = np.where(np.isnan(mu), 0.0, mu)
        Xc_cand = np.where(miss, mu[None, :], Xc_cand)
    Xc_cand -= Xc_cand.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(Xc_cand, axis=0)
    norms = np.where(norms < 1e-8, 1.0, norms)
    Xc_unit = Xc_cand / norms[None, :]

    kept_positions_in_cand = []

    chr_kept_pos = {c: [] for c in range(1, 23)}
    chr_kept_vecs = {c: [] for c in range(1, 23)}

    for j in range(len(cand_order)):
        c = int(chrs[j])
        pj = int(pos[j])
        vj = Xc_unit[:, j]
        kpos = chr_kept_pos[c]
        kvec = chr_kept_vecs[c]
        if not kpos:
            kept_positions_in_cand.append(j)
            kpos.append(pj)
            kvec.append(vj)
        else:

            near_vecs = [kvec[idx_k] for idx_k, pk in enumerate(kpos) if abs(pj - pk) <= win_bp]
            if not near_vecs:
                kept_positions_in_cand.append(j)
                kpos.append(pj)
                kvec.append(vj)
            else:
                mat = np.column_stack(near_vecs)
                r2 = (vj @ mat) ** 2
                if float(np.max(r2)) < r2_thresh:
                    kept_positions_in_cand.append(j)
                    kpos.append(pj)
                    kvec.append(vj)

    kept_positions_in_cand = np.array(kept_positions_in_cand, dtype=np.int64)
    clumped_idx = cand_order[kept_positions_in_cand]
    return clumped_idx, p_vals[clumped_idx], betas[clumped_idx], p_vals


class MLPEncoder(nn.Module):
    def __init__(self, in_dim: int, emb_dim: int = 256, hidden=(1024, 512)):
        super().__init__()
        h1, h2 = hidden
        self.net = nn.Sequential(
            nn.Linear(in_dim, h1),
            nn.LayerNorm(h1),
            nn.GELU(),
            nn.Linear(h1, h2),
            nn.LayerNorm(h2),
            nn.GELU(),
            nn.Linear(h2, emb_dim),
        )

    def forward(self, x):
        return self.net(x)


class MLPDecoder(nn.Module):
    def __init__(self, emb_dim: int, out_dim: int, hidden=(512, 1024)):
        super().__init__()
        h1, h2 = hidden
        self.net = nn.Sequential(
            nn.Linear(emb_dim, h1),
            nn.LayerNorm(h1),
            nn.GELU(),
            nn.Linear(h1, h2),
            nn.LayerNorm(h2),
            nn.GELU(),
            nn.Linear(h2, out_dim),
        )

    def forward(self, z):
        return self.net(z)


class ProjectionHead(nn.Module):
    def __init__(self, in_dim: int, out_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, in_dim),
            nn.GELU(),
            nn.Linear(in_dim, out_dim),
        )

    def forward(self, z):
        return self.net(z)


class MaskedContrastiveAE(nn.Module):
    def __init__(self, in_dim: int, emb_dim: int = 256, proj_dim: int = 128):
        super().__init__()
        self.encoder = MLPEncoder(in_dim, emb_dim=emb_dim)
        self.decoder = MLPDecoder(emb_dim, out_dim=in_dim)
        self.projector = ProjectionHead(emb_dim, out_dim=proj_dim)

    def encode(self, x):
        return self.encoder(x)

    def reconstruct(self, x):
        return self.decoder(self.encoder(x))

    def project(self, z):
        return self.projector(z)


def nt_xent_loss(z1: torch.Tensor, z2: torch.Tensor, temperature: float = 0.2) -> torch.Tensor:
    z1 = F.normalize(z1, dim=1)
    z2 = F.normalize(z2, dim=1)
    z = torch.cat([z1, z2], dim=0)
    sim = torch.matmul(z, z.t()) / temperature
    b = z1.size(0)
    mask = torch.eye(2 * b, device=z.device, dtype=torch.bool)
    sim = sim.masked_fill(mask, -1e9)
    pos = torch.cat([torch.diag(sim, b), torch.diag(sim, -b)], dim=0)
    return (-pos + torch.logsumexp(sim, dim=1)).mean()


def masked_recon_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    diff2 = (pred - target) ** 2
    return (diff2 * mask).sum() / mask.sum().clamp_min(1.0)


def train_mcae(Xtr: np.ndarray, epochs: int = 50, batch_size: int = 64, lr: float = 1e-3,
               mask_prob: float = 0.3, w_recon: float = 1.0, w_contrast: float = 0.1,
               temperature: float = 0.2, seed: int = 42) -> MaskedContrastiveAE:
    set_seed(seed)
    N, K = Xtr.shape
    model = MaskedContrastiveAE(in_dim=K, emb_dim=256, proj_dim=128).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    Xt = torch.from_numpy(Xtr).to(DEVICE)

    model.train()
    for _ep in range(epochs):
        perm = torch.randperm(N, device=DEVICE)
        for s in range(0, N, batch_size):
            xb = Xt[perm[s:s + batch_size]]
            if xb.size(0) < 2:
                continue
            m1 = (torch.rand_like(xb) < mask_prob).float()
            m2 = (torch.rand_like(xb) < mask_prob).float()
            x1 = xb * (1.0 - m1)
            x2 = xb * (1.0 - m2)

            loss = 0.0
            if w_recon > 0.0:
                p1 = model.reconstruct(x1)
                p2 = model.reconstruct(x2)
                recon = 0.5 * (masked_recon_loss(p1, xb, m1) + masked_recon_loss(p2, xb, m2))
                loss = loss + w_recon * recon
            if w_contrast > 0.0:
                z1 = model.project(model.encode(x1))
                z2 = model.project(model.encode(x2))
                con = nt_xent_loss(z1, z2, temperature=temperature)
                loss = loss + w_contrast * con

            opt.zero_grad()
            loss.backward()
            opt.step()

    model.eval()
    return model


@torch.no_grad()
def encode_np(encoder: nn.Module, X: np.ndarray, batch_size: int = 256) -> np.ndarray:
    encoder.eval()
    outs = []
    for s in range(0, len(X), batch_size):
        xb = torch.from_numpy(X[s:s + batch_size]).to(DEVICE)
        outs.append(encoder(xb).cpu().numpy())
    return np.concatenate(outs, axis=0)


def prototypical_logits_np(z_support: np.ndarray, y_support: np.ndarray, z_query: np.ndarray,
                           proto_mixup: bool = True, mixup_n: int = 3, mixup_alpha: float = 0.4,
                           rng: np.random.Generator = None) -> Tuple[np.ndarray, np.ndarray]:
    if rng is None:
        rng = np.random.default_rng(42)
    protos = []
    for c in (0, 1):
        zc = z_support[y_support == c]
        if proto_mixup and len(zc) >= 2:
            aug = [zc]
            for _ in range(mixup_n):
                ii = rng.integers(0, len(zc), size=len(zc))
                jj = rng.integers(0, len(zc), size=len(zc))
                lam = float(rng.beta(mixup_alpha, mixup_alpha))
                aug.append(lam * zc[ii] + (1.0 - lam) * zc[jj])
            proto = np.concatenate(aug, axis=0).mean(axis=0)
        else:
            proto = zc.mean(axis=0)
        protos.append(proto)
    protos = np.stack(protos, axis=0)
    d2 = np.sum((z_query[:, None, :] - protos[None, :, :]) ** 2, axis=2)

    log_odds = d2[:, 0] - d2[:, 1]
    logits = -d2
    logits = logits - logits.max(axis=1, keepdims=True)
    probs = np.exp(logits)
    probs = probs / probs.sum(axis=1, keepdims=True)
    return probs[:, 1], log_odds


def eval_episodic_fewshot(Z_test: np.ndarray, y_test: np.ndarray, k_shot: int = 5,
                          q_query: int = 20, episodes: int = 200, proto_mixup: bool = True,
                          seed: int = 42) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    c0 = np.where(y_test == 0)[0]
    c1 = np.where(y_test == 1)[0]
    q_eff = min(q_query, len(c0) - k_shot, len(c1) - k_shot)
    if q_eff < 2:

        q_eff = max(1, min(len(c0), len(c1)) - k_shot)

    accs, aucs, f1s = [], [], []
    for _ in range(episodes):
        ch0 = rng.choice(c0, size=k_shot + q_eff, replace=False)
        ch1 = rng.choice(c1, size=k_shot + q_eff, replace=False)
        s_idx = np.concatenate([ch0[:k_shot], ch1[:k_shot]])
        q_idx = np.concatenate([ch0[k_shot:], ch1[k_shot:]])
        prob1, _ = prototypical_logits_np(Z_test[s_idx], y_test[s_idx], Z_test[q_idx],
                                          proto_mixup=proto_mixup, rng=rng)
        m = compute_metrics(y_test[q_idx], prob1)
        accs.append(m["ACC"])
        aucs.append(m["AUC"])
        f1s.append(m["F1"])
    return {"ACC": float(np.mean(accs)), "AUC": float(np.mean(aucs)), "F1": float(np.mean(f1s))}


def finetune_prototypical(encoder: nn.Module, Xtr: np.ndarray, ytr: np.ndarray,
                          Xva: np.ndarray, yva: np.ndarray, k_shot: int = 5,
                          episodes: int = 120, lr: float = 2e-4, proto_mixup: bool = True,
                          seed: int = 42) -> nn.Module:

    set_seed(seed)
    import copy
    enc = copy.deepcopy(encoder).to(DEVICE)
    opt = torch.optim.AdamW(enc.parameters(), lr=lr, weight_decay=1e-2)

    Xt = torch.from_numpy(Xtr).to(DEVICE)
    Xv = torch.from_numpy(Xva).to(DEVICE)
    c0 = np.where(ytr == 0)[0]
    c1 = np.where(ytr == 1)[0]
    rng = np.random.default_rng(seed)

    best_auc = -1.0
    best_state = copy.deepcopy(enc.state_dict())

    for ep in range(1, episodes + 1):
        enc.train()
        q_n = min(20, len(c0) - k_shot, len(c1) - k_shot)
        ch0 = rng.choice(c0, size=k_shot + q_n, replace=False)
        ch1 = rng.choice(c1, size=k_shot + q_n, replace=False)
        s_idx = np.concatenate([ch0[:k_shot], ch1[:k_shot]])
        q_idx = np.concatenate([ch0[k_shot:], ch1[k_shot:]])

        zs = enc(Xt[s_idx])
        zq = enc(Xt[q_idx])
        ys = torch.tensor([0] * k_shot + [1] * k_shot, device=DEVICE)
        yq = torch.tensor([0] * q_n + [1] * q_n, device=DEVICE)

        protos = []
        for c in (0, 1):
            zc = zs[ys == c]
            if proto_mixup and zc.size(0) >= 2:
                aug = [zc]
                for _ in range(3):
                    ii = torch.randint(0, zc.size(0), (zc.size(0),), device=DEVICE)
                    jj = torch.randint(0, zc.size(0), (zc.size(0),), device=DEVICE)
                    lam = float(rng.beta(0.4, 0.4))
                    aug.append(lam * zc[ii] + (1.0 - lam) * zc[jj])
                protos.append(torch.cat(aug, dim=0).mean(dim=0))
            else:
                protos.append(zc.mean(dim=0))
        protos = torch.stack(protos, dim=0)
        d2 = ((zq[:, None, :] - protos[None, :, :]) ** 2).sum(dim=2)
        loss = F.cross_entropy(-d2, yq)

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(enc.parameters(), 2.0)
        opt.step()

        if ep % 15 == 0 or ep == episodes:
            enc.eval()
            with torch.no_grad():
                z_tr_all = encode_np(enc, Xtr)
                z_va_all = encode_np(enc, Xva)
                p_va, _ = prototypical_logits_np(z_tr_all, ytr, z_va_all, proto_mixup=proto_mixup, rng=rng)
                va_auc = roc_auc_score(yva, p_va)
                if va_auc > best_auc:
                    best_auc = va_auc
                    best_state = copy.deepcopy(enc.state_dict())

    enc.load_state_dict(best_state)
    enc.eval()
    return enc


class GSCNN(nn.Module):
    def __init__(self, in_len: int):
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

    def forward(self, x):

        h = self.conv(x.unsqueeze(1))
        return self.head(h).squeeze(1)


def run_gscnn(Xtr, ytr, Xva, yva, Xte, seed=42, epochs=25):
    set_seed(seed)
    import copy
    model = GSCNN(Xtr.shape[1]).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    Xt = torch.from_numpy(Xtr).to(DEVICE)
    yt = torch.from_numpy(ytr.astype(np.float32)).to(DEVICE)
    Xv = torch.from_numpy(Xva).to(DEVICE)
    best_auc, best_state = -1.0, copy.deepcopy(model.state_dict())

    for _ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xtr), device=DEVICE)
        for s in range(0, len(Xtr), 64):
            xb = Xt[perm[s:s + 64]]
            yb = yt[perm[s:s + 64]]

            mask = (torch.rand_like(xb) > 0.1).float()
            logits = model(xb * mask)
            loss = F.binary_cross_entropy_with_logits(logits, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            pv = torch.sigmoid(model(Xv)).cpu().numpy()
            auc = roc_auc_score(yva, pv)
            if auc > best_auc:
                best_auc = auc
                best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        p_va = torch.sigmoid(model(Xv)).cpu().numpy()
        p_te = torch.sigmoid(model(torch.from_numpy(Xte).to(DEVICE))).cpu().numpy()
    return p_va, p_te


class SampleGCN(nn.Module):
    def __init__(self, in_dim: int, hid: int = 256):
        super().__init__()
        self.lin1 = nn.Linear(in_dim, hid)
        self.bn1 = nn.LayerNorm(hid)
        self.lin2 = nn.Linear(hid, 64)
        self.bn2 = nn.LayerNorm(64)
        self.out = nn.Linear(64, 1)

    def forward(self, x, adj):
        h = F.gelu(self.bn1(adj @ self.lin1(x)))
        h = F.dropout(h, p=0.3, training=self.training)
        h = F.gelu(self.bn2(adj @ self.lin2(h)))
        return self.out(h).squeeze(1)


def build_knn_adj(X_all: np.ndarray, k: int = 10) -> torch.Tensor:

    Xt = torch.from_numpy(X_all).to(DEVICE)
    Xn = F.normalize(Xt, dim=1)
    sim = Xn @ Xn.t()
    N = sim.size(0)
    vals, idx = torch.topk(sim, k=min(k + 1, N), dim=1)
    A = torch.zeros((N, N), device=DEVICE)
    A.scatter_(1, idx, torch.clamp(vals, min=0.0))
    A = 0.5 * (A + A.t()) + torch.eye(N, device=DEVICE)
    deg = A.sum(dim=1).clamp_min(1e-6).pow(-0.5)
    return deg[:, None] * A * deg[None, :]


def run_sample_gcn(Xtr, ytr, Xva, yva, Xte, seed=42, epochs=80):
    set_seed(seed)
    import copy


    Ntr, Nva, Nte = len(Xtr), len(Xva), len(Xte)
    X_all = np.vstack([Xtr, Xva, Xte])
    adj = build_knn_adj(X_all, k=10)
    Xt_all = torch.from_numpy(X_all).to(DEVICE)
    yt = torch.from_numpy(ytr.astype(np.float32)).to(DEVICE)

    model = SampleGCN(Xtr.shape[1], hid=256).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    best_auc, best_state = -1.0, copy.deepcopy(model.state_dict())

    for _ep in range(epochs):
        model.train()
        logits = model(Xt_all, adj)
        loss = F.binary_cross_entropy_with_logits(logits[:Ntr], yt)
        opt.zero_grad()
        loss.backward()
        opt.step()

        model.eval()
        with torch.no_grad():
            lv = model(Xt_all, adj)[Ntr:Ntr + Nva]
            auc = roc_auc_score(yva, torch.sigmoid(lv).cpu().numpy())
            if auc > best_auc:
                best_auc = auc
                best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        logits = model(Xt_all, adj)
        p_va = torch.sigmoid(logits[Ntr:Ntr + Nva]).cpu().numpy()
        p_te = torch.sigmoid(logits[Ntr + Nva:]).cpu().numpy()
    return p_va, p_te


def run_genograph_gcl(Xtr, ytr, Xva, yva, Xte, seed=42, epochs=40):
    set_seed(seed)
    Ntr, Nva, Nte = len(Xtr), len(Xva), len(Xte)
    X_all = np.vstack([Xtr, Xva, Xte])
    adj = build_knn_adj(X_all, k=10)
    Xt_all = torch.from_numpy(X_all).to(DEVICE)


    enc = nn.Sequential(nn.Linear(Xtr.shape[1], 256), nn.LayerNorm(256), nn.GELU()).to(DEVICE)
    proj = ProjectionHead(256, 128).to(DEVICE)
    opt = torch.optim.AdamW(list(enc.parameters()) + list(proj.parameters()), lr=1e-3, weight_decay=1e-3)

    adj_tr = build_knn_adj(Xtr, k=10)
    Xt_tr = torch.from_numpy(Xtr).to(DEVICE)
    for _ep in range(epochs):
        enc.train()
        proj.train()
        x1 = Xt_tr * (torch.rand_like(Xt_tr) > 0.2).float()
        x2 = Xt_tr * (torch.rand_like(Xt_tr) > 0.2).float()
        h1 = adj_tr @ enc(x1)
        h2 = adj_tr @ enc(x2)

        idx = torch.randperm(Ntr, device=DEVICE)[:min(128, Ntr)]
        loss = nt_xent_loss(proj(h1[idx]), proj(h2[idx]), temperature=0.2)
        opt.zero_grad()
        loss.backward()
        opt.step()

    enc.eval()
    with torch.no_grad():
        H_all = (adj @ enc(Xt_all)).cpu().numpy()
    Htr, Hva, Hte = H_all[:Ntr], H_all[Ntr:Ntr + Nva], H_all[Ntr + Nva:]
    sc = StandardScaler().fit(Htr)
    best_c, best_auc = 1.0, -1.0
    for c in (0.01, 0.1, 1.0, 10.0):
        clf = LogisticRegression(C=c, max_iter=1000).fit(sc.transform(Htr), ytr)
        auc = roc_auc_score(yva, clf.predict_proba(sc.transform(Hva))[:, 1])
        if auc > best_auc:
            best_auc, best_c = auc, c
    clf = LogisticRegression(C=best_c, max_iter=1000).fit(sc.transform(Htr), ytr)
    return clf.predict_proba(sc.transform(Hva))[:, 1], clf.predict_proba(sc.transform(Hte))[:, 1]


def run_elasticnet(Xtr, ytr, Xva, yva, Xte, seed=42):
    best_cfg, best_auc, best_clf = None, -1.0, None
    for alpha in (1e-3, 1e-2, 1e-1, 1.0):
        for l1_ratio in (0.15, 0.5):
            clf = SGDClassifier(
                loss="log_loss", penalty="elasticnet", alpha=alpha, l1_ratio=l1_ratio,
                max_iter=200, tol=1e-3, random_state=seed
            )
            clf.fit(Xtr, ytr)
            pv = clf.predict_proba(Xva)[:, 1]
            auc = roc_auc_score(yva, pv)
            if auc > best_auc:
                best_auc, best_cfg, best_clf = auc, (alpha, l1_ratio), clf
    return best_clf.predict_proba(Xva)[:, 1], best_clf.predict_proba(Xte)[:, 1]


def run_random_forest(Xtr, ytr, Xva, yva, Xte, seed=42):
    best_auc, best_clf = -1.0, None
    for md in (6, 12, None):
        clf = RandomForestClassifier(
            n_estimators=300, max_depth=md, max_features="sqrt",
            min_samples_leaf=3, n_jobs=-1, random_state=seed
        )
        clf.fit(Xtr, ytr)
        pv = clf.predict_proba(Xva)[:, 1]
        auc = roc_auc_score(yva, pv)
        if auc > best_auc:
            best_auc, best_clf = auc, clf
    return best_clf.predict_proba(Xva)[:, 1], best_clf.predict_proba(Xte)[:, 1]


def combine_with_pcs(score_va, yva, score_te, PC_va, PC_te):


    sc = StandardScaler().fit(np.column_stack([score_va, PC_va]))
    X_v = sc.transform(np.column_stack([score_va, PC_va]))
    X_t = sc.transform(np.column_stack([score_te, PC_te]))
    clf = LogisticRegression(C=0.5, max_iter=1000).fit(X_v, yva)
    return clf.predict_proba(X_t)[:, 1]


def run_ct_prs_plus_pcs(X_qc_memmap, clumped_idx, clumped_p, clumped_b,
                        tr_idx, va_idx, te_idx, y, pcs10):

    p_grid = [1e-5, 1e-4, 5e-4, 1e-3, 5e-3, 1e-2, 5e-2, 0.1, 0.5]

    X_cl = X_qc_memmap[:, clumped_idx].astype(np.float32)
    X_cl_tr = X_cl[tr_idx]
    X_cl_tr[X_cl_tr < 0] = np.nan
    mu = np.nanmean(X_cl_tr, axis=0)
    mu = np.where(np.isnan(mu), 0.0, mu)

    def get_imp(idxs):
        A = X_cl[idxs].copy()
        m = A < 0
        if m.any():
            A[m] = np.take(mu, np.where(m)[1])
        return A

    Atr, Ava, Ate = get_imp(tr_idx), get_imp(va_idx), get_imp(te_idx)

    best_auc, best_pt, best_n = -1.0, 1e-3, 0
    best_prs = None
    for pt in p_grid:
        mask = clumped_p <= pt
        if mask.sum() < 1:
            continue
        w = clumped_b[mask]
        prs_tr = Atr[:, mask] @ w
        prs_va = Ava[:, mask] @ w
        prs_te = Ate[:, mask] @ w

        m_p, s_p = prs_tr.mean(), prs_tr.std() + 1e-8
        prs_tr_s = (prs_tr - m_p) / s_p
        prs_va_s = (prs_va - m_p) / s_p
        prs_te_s = (prs_te - m_p) / s_p
        auc_va = roc_auc_score(y[va_idx], prs_va_s)
        if auc_va > best_auc:
            best_auc = auc_va
            best_pt = pt
            best_n = int(mask.sum())
            best_prs = (prs_tr_s, prs_va_s, prs_te_s)

    prs_tr_s, prs_va_s, prs_te_s = best_prs

    clf_only = LogisticRegression(C=1.0).fit(prs_tr_s[:, None], y[tr_idx])
    prob_only = clf_only.predict_proba(prs_te_s[:, None])[:, 1]


    sc_pc = StandardScaler().fit(pcs10[tr_idx])
    Xtr_comb = np.column_stack([prs_tr_s, sc_pc.transform(pcs10[tr_idx])])
    Xte_comb = np.column_stack([prs_te_s, sc_pc.transform(pcs10[te_idx])])
    clf_comb = LogisticRegression(C=1.0, max_iter=1000).fit(Xtr_comb, y[tr_idx])
    prob_comb = clf_comb.predict_proba(Xte_comb)[:, 1]
    return prob_only, prob_comb, best_pt, best_n


def compute_proto_grad_x_input(encoder: nn.Module, X_sup: np.ndarray, y_sup: np.ndarray,
                               X_eval: np.ndarray, proto_mixup: bool = True, seed: int = 42) -> np.ndarray:

    encoder.eval()
    rng = np.random.default_rng(seed)
    with torch.no_grad():
        Zs = encode_np(encoder, X_sup)
    protos = []
    for c in (0, 1):
        zc = Zs[y_sup == c]
        if proto_mixup and len(zc) >= 2:
            aug = [zc]
            for _ in range(3):
                ii = rng.integers(0, len(zc), size=len(zc))
                jj = rng.integers(0, len(zc), size=len(zc))
                lam = float(rng.beta(0.4, 0.4))
                aug.append(lam * zc[ii] + (1.0 - lam) * zc[jj])
            protos.append(np.concatenate(aug, axis=0).mean(axis=0))
        else:
            protos.append(zc.mean(axis=0))
    p0 = torch.from_numpy(protos[0]).float().to(DEVICE)
    p1 = torch.from_numpy(protos[1]).float().to(DEVICE)

    attr_sum = np.zeros(X_eval.shape[1], dtype=np.float64)
    bs = 64
    for s in range(0, len(X_eval), bs):
        xb = torch.from_numpy(X_eval[s:s + bs]).float().to(DEVICE).requires_grad_(True)
        z = encoder(xb)
        d0 = ((z - p0[None, :]) ** 2).sum(dim=1)
        d1 = ((z - p1[None, :]) ** 2).sum(dim=1)
        log_odds = d0 - d1
        log_odds.sum().backward()
        gxi = (xb.grad * xb).abs().detach().cpu().numpy()
        attr_sum += gxi.sum(axis=0)
    return (attr_sum / len(X_eval)).astype(np.float64)


def run_stability_attribution(X_panel: np.ndarray, y: np.ndarray, snp_ids: np.ndarray,
                              pcs10: np.ndarray, residualize: bool,
                              B: int = 20, top_n: int = 100, delta: float = 0.60,
                              label_name: str = "Unadj_Top50k"):

    N, K = X_panel.shape
    counts = np.zeros(K, dtype=np.int64)
    imp_sum = np.zeros(K, dtype=np.float64)
    rng = np.random.default_rng(42)

    for b in range(B):
        sd_b = 1000 + b
        tr_idx, te_idx = train_test_split(np.arange(N), test_size=0.2, random_state=sd_b, stratify=y)
        Xtr, _, Xte = impute_and_scale_split(X_panel, tr_idx, te_idx, te_idx)
        if residualize:
            Xtr, _, Xte = residualize_split_on_pcs(Xtr, Xte, Xte, pcs10[tr_idx], pcs10[te_idx], pcs10[te_idx])

        mcae = train_mcae(Xtr, epochs=25, batch_size=64, lr=1e-3, mask_prob=0.3, w_recon=1.0, w_contrast=0.1, seed=sd_b)
        enc_ft = finetune_prototypical(mcae.encoder, Xtr, y[tr_idx], Xte, y[te_idx], k_shot=5, episodes=60, seed=sd_b)
        imp = compute_proto_grad_x_input(enc_ft, Xtr, y[tr_idx], Xte, proto_mixup=True, seed=sd_b)
        imp_sum += imp
        top_idx = np.argsort(-imp)[:top_n]
        counts[top_idx] += 1

    stab = counts / float(B)
    mean_imp = imp_sum / float(B)
    df = pd.DataFrame({
        "SNP": snp_ids,
        "Mean_Importance": mean_imp,
        "Stability_Score": stab,
        "Selected_delta_0.60": stab >= delta,
    }).sort_values(["Stability_Score", "Mean_Importance"], ascending=[False, False]).reset_index(drop=True)
    df["Rank"] = np.arange(1, len(df) + 1)
    df.to_csv(os.path.join(ATTR_DIR, f"attribution_stability_{label_name}.csv"), index=False)
    return df


def main():
    t_start = time.time()
    print(f"[INIT] Running real revision experiments on device={DEVICE}, seeds={SEEDS}")


    y_all = np.load(os.path.join(PREPARED_DIR, "y.npy")).astype(int)
    cohort = pd.read_csv(os.path.join(DIAG_DIR, "cohort_with_pcs_ancestry_kinship.csv"))
    unrelated_mask = np.load(os.path.join(DIAG_DIR, "unrelated_mask.npy")).astype(bool)
    pcs_gw = np.load(os.path.join(FEAT_DIR, "pcs_genomewide_ldpruned_20.npy"))[:, :10]
    is_omni_all = cohort["Platform"].str.contains("OmniExpress").astype(int).to_numpy()
    is_male_all = (cohort["inferred_sex"] == "Male").astype(int).to_numpy()
    is_eur_all = (cohort["inferred_ancestry_group"] == "Majority_EUR_like").astype(bool).to_numpy()


    qc_meta = pd.read_csv(os.path.join(FEAT_DIR, "qc_auto_meta.csv"))
    N_all = len(y_all)
    M_qc = len(qc_meta)
    X_qc = np.memmap(os.path.join(FEAT_DIR, "X_qc_auto_int8.dat"), dtype=np.int8, mode="r", shape=(N_all, M_qc))


    X_orig50k_all = np.array(np.memmap(os.path.join(PREPARED_DIR, "X_int8.dat"), dtype=np.int8, mode="r", shape=(N_all, 50000)))
    orig50k_snps = np.load(os.path.join(PREPARED_DIR, "selected_snp_ids.npy"), allow_pickle=True).astype(str)


    idx_ldp50k = np.load(os.path.join(FEAT_DIR, "panelB_ldpruned_top50k_idx.npy"))
    idx_pcres50k = np.load(os.path.join(FEAT_DIR, "panelC_pcresid_top50k_idx.npy"))
    idx_both50k = np.load(os.path.join(FEAT_DIR, "panelD_ldpruned_pcresid_top50k_idx.npy"))

    X_ldp50k_all = np.array(X_qc[:, idx_ldp50k])
    X_pcres50k_all = np.array(X_qc[:, idx_pcres50k])
    X_both50k_all = np.array(X_qc[:, idx_both50k])


    unrel_idx = np.where(unrelated_mask)[0]
    y_u = y_all[unrel_idx]
    pcs_u = pcs_gw[unrel_idx]
    N_u = len(unrel_idx)
    print(f"[DATA] Full N={N_all}, Unrelated (KING<0.0442) N={N_u} (AD={y_u.sum()}, CN={(y_u==0).sum()})")


    print("\n=== PART 1: MAIN BENCHMARKS (5 SEEDS, 60/20/20, UNRELATED N=1146) ===")
    seed_rows = []

    regimes = [
        ("Unadj_Top50k_All1154", X_orig50k_all, y_all, pcs_gw, False, False, np.arange(N_all)),
        ("Unadj_Top50k_Unrel1146", X_orig50k_all[unrel_idx], y_u, pcs_u, False, False, unrel_idx),
        ("PCResid_Top50k_Unrel1146", X_pcres50k_all[unrel_idx], y_u, pcs_u, True, False, unrel_idx),
        ("LDPruned_Top50k_Unrel1146", X_ldp50k_all[unrel_idx], y_u, pcs_u, False, False, unrel_idx),
        ("LDPruned_PCResid_Top50k_Unrel1146", X_both50k_all[unrel_idx], y_u, pcs_u, True, False, unrel_idx),
    ]

    for reg_name, X_mat, y_vec, pc_mat, do_resid, _, global_map in regimes:
        print(f"\n--- Regime: {reg_name} (N={len(y_vec)}, K={X_mat.shape[1]}, resid={do_resid}) ---")
        for seed in SEEDS:
            tr_i, va_i, te_i = split_60_20_20(len(y_vec), y_vec, seed)
            Xtr, Xva, Xte = impute_and_scale_split(X_mat, tr_i, va_i, te_i)
            if do_resid:
                Xtr, Xva, Xte = residualize_split_on_pcs(Xtr, Xva, Xte, pc_mat[tr_i], pc_mat[va_i], pc_mat[te_i])

            ytr, yva, yte = y_vec[tr_i], y_vec[va_i], y_vec[te_i]
            PCtr, PCva, PCte = pc_mat[tr_i], pc_mat[va_i], pc_mat[te_i]


            if reg_name in ("Unadj_Top50k_All1154", "Unadj_Top50k_Unrel1146"):
                sc_p = StandardScaler().fit(PCtr)
                clf_pc = LogisticRegression(C=1.0, max_iter=1000).fit(sc_p.transform(PCtr), ytr)
                p_pc = clf_pc.predict_proba(sc_p.transform(PCte))[:, 1]
                m = compute_metrics(yte, p_pc)
                seed_rows.append({"Regime": reg_name, "Model": "PC_Only_Logistic (Top-10 PCs)", "Seed": seed, **m})


            mcae = train_mcae(Xtr, epochs=50, batch_size=64, lr=1e-3, mask_prob=0.3, w_recon=1.0, w_contrast=0.1, seed=seed)
            Ztr = encode_np(mcae.encoder, Xtr)
            Zva = encode_np(mcae.encoder, Xva)
            Zte = encode_np(mcae.encoder, Xte)

            m_fs = eval_episodic_fewshot(Zte, yte, k_shot=5, q_query=20, episodes=200, proto_mixup=True, seed=seed)
            seed_rows.append({"Regime": reg_name, "Model": "SNP-FEFL (Frozen MCAE, K=5 Episodic)", "Seed": seed, **m_fs})


            p_va_frz, l_va_frz = prototypical_logits_np(Ztr, ytr, Zva, proto_mixup=True, rng=np.random.default_rng(seed))
            p_te_frz, l_te_frz = prototypical_logits_np(Ztr, ytr, Zte, proto_mixup=True, rng=np.random.default_rng(seed))
            seed_rows.append({"Regime": reg_name, "Model": "SNP-FEFL (Frozen MCAE, Full-Support)", "Seed": seed, **compute_metrics(yte, p_te_frz)})


            p_te_frz_pc = combine_with_pcs(l_va_frz, yva, l_te_frz, PCva, PCte)
            seed_rows.append({"Regime": reg_name, "Model": "SNP-FEFL (Frozen + Top-10 PC Cov)", "Seed": seed, **compute_metrics(yte, p_te_frz_pc)})


            enc_ft = finetune_prototypical(mcae.encoder, Xtr, ytr, Xva, yva, k_shot=5, episodes=120, proto_mixup=True, seed=seed)
            Ztr_ft = encode_np(enc_ft, Xtr)
            Zva_ft = encode_np(enc_ft, Xva)
            Zte_ft = encode_np(enc_ft, Xte)
            m_ft_fs = eval_episodic_fewshot(Zte_ft, yte, k_shot=5, q_query=20, episodes=200, proto_mixup=True, seed=seed)
            seed_rows.append({"Regime": reg_name, "Model": "SNP-FEFL-FT (Episodic K=5)", "Seed": seed, **m_ft_fs})

            p_va_ft, l_va_ft = prototypical_logits_np(Ztr_ft, ytr, Zva_ft, proto_mixup=True, rng=np.random.default_rng(seed))
            p_te_ft, l_te_ft = prototypical_logits_np(Ztr_ft, ytr, Zte_ft, proto_mixup=True, rng=np.random.default_rng(seed))
            seed_rows.append({"Regime": reg_name, "Model": "SNP-FEFL-FT (Full-Support)", "Seed": seed, **compute_metrics(yte, p_te_ft)})

            p_te_ft_pc = combine_with_pcs(l_va_ft, yva, l_te_ft, PCva, PCte)
            seed_rows.append({"Regime": reg_name, "Model": "SNP-FEFL-FT (+ Top-10 PC Cov)", "Seed": seed, **compute_metrics(yte, p_te_ft_pc)})


            if reg_name in ("Unadj_Top50k_Unrel1146", "PCResid_Top50k_Unrel1146", "LDPruned_PCResid_Top50k_Unrel1146"):

                pv_en, pt_en = run_elasticnet(Xtr, ytr, Xva, yva, Xte, seed=seed)
                seed_rows.append({"Regime": reg_name, "Model": "ElasticNet Logistic", "Seed": seed, **compute_metrics(yte, pt_en)})
                pt_en_pc = combine_with_pcs(pv_en, yva, pt_en, PCva, PCte)
                seed_rows.append({"Regime": reg_name, "Model": "ElasticNet Logistic (+ PC Cov)", "Seed": seed, **compute_metrics(yte, pt_en_pc)})


                pv_rf, pt_rf = run_random_forest(Xtr, ytr, Xva, yva, Xte, seed=seed)
                seed_rows.append({"Regime": reg_name, "Model": "Random Forest", "Seed": seed, **compute_metrics(yte, pt_rf)})


                pv_cnn, pt_cnn = run_gscnn(Xtr, ytr, Xva, yva, Xte, seed=seed, epochs=25)
                seed_rows.append({"Regime": reg_name, "Model": "GSCNN", "Seed": seed, **compute_metrics(yte, pt_cnn)})


                pv_gcn, pt_gcn = run_sample_gcn(Xtr, ytr, Xva, yva, Xte, seed=seed, epochs=80)
                seed_rows.append({"Regime": reg_name, "Model": "Hamed et al. (GCN-Adapted)", "Seed": seed, **compute_metrics(yte, pt_gcn)})


                pv_gcl, pt_gcl = run_genograph_gcl(Xtr, ytr, Xva, yva, Xte, seed=seed, epochs=40)
                seed_rows.append({"Regime": reg_name, "Model": "GenoGraph (GCL-Adapted)", "Seed": seed, **compute_metrics(yte, pt_gcl)})

            print(f"  seed={seed}: Frozen_K5 AUC={m_fs['AUC']:.4f} | FT_Full AUC={compute_metrics(yte, p_te_ft)['AUC']:.4f} | FT+PC AUC={compute_metrics(yte, p_te_ft_pc)['AUC']:.4f}")


    print("\n=== PART 2: LEAK-FREE GWAS LD-CLUMPING (C+T PRS + CLUMPED MODELS, 5 SEEDS) ===")
    clump_top_snps_per_seed = []
    for seed in SEEDS:
        tr_u, va_u, te_u = split_60_20_20(N_u, y_u, seed)
        tr_g, va_g, te_g = unrel_idx[tr_u], unrel_idx[va_u], unrel_idx[te_u]

        clumped_idx, clumped_p, clumped_b, all_p = fast_train_gwas_clump(
            X_qc, qc_meta, y_all, pcs_gw, tr_g, window_kb=500, r2_thresh=0.2, max_candidates=25000
        )

        top20_c = qc_meta.iloc[clumped_idx[:20]][["SNP", "Chr", "_pos"]].copy()
        top20_c["GWAS_p"] = clumped_p[:20]
        top20_c["GWAS_beta"] = clumped_b[:20]
        top20_c["Seed"] = seed
        clump_top_snps_per_seed.append(top20_c)


        p_prs_only, p_prs_pc, best_pt, best_n = run_ct_prs_plus_pcs(
            X_qc, clumped_idx, clumped_p, clumped_b, tr_g, va_g, te_g, y_all, pcs_gw
        )
        seed_rows.append({"Regime": "LDClumped_TrainGWAS_Unrel1146", "Model": "LD-Aware C+T PRS (Only)", "Seed": seed,
                          **compute_metrics(y_all[te_g], p_prs_only)})
        seed_rows.append({"Regime": "LDClumped_TrainGWAS_Unrel1146", "Model": "LD-Aware C+T PRS (+ Top-10 PCs)", "Seed": seed,
                          **compute_metrics(y_all[te_g], p_prs_pc)})


        k_cl = min(2000, len(clumped_idx))
        X_cl_mat = np.array(X_qc[unrel_idx][:, clumped_idx[:k_cl]])
        Xtr, Xva, Xte = impute_and_scale_split(X_cl_mat, tr_u, va_u, te_u)
        Xtr, Xva, Xte = residualize_split_on_pcs(Xtr, Xva, Xte, pcs_u[tr_u], pcs_u[va_u], pcs_u[te_u])
        ytr, yva, yte = y_u[tr_u], y_u[va_u], y_u[te_u]

        pv_en, pt_en = run_elasticnet(Xtr, ytr, Xva, yva, Xte, seed=seed)
        seed_rows.append({"Regime": "LDClumped_2k_PCResid_Unrel1146", "Model": "ElasticNet Logistic", "Seed": seed, **compute_metrics(yte, pt_en)})

        pv_rf, pt_rf = run_random_forest(Xtr, ytr, Xva, yva, Xte, seed=seed)
        seed_rows.append({"Regime": "LDClumped_2k_PCResid_Unrel1146", "Model": "Random Forest", "Seed": seed, **compute_metrics(yte, pt_rf)})

        mcae = train_mcae(Xtr, epochs=50, batch_size=64, lr=1e-3, mask_prob=0.3, w_recon=1.0, w_contrast=0.1, seed=seed)
        Zte_c = encode_np(mcae.encoder, Xte)
        m_fs_c = eval_episodic_fewshot(Zte_c, yte, k_shot=5, q_query=20, episodes=200, proto_mixup=True, seed=seed)
        seed_rows.append({"Regime": "LDClumped_2k_PCResid_Unrel1146", "Model": "SNP-FEFL (Frozen MCAE, K=5 Episodic)", "Seed": seed, **m_fs_c})

        enc_ft = finetune_prototypical(mcae.encoder, Xtr, ytr, Xva, yva, k_shot=5, episodes=120, proto_mixup=True, seed=seed)
        Ztr_ft, Zva_ft, Zte_ft = encode_np(enc_ft, Xtr), encode_np(enc_ft, Xva), encode_np(enc_ft, Xte)
        p_va_ft, l_va_ft = prototypical_logits_np(Ztr_ft, ytr, Zva_ft, proto_mixup=True, rng=np.random.default_rng(seed))
        p_te_ft, l_te_ft = prototypical_logits_np(Ztr_ft, ytr, Zte_ft, proto_mixup=True, rng=np.random.default_rng(seed))
        seed_rows.append({"Regime": "LDClumped_2k_PCResid_Unrel1146", "Model": "SNP-FEFL-FT (Full-Support)", "Seed": seed, **compute_metrics(yte, p_te_ft)})
        p_te_ft_pc = combine_with_pcs(l_va_ft, yva, l_te_ft, pcs_u[va_u], pcs_u[te_u])
        seed_rows.append({"Regime": "LDClumped_2k_PCResid_Unrel1146", "Model": "SNP-FEFL-FT (+ Top-10 PC Cov)", "Seed": seed, **compute_metrics(yte, p_te_ft_pc)})

        print(f"  seed={seed}: C+T PRS+PC (pt={best_pt}, n={best_n}) AUC={roc_auc_score(y_all[te_g], p_prs_pc):.4f} | "
              f"Clumped2k EN AUC={roc_auc_score(yte, pt_en):.4f} | SNP-FEFL-FT+PC AUC={roc_auc_score(yte, p_te_ft_pc):.4f}")

    pd.concat(clump_top_snps_per_seed, ignore_index=True).to_csv(
        os.path.join(ATTR_DIR, "train_gwas_ldclumped_top20_by_seed.csv"), index=False
    )

    df_bench = pd.DataFrame(seed_rows)
    df_bench.to_csv(os.path.join(BENCH_DIR, "main_benchmarks_5seeds.csv"), index=False)


    sum_rows = []
    for (reg, mod), grp in df_bench.groupby(["Regime", "Model"], sort=False):
        s = summarize_seed_metrics(grp[["ACC", "AUC", "F1"]].to_dict(orient="records"))
        sum_rows.append({"Regime": reg, "Model": mod, "n_seeds": len(grp), **s})
    df_bench_sum = pd.DataFrame(sum_rows)
    df_bench_sum.to_csv(os.path.join(BENCH_DIR, "main_benchmarks_summary.csv"), index=False)


    print("\n=== PART 3: ABLATION STUDY + PERMUTATION NULL (5 SEEDS) ===")
    ablation_rows = []
    abl_regimes = [
        ("Unadj_Top50k_Unrel1146", X_orig50k_all[unrel_idx], False),
        ("LDPruned_PCResid_Top50k_Unrel1146", X_both50k_all[unrel_idx], True),
    ]
    abl_variants = [
        ("w/o CL", 1.0, 0.0, True, False),
        ("w/o MR", 0.0, 0.1, True, False),
        ("w/o Mixup", 1.0, 0.1, False, False),
        ("SNP-FEFL (Full)", 1.0, 0.1, True, False),
        ("Permutation Null", 1.0, 0.1, True, True),
    ]
    for reg_name, X_mat, do_resid in abl_regimes:
        for seed in SEEDS:
            tr_i, va_i, te_i = split_60_20_20(N_u, y_u, seed)
            Xtr, Xva, Xte = impute_and_scale_split(X_mat, tr_i, va_i, te_i)
            if do_resid:
                Xtr, Xva, Xte = residualize_split_on_pcs(Xtr, Xva, Xte, pcs_u[tr_i], pcs_u[va_i], pcs_u[te_i])
            ytr, yva, yte = y_u[tr_i], y_u[va_i], y_u[te_i]
            for v_name, wr, wc, use_mix, perm_y in abl_variants:
                ytr_use = np.random.default_rng(seed + 999).permutation(ytr) if perm_y else ytr
                mcae = train_mcae(Xtr, epochs=40, batch_size=64, lr=1e-3, mask_prob=0.3, w_recon=wr, w_contrast=wc, seed=seed)
                Zte = encode_np(mcae.encoder, Xte)
                m_fs = eval_episodic_fewshot(Zte, yte, k_shot=5, q_query=20, episodes=200, proto_mixup=use_mix, seed=seed)
                enc_ft = finetune_prototypical(mcae.encoder, Xtr, ytr_use, Xva, yva, k_shot=5, episodes=100, proto_mixup=use_mix, seed=seed)
                p_te_ft, _ = prototypical_logits_np(encode_np(enc_ft, Xtr), ytr_use, encode_np(enc_ft, Xte),
                                                    proto_mixup=use_mix, rng=np.random.default_rng(seed))
                m_ft = compute_metrics(yte, p_te_ft)
                ablation_rows.append({"Regime": reg_name, "Variant": v_name, "EvalMode": "Frozen_K5", "Seed": seed, **m_fs})
                ablation_rows.append({"Regime": reg_name, "Variant": v_name, "EvalMode": "Finetuned_Full", "Seed": seed, **m_ft})

    df_abl = pd.DataFrame(ablation_rows)
    df_abl.to_csv(os.path.join(BENCH_DIR, "ablation_5seeds.csv"), index=False)
    abl_sum = []
    for (reg, mode, var), grp in df_abl.groupby(["Regime", "EvalMode", "Variant"], sort=False):
        s = summarize_seed_metrics(grp[["ACC", "AUC", "F1"]].to_dict(orient="records"))
        abl_sum.append({"Regime": reg, "EvalMode": mode, "Variant": var, "n_seeds": len(grp), **s})
    pd.DataFrame(abl_sum).to_csv(os.path.join(BENCH_DIR, "ablation_summary.csv"), index=False)


    print("\n=== PART 4: K-SHOT & TOP-M SNP SENSITIVITY (5 SEEDS) ===")
    kshot_rows = []
    for seed in SEEDS:
        tr_i, va_i, te_i = split_60_20_20(N_u, y_u, seed)
        Xtr, Xva, Xte = impute_and_scale_split(X_both50k_all[unrel_idx], tr_i, va_i, te_i)
        Xtr, Xva, Xte = residualize_split_on_pcs(Xtr, Xva, Xte, pcs_u[tr_i], pcs_u[va_i], pcs_u[te_i])
        mcae = train_mcae(Xtr, epochs=40, batch_size=64, lr=1e-3, mask_prob=0.3, w_recon=1.0, w_contrast=0.1, seed=seed)
        Zte = encode_np(mcae.encoder, Xte)
        enc_ft = finetune_prototypical(mcae.encoder, Xtr, y_u[tr_i], Xva, y_u[va_i], k_shot=5, episodes=100, proto_mixup=True, seed=seed)
        Zte_ft = encode_np(enc_ft, Xte)
        for ks in (1, 5, 10, 20, 50):
            m1 = eval_episodic_fewshot(Zte, y_u[te_i], k_shot=ks, q_query=20, episodes=200, proto_mixup=True, seed=seed)
            m2 = eval_episodic_fewshot(Zte_ft, y_u[te_i], k_shot=ks, q_query=20, episodes=200, proto_mixup=True, seed=seed)
            kshot_rows.append({"K_shot": ks, "EvalMode": "Frozen_MCAE", "Seed": seed, **m1})
            kshot_rows.append({"K_shot": ks, "EvalMode": "Finetuned_Proto", "Seed": seed, **m2})
    df_ks = pd.DataFrame(kshot_rows)
    df_ks.to_csv(os.path.join(BENCH_DIR, "kshot_sensitivity_5seeds.csv"), index=False)
    ks_sum = []
    for (mode, ks), grp in df_ks.groupby(["EvalMode", "K_shot"]):
        ks_sum.append({"EvalMode": mode, "K_shot": ks, **summarize_seed_metrics(grp[["ACC", "AUC", "F1"]].to_dict(orient="records"))})
    pd.DataFrame(ks_sum).to_csv(os.path.join(BENCH_DIR, "kshot_sensitivity_summary.csv"), index=False)


    prune_mask = np.load(os.path.join(FEAT_DIR, "ld_pruned_mask_317k.npy"))
    pruned_idx = np.where(prune_mask)[0]

    var_pruned = qc_meta["var"].to_numpy()[pruned_idx]
    order_p = pruned_idx[np.argsort(-var_pruned)]

    topm_rows = []
    for M_sel in (10000, 30000, 50000, 70000, 90000):
        idx_m = np.sort(order_p[:M_sel])
        Xm = np.array(X_qc[unrel_idx][:, idx_m])
        for seed in SEEDS:
            tr_i, va_i, te_i = split_60_20_20(N_u, y_u, seed)
            Xtr, Xva, Xte = impute_and_scale_split(Xm, tr_i, va_i, te_i)
            Xtr, Xva, Xte = residualize_split_on_pcs(Xtr, Xva, Xte, pcs_u[tr_i], pcs_u[va_i], pcs_u[te_i])
            mcae = train_mcae(Xtr, epochs=35, batch_size=64, lr=1e-3, mask_prob=0.3, w_recon=1.0, w_contrast=0.1, seed=seed)
            Zte = encode_np(mcae.encoder, Xte)
            m_fs = eval_episodic_fewshot(Zte, y_u[te_i], k_shot=5, q_query=20, episodes=200, proto_mixup=True, seed=seed)
            enc_ft = finetune_prototypical(mcae.encoder, Xtr, y_u[tr_i], Xva, y_u[va_i], k_shot=5, episodes=90, proto_mixup=True, seed=seed)
            p_te, _ = prototypical_logits_np(encode_np(enc_ft, Xtr), y_u[tr_i], encode_np(enc_ft, Xte), proto_mixup=True, rng=np.random.default_rng(seed))
            topm_rows.append({"TopM_SNPs": M_sel, "EvalMode": "Frozen_K5", "Seed": seed, **m_fs})
            topm_rows.append({"TopM_SNPs": M_sel, "EvalMode": "Finetuned_Full", "Seed": seed, **compute_metrics(y_u[te_i], p_te)})
        print(f"  Top-M={M_sel} done ({time.time()-t_start:.1f}s)")
    df_tm = pd.DataFrame(topm_rows)
    df_tm.to_csv(os.path.join(BENCH_DIR, "topm_sensitivity_5seeds.csv"), index=False)
    tm_sum = []
    for (mode, m_sel), grp in df_tm.groupby(["EvalMode", "TopM_SNPs"]):
        tm_sum.append({"EvalMode": mode, "TopM_SNPs": m_sel, **summarize_seed_metrics(grp[["ACC", "AUC", "F1"]].to_dict(orient="records"))})
    pd.DataFrame(tm_sum).to_csv(os.path.join(BENCH_DIR, "topm_sensitivity_summary.csv"), index=False)


    print("\n=== PART 5: ANCESTRY-STRATIFIED & CROSS-PHASE HELD-OUT EVALUATION ===")
    strat_rows = []
    is_eur_u = is_eur_all[unrel_idx]
    is_omni_u = is_omni_all[unrel_idx]


    for grp_name, mask_g in [("Within_Majority_EUR_like", is_eur_u), ("Within_Non_EUR_or_Admixed", ~is_eur_u)]:
        sub_idx = np.where(mask_g)[0]
        X_sub = X_both50k_all[unrel_idx[sub_idx]]
        y_sub = y_u[sub_idx]
        pc_sub = pcs_u[sub_idx]
        for seed in SEEDS:
            tr_i, va_i, te_i = split_60_20_20(len(y_sub), y_sub, seed)
            Xtr, Xva, Xte = impute_and_scale_split(X_sub, tr_i, va_i, te_i)
            Xtr, Xva, Xte = residualize_split_on_pcs(Xtr, Xva, Xte, pc_sub[tr_i], pc_sub[va_i], pc_sub[te_i])

            _, pt_en = run_elasticnet(Xtr, y_sub[tr_i], Xva, y_sub[va_i], Xte, seed=seed)
            strat_rows.append({"Evaluation": grp_name, "N_subset": len(y_sub), "Model": "ElasticNet (LDPruned+PCResid)", "Seed": seed, **compute_metrics(y_sub[te_i], pt_en)})

            mcae = train_mcae(Xtr, epochs=40, batch_size=64, lr=1e-3, mask_prob=0.3, w_recon=1.0, w_contrast=0.1, seed=seed)
            enc_ft = finetune_prototypical(mcae.encoder, Xtr, y_sub[tr_i], Xva, y_sub[va_i], k_shot=5, episodes=100, proto_mixup=True, seed=seed)
            p_te, _ = prototypical_logits_np(encode_np(enc_ft, Xtr), y_sub[tr_i], encode_np(enc_ft, Xte), proto_mixup=True, rng=np.random.default_rng(seed))
            strat_rows.append({"Evaluation": grp_name, "N_subset": len(y_sub), "Model": "SNP-FEFL-FT (LDPruned+PCResid)", "Seed": seed, **compute_metrics(y_sub[te_i], p_te)})

            tr_g, va_g, te_g = unrel_idx[sub_idx[tr_i]], unrel_idx[sub_idx[va_i]], unrel_idx[sub_idx[te_i]]
            c_idx, c_p, c_b, _ = fast_train_gwas_clump(X_qc, qc_meta, y_all, pcs_gw, tr_g, max_candidates=15000)
            _, p_prs_pc, _, _ = run_ct_prs_plus_pcs(X_qc, c_idx, c_p, c_b, tr_g, va_g, te_g, y_all, pcs_gw)
            strat_rows.append({"Evaluation": grp_name, "N_subset": len(y_sub), "Model": "LD-Aware C+T PRS (+ Top-10 PCs)", "Seed": seed, **compute_metrics(y_all[te_g], p_prs_pc)})


    eur_u_idx = np.where(is_eur_u)[0]
    noneur_u_idx = np.where(~is_eur_u)[0]
    for seed in SEEDS:
        tr_e, va_e = train_test_split(eur_u_idx, test_size=0.2, random_state=seed, stratify=y_u[eur_u_idx])
        Xtr, Xva, Xte = impute_and_scale_split(X_both50k_all[unrel_idx], tr_e, va_e, noneur_u_idx)
        Xtr, Xva, Xte = residualize_split_on_pcs(Xtr, Xva, Xte, pcs_u[tr_e], pcs_u[va_e], pcs_u[noneur_u_idx])
        _, pt_en = run_elasticnet(Xtr, y_u[tr_e], Xva, y_u[va_e], Xte, seed=seed)
        strat_rows.append({"Evaluation": "CrossAncestry_EUR_to_NonEUR", "N_subset": len(noneur_u_idx), "Model": "ElasticNet (LDPruned+PCResid)", "Seed": seed, **compute_metrics(y_u[noneur_u_idx], pt_en)})
        mcae = train_mcae(Xtr, epochs=40, batch_size=64, lr=1e-3, mask_prob=0.3, w_recon=1.0, w_contrast=0.1, seed=seed)
        enc_ft = finetune_prototypical(mcae.encoder, Xtr, y_u[tr_e], Xva, y_u[va_e], k_shot=5, episodes=100, proto_mixup=True, seed=seed)
        p_te, _ = prototypical_logits_np(encode_np(enc_ft, Xtr), y_u[tr_e], encode_np(enc_ft, Xte), proto_mixup=True, rng=np.random.default_rng(seed))
        strat_rows.append({"Evaluation": "CrossAncestry_EUR_to_NonEUR", "N_subset": len(noneur_u_idx), "Model": "SNP-FEFL-FT (LDPruned+PCResid)", "Seed": seed, **compute_metrics(y_u[noneur_u_idx], p_te)})
        c_idx, c_p, c_b, _ = fast_train_gwas_clump(X_qc, qc_meta, y_all, pcs_gw, unrel_idx[tr_e], max_candidates=15000)
        _, p_prs_pc, _, _ = run_ct_prs_plus_pcs(X_qc, c_idx, c_p, c_b, unrel_idx[tr_e], unrel_idx[va_e], unrel_idx[noneur_u_idx], y_all, pcs_gw)
        strat_rows.append({"Evaluation": "CrossAncestry_EUR_to_NonEUR", "N_subset": len(noneur_u_idx), "Model": "LD-Aware C+T PRS (+ Top-10 PCs)", "Seed": seed, **compute_metrics(y_u[noneur_u_idx], p_prs_pc)})


    adni1_u = np.where(is_omni_u == 0)[0]
    adni2_u = np.where(is_omni_u == 1)[0]
    for ev_name, tr_pool, te_pool in [
        ("CrossPhase_ADNI1_to_ADNIGO2", adni1_u, adni2_u),
        ("CrossPhase_ADNIGO2_to_ADNI1", adni2_u, adni1_u),
    ]:
        for seed in SEEDS:
            tr_p, va_p = train_test_split(tr_pool, test_size=0.2, random_state=seed, stratify=y_u[tr_pool])
            Xtr, Xva, Xte = impute_and_scale_split(X_both50k_all[unrel_idx], tr_p, va_p, te_pool)
            Xtr, Xva, Xte = residualize_split_on_pcs(Xtr, Xva, Xte, pcs_u[tr_p], pcs_u[va_p], pcs_u[te_pool])
            _, pt_en = run_elasticnet(Xtr, y_u[tr_p], Xva, y_u[va_p], Xte, seed=seed)
            strat_rows.append({"Evaluation": ev_name, "N_subset": len(te_pool), "Model": "ElasticNet (LDPruned+PCResid)", "Seed": seed, **compute_metrics(y_u[te_pool], pt_en)})
            mcae = train_mcae(Xtr, epochs=40, batch_size=64, lr=1e-3, mask_prob=0.3, w_recon=1.0, w_contrast=0.1, seed=seed)
            enc_ft = finetune_prototypical(mcae.encoder, Xtr, y_u[tr_p], Xva, y_u[va_p], k_shot=5, episodes=100, proto_mixup=True, seed=seed)
            p_te, _ = prototypical_logits_np(encode_np(enc_ft, Xtr), y_u[tr_p], encode_np(enc_ft, Xte), proto_mixup=True, rng=np.random.default_rng(seed))
            strat_rows.append({"Evaluation": ev_name, "N_subset": len(te_pool), "Model": "SNP-FEFL-FT (LDPruned+PCResid)", "Seed": seed, **compute_metrics(y_u[te_pool], p_te)})
            c_idx, c_p, c_b, _ = fast_train_gwas_clump(X_qc, qc_meta, y_all, pcs_gw, unrel_idx[tr_p], max_candidates=15000)
            _, p_prs_pc, _, _ = run_ct_prs_plus_pcs(X_qc, c_idx, c_p, c_b, unrel_idx[tr_p], unrel_idx[va_p], unrel_idx[te_pool], y_all, pcs_gw)
            strat_rows.append({"Evaluation": ev_name, "N_subset": len(te_pool), "Model": "LD-Aware C+T PRS (+ Top-10 PCs)", "Seed": seed, **compute_metrics(y_u[te_pool], p_prs_pc)})

    df_strat = pd.DataFrame(strat_rows)
    df_strat.to_csv(os.path.join(BENCH_DIR, "stratified_and_heldout_5seeds.csv"), index=False)
    strat_sum = []
    for (ev, mod), grp in df_strat.groupby(["Evaluation", "Model"], sort=False):
        strat_sum.append({"Evaluation": ev, "N_subset": int(grp["N_subset"].iloc[0]), "Model": mod,
                          **summarize_seed_metrics(grp[["ACC", "AUC", "F1"]].to_dict(orient="records"))})
    pd.DataFrame(strat_sum).to_csv(os.path.join(BENCH_DIR, "stratified_and_heldout_summary.csv"), index=False)


    print("\n=== PART 6: SNP ATTRIBUTION & STABILITY SELECTION (B=20, TOP-100, DELTA=0.60) ===")
    snps_ldp50k = np.load(os.path.join(FEAT_DIR, "panelB_ldpruned_top50k_snps.npy"), allow_pickle=True).astype(str)
    snps_both50k = np.load(os.path.join(FEAT_DIR, "panelD_ldpruned_pcresid_top50k_snps.npy"), allow_pickle=True).astype(str)

    df_attr_unadj = run_stability_attribution(
        X_orig50k_all[unrel_idx], y_u, orig50k_snps, pcs_u, residualize=False, B=20, top_n=100, delta=0.60, label_name="Unadj_Top50k"
    )
    df_attr_pcres = run_stability_attribution(
        X_orig50k_all[unrel_idx], y_u, orig50k_snps, pcs_u, residualize=True, B=20, top_n=100, delta=0.60, label_name="PCResid_OrigTop50k"
    )
    df_attr_ldp_pcres = run_stability_attribution(
        X_both50k_all[unrel_idx], y_u, snps_both50k, pcs_u, residualize=True, B=20, top_n=100, delta=0.60, label_name="LDPruned_PCResid_Top50k"
    )


    def top_overlap(df1, df2, k):
        s1, s2 = set(df1["SNP"].iloc[:k]), set(df2["SNP"].iloc[:k])
        return len(s1 & s2), float(len(s1 & s2) / max(len(s1 | s2), 1))


    m_same = df_attr_unadj[["SNP", "Mean_Importance", "Stability_Score"]].merge(
        df_attr_pcres[["SNP", "Mean_Importance", "Stability_Score"]], on="SNP", suffixes=("_Unadj", "_PCResid")
    )
    rho_imp, p_rho = stats.spearmanr(m_same["Mean_Importance_Unadj"], m_same["Mean_Importance_PCResid"])


    cl_idx_full, cl_p_full, cl_b_full, _ = fast_train_gwas_clump(
        X_qc, qc_meta, y_all, pcs_gw, unrel_idx, window_kb=500, r2_thresh=0.2, max_candidates=25000
    )
    df_gw_clump = qc_meta.iloc[cl_idx_full[:50]].copy().reset_index(drop=True)
    df_gw_clump["GWAS_p_PCAdj"] = cl_p_full[:50]
    df_gw_clump["GWAS_beta_PCAdj"] = cl_b_full[:50]
    df_gw_clump["Rank"] = np.arange(1, len(df_gw_clump) + 1)
    df_gw_clump.to_csv(os.path.join(ATTR_DIR, "full_unrelated_pcadj_gwas_ldclumped_top50.csv"), index=False)

    attr_shift = {
        "B_resamples": 20,
        "TopN_per_run": 100,
        "delta_threshold": 0.60,
        "Unadj_Top50k_n_stable_delta060": int(df_attr_unadj["Selected_delta_0.60"].sum()),
        "Unadj_Top50k_max_stability": float(df_attr_unadj["Stability_Score"].max()),
        "Unadj_Top50k_top10": df_attr_unadj.head(10)[["SNP", "Stability_Score", "Mean_Importance"]].to_dict(orient="records"),
        "PCResid_OrigTop50k_n_stable_delta060": int(df_attr_pcres["Selected_delta_0.60"].sum()),
        "PCResid_OrigTop50k_max_stability": float(df_attr_pcres["Stability_Score"].max()),
        "PCResid_OrigTop50k_top10": df_attr_pcres.head(10)[["SNP", "Stability_Score", "Mean_Importance"]].to_dict(orient="records"),
        "LDPruned_PCResid_Top50k_n_stable_delta060": int(df_attr_ldp_pcres["Selected_delta_0.60"].sum()),
        "LDPruned_PCResid_Top50k_max_stability": float(df_attr_ldp_pcres["Stability_Score"].max()),
        "LDPruned_PCResid_Top50k_top10": df_attr_ldp_pcres.head(10)[["SNP", "Stability_Score", "Mean_Importance"]].to_dict(orient="records"),
        "Unadj_vs_PCResid_Spearman_rho": float(rho_imp),
        "Unadj_vs_PCResid_Top10_overlap_jaccard": top_overlap(df_attr_unadj, df_attr_pcres, 10),
        "Unadj_vs_PCResid_Top100_overlap_jaccard": top_overlap(df_attr_unadj, df_attr_pcres, 100),
        "Unadj_vs_LDPrunedPCResid_Top10_overlap_jaccard": top_overlap(df_attr_unadj, df_attr_ldp_pcres, 10),
        "Unadj_vs_LDPrunedPCResid_Top100_overlap_jaccard": top_overlap(df_attr_unadj, df_attr_ldp_pcres, 100),
        "GWAS_LDClumped_Top10_PCAdj": df_gw_clump.head(10)[["SNP", "Chr", "_pos", "GWAS_p_PCAdj", "GWAS_beta_PCAdj"]].to_dict(orient="records"),
    }
    with open(os.path.join(ATTR_DIR, "attribution_shift_summary.json"), "w", encoding="utf-8") as f:
        json.dump(attr_shift, f, indent=2, ensure_ascii=False)

    print(f"\n[ALL REAL EXPERIMENTS COMPLETE] Elapsed: {time.time() - t_start:.1f}s")
    print("\n--- MAIN BENCHMARK SUMMARY ---")
    print(df_bench_sum.to_string(index=False))
    print("\n--- STRATIFIED & HELD-OUT SUMMARY ---")
    print(pd.DataFrame(strat_sum).to_string(index=False))
    print("\n--- TOP 10 PC-ADJUSTED GWAS LD-CLUMPED SNPs ---")
    print(df_gw_clump.head(10)[["Rank", "SNP", "Chr", "_pos", "GWAS_p_PCAdj"]].to_string(index=False))


if __name__ == "__main__":
    main()
