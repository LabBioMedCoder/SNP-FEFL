from __future__ import annotations

import argparse
import glob
import json
import os
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import train_test_split


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def infer_sample_id_from_path(path: str) -> str:
    ath.basename(path)
    if base.lower().endswith(".csv"):
        base = base[:-4]
    return base


def list_sample_files(sample_dir: str, pattern: str = "*.csv") -> Dict[str, str]:
    paths = sorted(glob.glob(os.path.join(sample_dir, pattern)))
    out = {}
    for p in paths:
        sid = infer_sample_id_from_path(p)
        out[sid] = p
    return out


def load_labels(labels_path: str) -> pd.DataFrame:
    df = pd.read_csv(labels_path)
    if "SampleID" not in df.columns or "Label" not in df.columns:
        raise ValueError("labels.csv 需要包含列：SampleID, Label")
    df["SampleID"] = df["SampleID"].astype(str)
    return df


def read_sample_table(path: str, usecols: Optional[List[str]] = None) -> pd.DataFrame:

    if usecols is None:
        usecols = ["SNP", "Chr", "Position", "Genotype"]
    df = pd.read_csv(path, usecols=usecols, low_memory=False)
    if "SNP" not in df.columns or "Genotype" not in df.columns:
        raise ValueError(f"{path} 至少需要包含 SNP 和 Genotype 列")
    df["SNP"] = df["SNP"].astype(str)
    return df


def build_reference_snp_order(ref_csv: str, sort_by_pos: bool = True) -> Tuple[np.ndarray, Optional[pd.DataFrame]]:

    df = read_sample_table(ref_csv, usecols=["SNP", "Chr", "Position", "Genotype"])

    df = df.drop_duplicates(subset=["SNP"], keep="first")


    if sort_by_pos and "Chr" in df.columns and "Position" in df.columns:
        chr_num = pd.to_numeric(df["Chr"], errors="coerce")

        df["_chr_num"] = chr_num.fillna(99).astype(int)
        df["_pos"] = pd.to_numeric(df["Position"], errors="coerce").fillna(-1).astype(int)
        df = df.sort_values(by=["_chr_num", "_pos", "SNP"]).reset_index(drop=True)
        df = df.drop(columns=["_chr_num", "_pos"])

    ref_snp_ids = df["SNP"].to_numpy()
    return ref_snp_ids, df[["SNP", "Chr", "Position"]]


def load_genotype_vector_aligned(
    sample_csv: str,
    ref_snp_ids: np.ndarray,
    fast_check_n: int = 2048,
) -> np.ndarray:

    df = read_sample_table(sample_csv, usecols=["SNP", "Genotype"])
    snp = df["SNP"].to_numpy()
    geno = df["Genotype"].to_numpy(dtype=np.float32)

    if len(snp) == len(ref_snp_ids) and np.array_equal(snp[:fast_check_n], ref_snp_ids[:fast_check_n]):
        return geno


    ref_index = pd.Series(np.arange(len(ref_snp_ids), dtype=np.int64), index=ref_snp_ids)
    pos = ref_index.reindex(snp).to_numpy()
    out = np.full((len(ref_snp_ids),), np.nan, dtype=np.float32)
    valid = ~pd.isna(pos)
    posv = pos[valid].astype(np.int64)
    out[posv] = geno[valid]
    return out


@dataclass
class QCStats:
    mean_g: np.ndarray
    var_g: np.ndarray
    call_rate: np.ndarray
    maf: np.ndarray
    n_samples: int
    ref_snp_ids: np.ndarray

    def to_dict(self) -> dict:
        return {
            "n_samples": int(self.n_samples),
            "n_snps": int(len(self.ref_snp_ids)),
        }


def compute_qc_stats_streaming(
    sample_paths: List[str],
    ref_snp_ids: np.ndarray,
    max_samples: Optional[int] = None,
) -> QCStats:

    if max_samples is not None:
        sample_paths = sample_paths[:max_samples]

    M = len(ref_snp_ids)
    sum_g = np.zeros(M, dtype=np.float64)
    sum_g2 = np.zeros(M, dtype=np.float64)
    cnt = np.zeros(M, dtype=np.int64)

    for i, p in enumerate(sample_paths, 1):
        geno = load_genotype_vector_aligned(p, ref_snp_ids)
        valid = ~np.isnan(geno)
        g = geno[valid].astype(np.float64)
        sum_g[valid] += g
        sum_g2[valid] += g * g
        cnt[valid] += 1

        if i % 25 == 0:
            print(f"[QC] processed {i}/{len(sample_paths)} samples")

    n = len(sample_paths)
    call_rate = cnt / max(n, 1)
    mean_g = np.divide(sum_g, cnt, out=np.zeros_like(sum_g), where=cnt > 0)

    ex2 = np.divide(sum_g2, cnt, out=np.zeros_like(sum_g2), where=cnt > 0)
    var_g = ex2 - mean_g * mean_g
    var_g = np.maximum(var_g, 0.0)


    p = mean_g / 2.0
    maf = np.minimum(p, 1.0 - p)

    return QCStats(
        mean_g=mean_g.astype(np.float32),
        var_g=var_g.astype(np.float32),
        call_rate=call_rate.astype(np.float32),
        maf=maf.astype(np.float32),
        n_samples=n,
        ref_snp_ids=ref_snp_ids,
    )


def select_snps(
    qc: QCStats,
    topk: int = 50000,
    call_rate_min: float = 0.95,
    maf_min: float = 0.01,
    var_min: float = 1e-6,
) -> np.ndarray:

    ok = (qc.call_rate >= call_rate_min) & (qc.maf >= maf_min) & (qc.var_g >= var_min)
    idx = np.where(ok)[0]
    if len(idx) == 0:
        raise RuntimeError("过滤条件过严，未选出任何SNP；请放宽call_rate_min/maf_min/var_min")


    var = qc.var_g[idx]
    order = np.argsort(-var)
    idx = idx[order]
    if topk is not None and topk > 0:
        idx = idx[: min(topk, len(idx))]
    return idx.astype(np.int64)


def build_memmap_dataset(
    sample_id_to_path: Dict[str, str],
    labels_df: pd.DataFrame,
    ref_snp_ids: np.ndarray,
    selected_idx: np.ndarray,
    out_dir: str,
    qc: QCStats,
) -> None:

    ensure_dir(out_dir)

    labels_map = dict(zip(labels_df["SampleID"].astype(str), labels_df["Label"].astype(int)))

    sample_ids = [sid for sid in sorted(sample_id_to_path.keys()) if sid in labels_map]
    paths = [sample_id_to_path[sid] for sid in sample_ids]
    y = np.array([labels_map[sid] for sid in sample_ids], dtype=np.int64)

    N = len(sample_ids)
    K = len(selected_idx)
    print(f"[BUILD] N={N} samples, K={K} SNPs")

    x_path = os.path.join(out_dir, "X_int8.dat")
    X = np.memmap(x_path, dtype=np.int8, mode="w+", shape=(N, K))

    for i, p in enumerate(paths, 1):
        geno_full = load_genotype_vector_aligned(p, ref_snp_ids)
        geno = geno_full[selected_idx]

        geno = np.where(np.isnan(geno), -1, geno).astype(np.int8)
        X[i - 1, :] = geno

        if i % 25 == 0:
            print(f"[BUILD] wrote {i}/{N} samples")


    np.save(os.path.join(out_dir, "y.npy"), y)
    np.save(os.path.join(out_dir, "sample_ids.npy"), np.array(sample_ids, dtype=object))
    np.save(os.path.join(out_dir, "selected_snp_ids.npy"), ref_snp_ids[selected_idx])


    mean = qc.mean_g[selected_idx].astype(np.float32)
    std = np.sqrt(qc.var_g[selected_idx].astype(np.float32))
    std = np.where(std < 1e-6, 1.0, std).astype(np.float32)

    np.save(os.path.join(out_dir, "mean.npy"), mean)
    np.save(os.path.join(out_dir, "std.npy"), std)

    meta = {
        "n_samples": int(N),
        "n_snps_selected": int(K),
        "ref_n_snps": int(len(ref_snp_ids)),
        "qc_filter": {
            "call_rate_min": 0.95,
            "maf_min": 0.01,
            "var_min": 1e-6,
        },
    }
    with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)


    if N < 20:

        train_idx = np.arange(N, dtype=np.int64)
        val_idx = np.array([], dtype=np.int64)
        test_idx = np.array([], dtype=np.int64)
        print("[BUILD] N is small; put all samples into train split for now.")
    else:
        train_idx, test_idx = train_test_split(
            np.arange(N),
            test_size=0.15,
            random_state=42,
            stratify=y if len(np.unique(y)) > 1 else None,
        )
        train_idx, val_idx = train_test_split(
            train_idx,
            test_size=0.1765,
            random_state=42,
            stratify=y[train_idx] if len(np.unique(y)) > 1 else None,
        )
    np.save(os.path.join(out_dir, "train_idx.npy"), train_idx.astype(np.int64))
    np.save(os.path.join(out_dir, "val_idx.npy"), val_idx.astype(np.int64))
    np.save(os.path.join(out_dir, "test_idx.npy"), test_idx.astype(np.int64))

    print("[BUILD] done.")


class GenotypeMemmapDataset(torch.utils.data.Dataset):
    def __init__(self, data_dir: str, indices: Optional[np.ndarray] = None):
        self.data_dir = data_dir
        self.y = np.load(os.path.join(data_dir, "y.npy"))
        self.mean = np.load(os.path.join(data_dir, "mean.npy")).astype(np.float32)
        self.std = np.load(os.path.join(data_dir, "std.npy")).astype(np.float32)
        meta = json.load(open(os.path.join(data_dir, "meta.json"), "r", encoding="utf-8"))
        self.N = int(meta["n_samples"])
        self.K = int(meta["n_snps_selected"])

        x_path = os.path.join(data_dir, "X_int8.dat")
        self.X = np.memmap(x_path, dtype=np.int8, mode="r", shape=(self.N, self.K))

        if indices is None:
            self.indices = np.arange(self.N, dtype=np.int64)
        else:
            self.indices = indices.astype(np.int64)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int):
        idx = int(self.indices[i])
        x = self.X[idx].astype(np.float32)
        missing = (x < 0).astype(np.float32)

        x = np.where(x < 0, self.mean, x)
        x = (x - self.mean) / self.std
        y = int(self.y[idx])
        return torch.from_numpy(x), torch.from_numpy(missing), torch.tensor(y, dtype=torch.long)


class MLPEncoder(nn.Module):
    def __init__(self, in_dim: int, emb_dim: int = 256, hidden: Tuple[int, int] = (1024, 512)):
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MLPDecoder(nn.Module):
    def __init__(self, emb_dim: int, out_dim: int, hidden: Tuple[int, int] = (512, 1024)):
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

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class ProjectionHead(nn.Module):
    def __init__(self, in_dim: int, out_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, in_dim),
            nn.GELU(),
            nn.Linear(in_dim, out_dim),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class MaskedContrastiveAE(nn.Module):
    def __init__(self, in_dim: int, emb_dim: int = 256, proj_dim: int = 128):
        super().__init__()
        self.encoder = MLPEncoder(in_dim, emb_dim=emb_dim)
        self.decoder = MLPDecoder(emb_dim, out_dim=in_dim)
        self.projector = ProjectionHead(emb_dim, out_dim=proj_dim)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def reconstruct(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encoder(x)
        return self.decoder(z)

    def project(self, z: torch.Tensor) -> torch.Tensor:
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

    loss = -pos + torch.logsumexp(sim, dim=1)
    return loss.mean()


def masked_recon_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:

    diff2 = (pred - target) ** 2
    num = (diff2 * mask).sum()
    den = mask.sum().clamp_min(1.0)
    return num / den


def pretrain(
    data_dir: str,
    out_ckpt: str,
    epochs: int = 50,
    batch_size: int = 64,
    lr: float = 1e-3,
    mask_prob: float = 0.3,
    lambda_contrast: float = 0.1,
    temperature: float = 0.2,
    emb_dim: int = 256,
    proj_dim: int = 128,
    device: str = "cpu",
    seed: int = 42,
) -> None:
    set_seed(seed)

    train_idx = np.load(os.path.join(data_dir, "train_idx.npy"))
    ds = GenotypeMemmapDataset(data_dir, indices=train_idx)
    dl = torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=0, drop_last=False)

    model = MaskedContrastiveAE(in_dim=ds.K, emb_dim=emb_dim, proj_dim=proj_dim).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    model.train()
    for ep in range(1, epochs + 1):
        losses = []
        for x, missing, _y in dl:
            x = x.to(device)

            missing = missing.to(device)


            m1 = (torch.rand_like(x) < mask_prob).float() * (1.0 - missing)
            m2 = (torch.rand_like(x) < mask_prob).float() * (1.0 - missing)

            x1 = x * (1.0 - m1)
            x2 = x * (1.0 - m2)


            p1 = model.reconstruct(x1)
            p2 = model.reconstruct(x2)
            recon = 0.5 * (masked_recon_loss(p1, x, m1) + masked_recon_loss(p2, x, m2))


            z1 = model.project(model.encode(x1))
            z2 = model.project(model.encode(x2))
            con = nt_xent_loss(z1, z2, temperature=temperature)

            loss = recon + lambda_contrast * con

            opt.zero_grad()
            loss.backward()
            opt.step()

            losses.append(float(loss.detach().cpu().item()))

        print(f"[PRETRAIN] epoch {ep}/{epochs} loss={np.mean(losses):.4f}")


    ckpt = {
        "encoder": model.encoder.state_dict(),
        "mean": np.load(os.path.join(data_dir, "mean.npy")),
        "std": np.load(os.path.join(data_dir, "std.npy")),
        "meta": json.load(open(os.path.join(data_dir, "meta.json"), "r", encoding="utf-8")),
        "emb_dim": emb_dim,
    }
    torch.save(ckpt, out_ckpt)
    print(f"[PRETRAIN] saved to {out_ckpt}")


@torch.no_grad()
def embed_batch(encoder: nn.Module, x: torch.Tensor, device: str) -> torch.Tensor:
    return encoder(x.to(device)).cpu()


def sample_episode_indices(y: np.ndarray, k_shot: int, q_query: int, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:

    classes = np.unique(y)
    if len(classes) != 2:
        raise ValueError("当前实现默认二分类。若要n-way，可扩展此函数。")

    support = []
    query = []
    for c in classes:
        idx = np.where(y == c)[0]
        if len(idx) < k_shot + q_query:
            raise RuntimeError(f"class {c} 样本数不足：需要 {k_shot+q_query}, 实际 {len(idx)}")
        chosen = rng.choice(idx, size=k_shot + q_query, replace=False)
        support.append(chosen[:k_shot])
        query.append(chosen[k_shot:])
    return np.concatenate(support), np.concatenate(query)


@torch.no_grad()
def prototypical_predict(
    z_support: torch.Tensor,
    y_support: torch.Tensor,
    z_query: torch.Tensor,
    proto_mixup: bool = False,
    mixup_n: int = 3,
    mixup_alpha: float = 0.4,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, np.ndarray]:

    if rng is None:
        rng = np.random.default_rng(0)

    classes = torch.unique(y_support).tolist()
    protos = []
    for c in classes:
        zc = z_support[y_support == c]
        if proto_mixup and zc.size(0) >= 2:

            z_aug = [zc]
            for _ in range(mixup_n):
                i = rng.integers(0, zc.size(0), size=zc.size(0))
                j = rng.integers(0, zc.size(0), size=zc.size(0))
                lam = rng.beta(mixup_alpha, mixup_alpha)
                lam = float(lam)
                z_mix = lam * zc[i] + (1.0 - lam) * zc[j]
                z_aug.append(z_mix)
            zc_all = torch.cat(z_aug, dim=0)
            proto = zc_all.mean(dim=0)
        else:
            proto = zc.mean(dim=0)
        protos.append(proto)
    protos = torch.stack(protos, dim=0)


    d2 = ((z_query[:, None, :] - protos[None, :, :]) ** 2).sum(dim=2)
    logits = -d2
    probs = torch.softmax(logits, dim=1).cpu().numpy()


    if 1 in classes:
        col1 = classes.index(1)
        prob1 = probs[:, col1]
    else:
        prob1 = probs[:, 0]

    pred_col = probs.argmax(axis=1)
    pred_label = np.array([classes[i] for i in pred_col], dtype=int)
    return pred_label, prob1


def fewshot_eval(
    data_dir: str,
    ckpt_path: str,
    episodes: int = 200,
    k_shot: int = 5,
    q_query: int = 20,
    proto_mixup: int = 0,
    device: str = "cpu",
    seed: int = 42,
) -> None:
    set_seed(seed)
    rng = np.random.default_rng(seed)

    test_idx = np.load(os.path.join(data_dir, "test_idx.npy"))
    ds = GenotypeMemmapDataset(data_dir, indices=test_idx)


    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    emb_dim = int(ckpt.get("emb_dim", 256))
    encoder = MLPEncoder(in_dim=ds.K, emb_dim=emb_dim)
    encoder.load_state_dict(ckpt["encoder"])
    encoder = encoder.to(device)
    encoder.eval()


    dl = torch.utils.data.DataLoader(ds, batch_size=128, shuffle=False, num_workers=0)
    Z = []
    Y = []
    for x, _missing, y in dl:
        z = embed_batch(encoder, x, device=device)
        Z.append(z)
        Y.append(y)
    Z = torch.cat(Z, dim=0)
    Y = torch.cat(Y, dim=0).numpy().astype(int)

    accs = []
    for ep in range(1, episodes + 1):
        s_idx, q_idx = sample_episode_indices(Y, k_shot=k_shot, q_query=q_query, rng=rng)

        z_support = Z[s_idx]
        y_support = torch.from_numpy(Y[s_idx]).long()
        z_query = Z[q_idx]
        y_query = Y[q_idx]

        pred, prob1 = prototypical_predict(
            z_support, y_support, z_query,
            proto_mixup=bool(proto_mixup),
            rng=rng,
        )
        acc = (pred == y_query).mean()
        accs.append(acc)

        if ep % 50 == 0:
            print(f"[FEWSHOT] episode {ep}/{episodes} acc={np.mean(accs):.4f}")

    print(f"[FEWSHOT] DONE. mean_acc={np.mean(accs):.4f} +/- {np.std(accs):.4f}")


def cmd_prepare(args: argparse.Namespace) -> None:
    sample_id_to_path = list_sample_files(args.sample_dir, pattern=args.pattern)
    labels_df = load_labels(args.labels)


    if args.ref_csv is None:

        if len(sample_id_to_path) == 0:
            raise RuntimeError("sample_dir 中没有找到csv文件")
        ref_csv = next(iter(sample_id_to_path.values()))
    else:
        ref_csv = args.ref_csv

    ref_snp_ids, _meta = build_reference_snp_order(ref_csv, sort_by_pos=not args.no_sort)
    sample_paths = list(sample_id_to_path.values())

    print(f"[PREPARE] reference SNP count = {len(ref_snp_ids)}")
    print("[PREPARE] computing QC stats (streaming)...")
    qc = compute_qc_stats_streaming(sample_paths, ref_snp_ids, max_samples=args.max_samples)

    print("[PREPARE] selecting SNPs...")
    selected_idx = select_snps(
        qc,
        topk=args.topk,
        call_rate_min=args.call_rate_min,
        maf_min=args.maf_min,
        var_min=args.var_min,
    )
    print(f"[PREPARE] selected {len(selected_idx)} SNPs")


    ensure_dir(args.out_dir)
    np.save(os.path.join(args.out_dir, "qc_call_rate.npy"), qc.call_rate)
    np.save(os.path.join(args.out_dir, "qc_maf.npy"), qc.maf)
    np.save(os.path.join(args.out_dir, "qc_mean.npy"), qc.mean_g)
    np.save(os.path.join(args.out_dir, "qc_var.npy"), qc.var_g)
    np.save(os.path.join(args.out_dir, "ref_snp_ids.npy"), qc.ref_snp_ids)

    np.save(os.path.join(args.out_dir, "selected_idx.npy"), selected_idx)


    print("[PREPARE] building memmap dataset...")
    build_memmap_dataset(
        sample_id_to_path=sample_id_to_path,
        labels_df=labels_df,
        ref_snp_ids=ref_snp_ids,
        selected_idx=selected_idx,
        out_dir=args.out_dir,
        qc=qc,
    )


def cmd_pretrain(args: argparse.Namespace) -> None:
    ckpt = os.path.join(args.data_dir, "encoder_pretrain.pt")
    pretrain(
        data_dir=args.data_dir,
        out_ckpt=ckpt,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        mask_prob=args.mask_prob,
        lambda_contrast=args.lambda_contrast,
        temperature=args.temperature,
        emb_dim=args.emb_dim,
        proj_dim=args.proj_dim,
        device=args.device,
        seed=args.seed,
    )


def cmd_fewshot_eval(args: argparse.Namespace) -> None:
    ckpt = args.ckpt
    if ckpt is None:
        ckpt = os.path.join(args.data_dir, "encoder_pretrain.pt")
    fewshot_eval(
        data_dir=args.data_dir,
        ckpt_path=ckpt,
        episodes=args.episodes,
        k_shot=args.k_shot,
        q_query=args.q_query,
        proto_mixup=args.proto_mixup,
        device=args.device,
        seed=args.seed,
    )


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("prepare")
    p1.add_argument("--sample_dir", type=str, required=True, help="包含每个样本csv的目录")
    p1.add_argument("--pattern", type=str, default="*.csv", help="样本文件pattern")
    p1.add_argument("--labels", type=str, required=True, help="labels.csv路径")
    p1.add_argument("--out_dir", type=str, required=True, help="输出目录")
    p1.add_argument("--ref_csv", type=str, default=None, help="reference样本csv（可选）")
    p1.add_argument("--no_sort", action="store_true", help="不按Chr/Position重新排序reference SNP顺序")
    p1.add_argument("--topk", type=int, default=50000, help="筛选后保留Top-K SNP（按variance）")
    p1.add_argument("--call_rate_min", type=float, default=0.95)
    p1.add_argument("--maf_min", type=float, default=0.01)
    p1.add_argument("--var_min", type=float, default=1e-6)
    p1.add_argument("--max_samples", type=int, default=None, help="仅用于快速debug，限制用于QC统计的样本数")
    p1.set_defaults(func=cmd_prepare)

    p2 = sub.add_parser("pretrain")
    p2.add_argument("--data_dir", type=str, required=True)
    p2.add_argument("--epochs", type=int, default=50)
    p2.add_argument("--batch_size", type=int, default=64)
    p2.add_argument("--lr", type=float, default=1e-3)
    p2.add_argument("--mask_prob", type=float, default=0.3)
    p2.add_argument("--lambda_contrast", type=float, default=0.1)
    p2.add_argument("--temperature", type=float, default=0.2)
    p2.add_argument("--emb_dim", type=int, default=256)
    p2.add_argument("--proj_dim", type=int, default=128)
    p2.add_argument("--device", type=str, default="cpu")
    p2.add_argument("--seed", type=int, default=42)
    p2.set_defaults(func=cmd_pretrain)

    p3 = sub.add_parser("fewshot_eval")
    p3.add_argument("--data_dir", type=str, required=True)
    p3.add_argument("--ckpt", type=str, default=None)
    p3.add_argument("--episodes", type=int, default=200)
    p3.add_argument("--k_shot", type=int, default=5)
    p3.add_argument("--q_query", type=int, default=20)
    p3.add_argument("--proto_mixup", type=int, default=0, help="1开启 ProtoMix（embedding mixup增强原型）")
    p3.add_argument("--device", type=str, default="cpu")
    p3.add_argument("--seed", type=int, default=42)
    p3.set_defaults(func=cmd_fewshot_eval)

    return p


def main():
    args = build_argparser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
