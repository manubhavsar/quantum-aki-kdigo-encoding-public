"""Gate-noise and finite-shot sensitivity of TRE and its no-interleaving control.

Each circuit is trained noiselessly under the paper's protocol (bandwidth chosen
on the inner split, refit on the training fold), so strength 0 must reproduce the
stored Table 1 predictions. Held-out predictions are then recomputed by exact
density-matrix simulation with two-qubit depolarizing noise of strength lam after
every CNOT and single-qubit depolarizing noise of lam/10 after every rotation
gate. Finite-shot rows draw <Z0> from 1,024 measurements, 20 repeats.

Usage: python3 src/noise_inference.py {1|0 interleaved} HORIZON
"""
import os, sys, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(__file__))
torch.set_num_threads(1)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.metrics import average_precision_score, roc_auc_score
import splits as S
from quantum import TRE
from run_temporal import _static_mat, _seq_norm, N_QUBITS, SEED
LAMS = [0.0, 0.005, 0.01, 0.02, 0.05]
N = N_QUBITS; SHOTS, REPS = 1024, 20
C = torch.complex128


def ry(t):
    c, s = torch.cos(t / 2), torch.sin(t / 2)
    return torch.stack([torch.stack([c, -s], -1), torch.stack([s, c], -1)], -2).to(C)


def rz(t):
    return torch.diag(torch.exp(torch.tensor([-0.5j, 0.5j], dtype=C) * t))


def one(r, U, q):
    """r: (B, 2^N, 2^N); U: (2,2) or (B,2,2)."""
    B, d = r.shape[0], 2 ** N; L, R = 2 ** q, 2 ** (N - q - 1)
    if U.dim() == 2: U = U.expand(B, 2, 2)
    r = torch.einsum("bij,bljx->blix", U, r.reshape(B, L, 2, R * d)).reshape(B, d, d)
    return torch.einsum("bij,bljx->blix", U.conj(), r.reshape(B, d * L, 2, R)).reshape(B, d, d)


def dep(r, qs, lam):
    if lam == 0: return r
    B, d = r.shape[0], 2 ** N; t = r.reshape((B,) + (2,) * (2 * N)); k = len(qs)
    src = [1 + q for q in qs] + [1 + N + q for q in qs]
    rest = [a for a in range(1, 2 * N + 1) if a not in src]
    p = t.permute([0] + rest + src).reshape(B, -1, 2 ** k, 2 ** k)
    tr = p.diagonal(dim1=-2, dim2=-1).sum(-1)
    p = (1 - lam) * p + lam * tr[..., None, None] * torch.eye(2 ** k, dtype=C) / 2 ** k
    order = [0] + rest + src; inv = np.argsort(order).tolist()
    return p.reshape((B,) + (2,) * (2 * N)).permute(inv).reshape(B, d, d)


def cnot_perm(c, t):
    i = np.arange(2 ** N); bit = (i >> (N - 1 - c)) & 1
    return torch.tensor(np.where(bit, i ^ (1 << (N - 1 - t)), i))


PERM = [cnot_perm(i, (i + 1) % N) for i in range(N)]


def layer(r, W, lam):
    for q in range(N):
        a, b, c = W[0, q]
        r = dep(one(r, rz(c) @ ry(b) @ rz(a), q), [q], lam / 10)
    for q in range(N):
        r = dep(r[:, PERM[q]][:, :, PERM[q]], [q, (q + 1) % N], lam)
    return r


def embed(r, ang, lam):
    for q in range(N): r = dep(one(r, ry(ang[:, q]), q), [q], lam / 10)
    return r


def expz(m, seq, st, lam, chunk=256):
    sgn = torch.tensor(1.0 - 2.0 * ((np.arange(2 ** N) >> (N - 1)) & 1)); out = []
    seq = torch.tensor(seq, dtype=torch.float64); st = torch.tanh(torch.tensor(st, dtype=torch.float64))
    with torch.no_grad():
        for i in range(0, len(seq), chunk):
            s, d = seq[i:i + chunk], st[i:i + chunk]
            r = torch.zeros(len(s), 2 ** N, 2 ** N, dtype=C); r[:, 0, 0] = 1
            r = layer(embed(r, d, lam), m.Ws, lam)
            for j in range(m.K):
                sg = (-1.0) ** (m.K - 1 - j)
                r = embed(r, torch.tanh(sg * (s[:, j, :1] * m.a + s[:, j, 1:2] * m.b)) * m.scale, lam)
                if m.entangle_between: r = layer(r, m.W[j], lam)
            if not m.entangle_between: r = layer(r, m.W[0], lam)
            out.append((r.diagonal(dim1=-2, dim2=-1).real * sgn).sum(-1))
    return torch.cat(out).numpy()


def main(ent, h):
    full = pd.read_csv("data/processed/eicu_samples.csv"); df = S.load(h)
    sel = full.dropna(subset=[f"y_{h}h"]).index.values
    seq = np.load("data/processed/eicu_seq.npy")[sel]; mask = np.load("data/processed/eicu_mask.npy")[sel]
    y = df[f"y_{h}h"].values.astype(int); g = df.patient.values
    Z = {l: np.full(len(df), np.nan) for l in LAMS}; bias = np.full(len(df), np.nan); clean = bias.copy()
    for f, (tr, te) in enumerate(GroupKFold(n_splits=5).split(df, y, g)):
        St, Sq = _static_mat(df, tr), _seq_norm(seq, mask, tr); tdf = df.iloc[tr]
        i, j = next(GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=SEED).split(tdf, y[tr], tdf.patient.values))
        a, b = tr[i], tr[j]; best, bs = None, -np.inf
        mk = lambda sc: TRE(n_qubits=N, K=4, epochs=40, scale=sc, entangle_between=ent, seed=SEED)
        for sc in (0.6, 1.0, 1.5):
            m = mk(sc).fit(Sq[a], St[a], y[a], Sq[b], St[b], y[b])
            s = average_precision_score(y[b], m.predict_proba(Sq[b], St[b]))
            if s > bs: bs, best = s, sc
        m = mk(best).fit(Sq[tr], St[tr], y[tr], Sq[b], St[b], y[b])
        clean[te] = m.predict_proba(Sq[te], St[te]); bias[te] = m.bias.item()
        for l in LAMS: Z[l][te] = expz(m, Sq[te], St[te], l)
        err = np.abs(1 / (1 + np.exp(-(Z[0.0][te] + bias[te]))) - clean[te]).max()
        print(f"ent={ent} h={h} fold {f} scale={best} max|density-statevector|={err:.1e}", flush=True)
    tag = "TRE" if ent else "TRE_noent"; stored = np.load(f"results/preds/{tag}_trajectory_{h}h.npy")
    print(f"{tag} {h}h stored AUROC {roc_auc_score(y, stored):.4f} rerun {roc_auc_score(y, clean):.4f}", flush=True)
    rng = np.random.default_rng(SEED); rows = []
    for l in LAMS:
        z = np.clip(Z[l], -1, 1)
        sh = [roc_auc_score(y, 2 * rng.binomial(SHOTS, (1 + z) / 2) / SHOTS - 1 + bias) for _ in range(REPS)]
        rows.append({"model": tag, "horizon": h, "lam2": l, "lam1": l / 10, "auroc_exact": roc_auc_score(y, z + bias),
                     "auroc_1024shots_mean": np.mean(sh), "auroc_1024shots_sd": np.std(sh, ddof=1),
                     "std_z": z.std(), "stored_auroc": roc_auc_score(y, stored)})
        np.save(f"results/preds/noise_{tag}_{h}h_{l}.npy", z + bias)
        print({k: (round(float(v), 4) if not isinstance(v, str) else v) for k, v in rows[-1].items()}, flush=True)
    pd.DataFrame(rows).to_csv(f"results/logs/noise_inference_{tag}_{h}.csv", index=False)


if __name__ == "__main__":
    main(sys.argv[1] == "1", int(sys.argv[2]))
