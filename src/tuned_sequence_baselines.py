"""Sequence baselines tuned and refitted under exactly TRE's protocol.

The fixed-setting LSTM/GRU/transformer train on 75% of each training fold. TRE
selects its bandwidth on that 75/25 patient-grouped split by average precision
and is then refitted on the whole training fold, monitored on the 25%. Here each
classical model gets the same treatment: width x learning-rate grid (6 settings),
same split, same criterion, same refit.

Usage: python3 src/tuned_sequence_baselines.py MODEL HORIZON
"""
import os, sys, json, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(__file__))
torch.set_num_threads(1)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.metrics import average_precision_score, roc_auc_score
import splits as S
from lstm_baseline import LSTMNet
from gru_baseline import GRUNet
from transformer_baseline import TransformerNet, n_params
from clustered_inference import clustered_permutation_p
from paired_comparisons import boot_ci

SEED = 20260826
DEMOG = ["age", "sex_male", "weight_kg"]
LRS = [1e-3, 1e-2]
WIDTHS = {"LSTM": [8, 32, 64], "GRU": [8, 32, 64], "Transformer": [8, 16, 32]}
MAKE = {"LSTM": lambda w: LSTMNet(3, hidden=w), "GRU": lambda w: GRUNet(3, hidden=w),
        "Transformer": lambda w: TransformerNet(3, d_model=w)}
T = lambda x: torch.tensor(x, dtype=torch.float32)


def fit(make, tr, va, lr, epochs=120):
    torch.manual_seed(SEED)
    m = make()
    xs, ss, ms, ys = map(T, tr); xv, sv, mv, yv = map(T, va)
    pw = (ys == 0).sum() / (ys == 1).sum().clamp(min=1)
    opt = torch.optim.Adam(m.parameters(), lr=lr, weight_decay=1e-4)
    lf = nn.BCEWithLogitsLoss(pos_weight=pw)
    g = torch.Generator().manual_seed(SEED)
    best, state, pat = np.inf, None, 0
    for _ in range(epochs):
        m.train()
        perm = torch.randperm(len(xs), generator=g)
        for i in range(0, len(xs), 64):
            k = perm[i:i + 64]; opt.zero_grad()
            lf(m(xs[k], ss[k], ms[k]), ys[k]).backward(); opt.step()
        m.eval()
        with torch.no_grad(): vl = lf(m(xv, sv, mv), yv).item()
        if vl < best - 1e-4: best, state, pat = vl, {k: v.clone() for k, v in m.state_dict().items()}, 0
        else:
            pat += 1
            if pat >= 15: break
    m.load_state_dict(state); m.eval()
    return m


def main(name, h):
    full = pd.read_csv("data/processed/eicu_samples.csv"); df = S.load(h)
    sel = full.dropna(subset=[f"y_{h}h"]).index.values
    seq = np.load("data/processed/eicu_seq.npy")[sel]; mask = np.load("data/processed/eicu_mask.npy")[sel]
    y = df[f"y_{h}h"].values.astype(int); g = df.patient.values
    oof = np.full(len(df), np.nan); picks = []
    for tr, te in GroupKFold(n_splits=5).split(df, y, g):
        tdf = df.iloc[tr]
        st = df[DEMOG].fillna(tdf[DEMOG].median()).values.astype(float)
        mu, sd = st[tr].mean(0), st[tr].std(0); sd[sd == 0] = 1; st = (st - mu) / sd
        f = seq[tr].reshape(-1, 2); m0, s0 = f.mean(0), f.std(0); s0[s0 == 0] = 1
        sq = (seq - m0) / s0 * mask[..., None]
        i, j = next(GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=SEED).split(tdf, y[tr], tdf.patient.values))
        a, b = tr[i], tr[j]; D = lambda k: (sq[k], st[k], mask[k], y[k].astype(float))
        best, bs = None, -np.inf
        for w in WIDTHS[name]:
            for lr in LRS:
                m = fit(lambda: MAKE[name](w), D(a), D(b), lr)
                with torch.no_grad(): s = average_precision_score(y[b], m(*map(T, D(b)[:3])).numpy())
                if s > bs: bs, best = s, (w, lr)
        picks.append(best)
        m = fit(lambda: MAKE[name](best[0]), D(tr), D(b), best[1])
        with torch.no_grad(): oof[te] = torch.sigmoid(m(*map(T, D(te)[:3]))).numpy()
    np.save(f"results/preds/{name}tuned_trajectory_{h}h.npy", oof)
    fixed = roc_auc_score(y, np.load(f"results/preds/{name}_trajectory_{h}h.npy"))
    row = {"model": name, "horizon": h, "auroc_fixed": fixed, "auroc_tuned": roc_auc_score(y, oof),
           "auprc_tuned": average_precision_score(y, oof), "picks": json.dumps(picks)}
    print(name, h, "fixed %.4f tuned %.4f" % (fixed, row["auroc_tuned"]), picks, flush=True)
    for q in ("TRE", "QLSTM"):
        pq = np.load(f"results/preds/{q}_trajectory_{h}h.npy")
        row[f"{q}_diff"] = roc_auc_score(y, pq) - row["auroc_tuned"]
        row[f"{q}_lo"], row[f"{q}_hi"] = boot_ci(y, pq, oof, g)
        row[f"{q}_p"] = float(clustered_permutation_p(y, pq, oof, g)[1])
    pd.DataFrame([row]).to_csv(f"results/logs/tuned_seq_{name}_{h}.csv", index=False)
    print("DONE", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items() if k != "picks"}, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
