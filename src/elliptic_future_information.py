# %% [markdown]
# # Future information in the Elliptic Bitcoin data: training runs and tables
# Trains 35 cells (model, column set, pipeline arm) with 10 seeds each and writes every table used in the article.
# The data owner states (Kaggle page, known issues, 9 December 2026) that columns f23-f94 (address history) and f131-f166 (child transactions) use information from after the transaction.
# f1 is the time step, L1-L93 are f2-f94 and A1-A72 are f95-f166, so the unflagged set is L1-L21 plus A1-A36 (57 columns).
# Column sets: AF_noTS = 165 columns, CF_noTS = 57 unflagged, CB_noTS = the same 57 with backward links only, NA_noTS = 93 (no address history), NF_noTS = 129 (no child transactions).
# Models: rf, rf30 (matched forest), xgb, mlp, sage, gt_nossl (GT), gt_ssl (GT-SSL), gt_ssl_pl (GT-SSL-PL).
# Arms: I = restricted to steps 1-34; I+sc, I+ssl, I+lv, I+pl, I+lvpl = scaler, pre-training pool, communities, pseudo-label pool, or the last two opened to all steps; T = all open.
# %%
# ===================== SETTINGS =====================
import os as _os
VERSION = "v1"
OUTPUT_DIR = _os.environ.get("ELLIPTIC_OUT", "./elliptic_output")
TRAIN_END, VAL_START, TEST_START, DARK_STEP, LAST_STEP = 29, 30, 35, 43, 49    # train 1-29 | tune 30-34 | test 35-49
CUTOFF = TEST_START - 1
P = dict(seeds=list(range(10)), tab_models=["rf", "xgb"], ssl_epochs=30, ft_epochs=40, pl_rounds=2, d=128, layers=4, heads=8, rf_trees=500, boot=2000, walks_eval=4)
MAIN_FEAT = "AF_noTS"      # the time step is never a model input
BUDGETS = [0.005, 0.01, 0.02, 0.05]; K_ALERTS = [100, 250, 500, 1000]; FPR_TARGET = 0.01
GATES = dict(MARGIN=0.03, PL_HIGH=0.90, PL_MED=0.70, PL_COMM=0.70)      # equivalence margin; pseudo-label rules
WALK_LEN, RESTART = 8, 0.15

# %%
# ===================== SETUP =====================
import os, sys, json, time, zipfile, shutil, random, warnings, urllib.request
from pathlib import Path
warnings.filterwarnings("ignore")
LOCAL_DUMMY = os.environ.get("ELLIPTIC_DUMMY") == "1"      # synthetic data and tiny models: checks that the code runs, gives no result
if LOCAL_DUMMY:
    P.update(d=32, layers=1, heads=2, rf_trees=30, ssl_epochs=2, ft_epochs=2, boot=50)
    GATES.update(PL_HIGH=0.55, PL_MED=0.30)      # lets the tiny model reach both pseudo-label stages
import numpy as np, pandas as pd
import scipy.stats as st
import scipy.sparse as sp
import torch, torch.nn as nn, torch.nn.functional as F
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score, average_precision_score, roc_curve
from statsmodels.stats.multitest import multipletests
import xgboost as xgb
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
if DEVICE != "cuda" and not LOCAL_DUMMY: print("WARNING: no GPU found; the graph transformers will be very slow.")
if LOCAL_DUMMY: torch.set_num_threads(1)
def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
set_seed(0)
print(f"device={DEVICE} | torch={torch.__version__} | xgboost={xgb.__version__}" + (" | SYNTHETIC TEST DATA, NOT A RESULT" if LOCAL_DUMMY else ""))

# %%
# ===================== DIRECTORIES =====================
ROOT = Path(OUTPUT_DIR); DATA = ROOT / "data"; OUT = ROOT
SUB = {k: OUT / k for k in ["config", "data_audit", "checkpoints", "predictions", "tables"]}
for p_ in [DATA, *SUB.values()]: p_.mkdir(parents=True, exist_ok=True)
def _retry(fn, tries=5):
    for i in range(tries):
        try: return fn()
        except OSError:
            if i == tries - 1: raise
            time.sleep(5 * (i + 1))
def save_csv(df, path): _retry(lambda: df.to_csv(path, index=False)); print(f"saved {path} shape={df.shape}")
def save_text(txt, path): _retry(lambda: Path(path).write_text(txt, encoding="utf-8")); print(f"saved {path}")
STATUS = ROOT / "run_log.md"
def status(msg):
    line = f"- {time.strftime('%Y-%m-%d %H:%M:%S')} | {msg}"; print(line, flush=True)
    for _k in range(3):
        try:
            with open(STATUS, "a") as f: f.write(line + "\n")
            break
        except OSError: time.sleep(2)
def safe_save(obj, path, tries=5):
    import tempfile as _tf
    tmp = os.path.join(_tf.gettempdir(), "ss_" + os.path.basename(str(path))); torch.save(obj, tmp)
    for i in range(tries):
        try: shutil.copyfile(tmp, str(path) + ".tmp"); os.replace(str(path) + ".tmp", str(path)); break
        except OSError:
            if i == tries - 1: raise
            time.sleep(5 * (i + 1))
    try: os.remove(tmp)
    except OSError: pass
status("START")

# %% [markdown]
# ## 1. Helpers

# %%
def http_get(url, out, retries=4):
    for k in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 elliptic-audit"})
            with urllib.request.urlopen(req, timeout=300) as r, open(out, "wb") as f:
                first = r.read(1 << 16)
                if first[:15].lower().startswith(b"<!doctype html") or first[:6].lower().startswith(b"<html"): raise RuntimeError("HTML returned instead of data")
                f.write(first); shutil.copyfileobj(r, f)
            return out
        except Exception as e: print(f"  retry {k+1}/{retries}: {type(e).__name__}: {e}"); time.sleep(2 ** k)
    raise RuntimeError(f"Download failed: {url}. Fix: re-run (finished files are skipped).")
def tost(d, margin):
    """two one-sided t-tests; returns p for 'diff > -margin', p for 'diff < +margin', and the TOST p (max)."""
    d = np.asarray(d, float); d = d[~np.isnan(d)]
    if len(d) < 2 or d.std(ddof=1) == 0: return np.nan, np.nan, np.nan
    p_lo = st.ttest_1samp(d, -margin, alternative="greater").pvalue; p_hi = st.ttest_1samp(d, margin, alternative="less").pvalue; return p_lo, p_hi, max(p_lo, p_hi)
def tci(d):
    d = np.asarray(d, float); d = d[~np.isnan(d)]; n = len(d); m = d.mean() if n else np.nan
    if n < 2: return m, np.nan, np.nan, np.nan, np.nan, np.nan
    sd = d.std(ddof=1); h = st.t.ppf(0.975, n - 1) * sd / np.sqrt(n)
    p = st.ttest_1samp(d, 0).pvalue if sd > 0 else (0.0 if m != 0 else 1.0)
    return m, sd, m - h, m + h, p, (m / sd if sd > 0 else np.nan)

# %% [markdown]
# ## 2. Data: the three Elliptic files (Kaggle, or the PyTorch Geometric mirror)

# %%
N_LOCAL, N_AGG = 93, 72          # Elliptic: col 0 = time step, 93 local, 72 aggregate (166 features)
def make_dummy(dest):
    """Synthetic graph with the file layout of Elliptic. 49 steps x 4 nodes, intra-step edges, illicit prior falls at step 43."""
    rng = np.random.default_rng(7); rows, cls, edges = [], [], []; tid = 1000
    for t in range(1, LAST_STEP + 1):
        ids = []
        for k in range(4):
            tid += 1; ids.append(tid); u = rng.random()
            lab = "unknown" if u < 0.15 else ("1" if u < (0.45 if t < DARK_STEP else 0.25) else "2")
            x = rng.normal(0, 1, 165)
            if lab == "1": x[:10] += 1.5
            rows.append([tid, t] + list(np.round(x, 5))); cls.append([tid, lab])
        for a in range(len(ids) - 1): edges.append([ids[a], ids[a + 1]])
    d = dest / "elliptic_bitcoin_dataset"; d.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(d / "elliptic_txs_features.csv", header=False, index=False)
    pd.DataFrame(cls, columns=["txId", "class"]).to_csv(d / "elliptic_txs_classes.csv", index=False)
    pd.DataFrame(edges, columns=["txId1", "txId2"]).to_csv(d / "elliptic_txs_edgelist.csv", index=False)
    (dest / ".complete").write_text("dummy"); return dest
def get_elliptic():
    dest = DATA / "elliptic"
    if (dest / ".complete").exists(): return dest
    dest.mkdir(parents=True, exist_ok=True)
    if LOCAL_DUMMY: return make_dummy(dest)
    try:
        import kagglehub; pth = Path(kagglehub.dataset_download("ellipticco/elliptic-data-set"))
        if list(pth.rglob("elliptic_txs_features.csv")):
            (dest / "SRC.txt").write_text("Kaggle ellipticco/elliptic-data-set\n"); (dest / "PATH.txt").write_text(str(pth)); (dest / ".complete").write_text("ok"); return dest
    except Exception as e: print("Kaggle download not available, using the PyTorch Geometric mirror:", type(e).__name__)
    d = dest / "elliptic_bitcoin_dataset"; d.mkdir(exist_ok=True)
    for f in ["features", "edgelist", "classes"]:
        if (d / f"elliptic_txs_{f}.csv").exists(): continue
        z = dest / f"{f}.zip"; http_get(f"https://data.pyg.org/datasets/elliptic/elliptic_txs_{f}.csv.zip", z)
        with zipfile.ZipFile(z) as zf: zf.extractall(d)
        z.unlink()
    (dest / "SRC.txt").write_text("PyG mirror https://data.pyg.org/datasets/elliptic/ (same three CSVs as Kaggle ellipticco/elliptic-data-set)\n"); (dest / ".complete").write_text("ok"); return dest
CACHE = ROOT / "elliptic_arrays.npz"
def build_from_raw():
    """download and parse; returns compact arrays."""
    eroot = get_elliptic()
    ebase = Path((eroot / "PATH.txt").read_text().strip()) if (eroot / "PATH.txt").exists() else eroot
    ff = lambda name: next(Path(ebase).rglob(name))
    feat = pd.read_csv(ff("elliptic_txs_features.csv"), header=None)
    feat.columns = ["txId", "ts"] + [f"L{i}" for i in range(1, N_LOCAL + 1)] + [f"A{i}" for i in range(1, N_AGG + 1)]
    cls = pd.read_csv(ff("elliptic_txs_classes.csv")); edg = pd.read_csv(ff("elliptic_txs_edgelist.csv"))
    cls["y"] = cls["class"].astype(str).map({"1": 1, "2": 0}).fillna(-1).astype(int)
    nodes = feat.merge(cls[["txId", "y"]], on="txId", how="left").fillna({"y": -1}).reset_index(drop=True)
    nodes["y"] = nodes.y.astype(int); N = len(nodes)
    id2i = pd.Series(np.arange(N), index=nodes.txId.values)
    src = id2i.reindex(edg.iloc[:, 0].values).values; dst = id2i.reindex(edg.iloc[:, 1].values).values
    okE = ~(np.isnan(src) | np.isnan(dst)); src, dst = src[okE].astype(np.int64), dst[okE].astype(np.int64)
    TS = nodes.ts.values.astype(int); Y = nodes.y.values
    XALL = nodes[["ts"] + [f"L{i}" for i in range(1, N_LOCAL + 1)] + [f"A{i}" for i in range(1, N_AGG + 1)]].values.astype(np.float32)
    meta = dict(edges_unmatched=int((~okE).sum()), src=(eroot / "SRC.txt").read_text().strip() if (eroot / "SRC.txt").exists() else str(eroot))
    return dict(txid=nodes.txId.values.astype(np.int64), XALL=XALL, TS=TS, Y=Y, src=src, dst=dst, meta=json.dumps(meta))
if CACHE.exists():
    _c = np.load(CACHE, allow_pickle=False); status(f"data: reused {CACHE.name}")
else:
    _c = build_from_raw(); np.savez_compressed(CACHE, **_c); status(f"data cache written: {CACHE} ({CACHE.stat().st_size/1e6:.0f} MB)")
XALL, TS, Y, src, dst = _c["XALL"].astype(np.float32), _c["TS"].astype(int), _c["Y"].astype(int), _c["src"].astype(np.int64), _c["dst"].astype(np.int64)
META = json.loads(str(_c["meta"])); N = len(TS)
nodes = pd.DataFrame({"txId": _c["txid"], "ts": TS, "y": Y}); cross_step = int((TS[src] != TS[dst]).sum())
FEATS = {"AF_noTS": np.arange(1, 166),
         "CB_noTS": np.r_[np.arange(1, 22), np.arange(94, 130)],          # same 57 columns, used with the backward-only graph
         "CF_noTS": np.r_[np.arange(1, 22), np.arange(94, 130)],          # L1-L21 (f2-f22) + A1-A36 (f95-f130): columns not flagged by the owner
         "NA_noTS": np.r_[np.arange(1, 22), np.arange(94, 166)],          # address-history columns L22-L93 (f23-f94) removed
         "NF_noTS": np.arange(1, 130)}                                     # forward-neighbour columns A37-A72 (f131-f166) removed
assert [len(FEATS[k]) for k in ("AF_noTS", "CF_noTS", "NA_noTS", "NF_noTS")] == [165, 57, 93, 129]
_flag = np.r_[np.arange(22, 94), np.arange(130, 166)]                      # column index = f-number minus 1
assert not np.intersect1d(FEATS["NA_noTS"], np.arange(22, 94)).size and not np.intersect1d(FEATS["NF_noTS"], np.arange(130, 166)).size
assert not np.intersect1d(FEATS["CF_noTS"], _flag).size and np.array_equal(np.union1d(FEATS["CF_noTS"], _flag), FEATS["AF_noTS"])
def feat_matrix(name): return XALL[:, FEATS[name]]
lab = Y >= 0
TR = np.where(lab & (TS <= TRAIN_END))[0]; VA = np.where(lab & (TS >= VAL_START) & (TS <= CUTOFF))[0]; TE = np.where(lab & (TS >= TEST_START))[0]
assert not (set(TS[TR]) & set(TS[TE])) and not (set(TS[VA]) & set(TS[TE])), "LEAKAGE: time steps shared across splits"
aud = nodes.groupby("ts").agg(n=("y", "size"), illicit=("y", lambda s: int((s == 1).sum())), licit=("y", lambda s: int((s == 0).sum())), unknown=("y", lambda s: int((s == -1).sum()))).reset_index()
aud["illicit_rate_labelled"] = aud.illicit / (aud.illicit + aud.licit).clip(lower=1)
save_csv(aud, SUB["data_audit"] / "elliptic_per_step.csv")
AUD = pd.DataFrame([dict(nodes=N, edges=len(src), edges_unmatched=META["edges_unmatched"], cross_step_edges=cross_step, illicit=int((Y == 1).sum()), licit=int((Y == 0).sum()),
                         unknown=int((Y == -1).sum()), train_nodes=len(TR), val_nodes=len(VA), test_nodes=len(TE), test_illicit=int((Y[TE] == 1).sum()),
                         illicit_rate_train=float(Y[TR].mean()), illicit_rate_35_42=float(Y[TE][TS[TE] < DARK_STEP].mean()), illicit_rate_43_49=float(Y[TE][TS[TE] >= DARK_STEP].mean()))])
save_csv(AUD, SUB["data_audit"] / "elliptic_audit.csv")
status(f"Elliptic: {N} nodes, {len(src)} edges, cross-step edges {cross_step}; train {len(TR)} val {len(VA)} test {len(TE)}")

# %% [markdown]
# ## 3. Pipeline arms, scaling, graph, and random walks

# %%
# Each step is "past" (steps 1-34) or "all" (49 steps; test labels are never used). Thresholds, the 1% false-alarm cut-off, and early stopping use steps 30-34 only.
RULES = {"I":     dict(scaler="past", ssl="past", louvain="past", pl="past"),
         "I+sc":  dict(scaler="all",  ssl="past", louvain="past", pl="past"),
         "I+ssl": dict(scaler="past", ssl="all",  louvain="past", pl="past"),
         "I+lv":  dict(scaler="past", ssl="past", louvain="all",  pl="past"),
         "I+pl":  dict(scaler="past", ssl="past", louvain="past", pl="all"),
         "I+lvpl": dict(scaler="past", ssl="past", louvain="all", pl="all"),
         "T":     dict(scaler="all",  ssl="all",  louvain="all",  pl="all")}
PAST = TS <= CUTOFF
def rmask(rule): return np.ones(N, bool) if rule == "all" else PAST
def assert_protocol(protocol, **sets):
    """fails loudly if any channel declared "past" touches a node after the cut-off, or if a test label enters training."""
    for ch, idx in sets.items():
        if RULES[protocol].get(ch) == "past" and len(idx): assert TS[idx].max() <= CUTOFF, f"PROTOCOL VIOLATION: {protocol} channel {ch} uses step {TS[idx].max()}"
    for ch in ("train_labels",):
        if ch in sets and len(sets[ch]): assert TS[sets[ch]].max() <= TRAIN_END, "PROTOCOL VIOLATION: labels after step 29 used for training"
save_text(json.dumps(dict(RULES=RULES, cutoff=CUTOFF, train="1-29", val="30-34 (thresholds, early stopping, recall@1%FPR calibration)", test="35-49",
                          note="Elliptic edges are intra-step; message passing cannot reach other steps"), indent=1),
          SUB["config"] / "arms.json")
def scaled(featname, fit_mask):
    X = feat_matrix(featname)
    sc = StandardScaler().fit(X[fit_mask]); Z = sc.transform(X).astype(np.float32); return np.clip(np.nan_to_num(Z), -10, 10)
GRAPH = {"backward": False}
def csr(mask):
    keep = mask[src] & mask[dst]; s, d = src[keep], dst[keep]
    if GRAPH["backward"]:      # row = spending transaction, column = the earlier transaction it spends from; the edge list runs txId1 -> txId2 along the payment
        A = sp.coo_matrix((np.ones(len(s), np.float32), (d, s)), shape=(N, N)).tocsr(); A.sum_duplicates(); A.data[:] = 1.0; return A
    A = sp.coo_matrix((np.ones(2 * len(s), np.float32), (np.r_[s, d], np.r_[d, s])), shape=(N, N)).tocsr(); A.sum_duplicates(); A.data[:] = 1.0; return A
def set_graph(backward):
    global A_FULL, DEG
    if GRAPH.get("set") == backward: return
    GRAPH["backward"] = backward; GRAPH["set"] = backward; A_FULL = csr(np.ones(N, bool)); DEG = np.asarray(A_FULL.sum(1)).ravel()
set_graph(False)
def walk_table(A, Z):
    """transition weights: (1 + cos(z_u, z_v))/2 x deg(v)^-1/2 (similar neighbours preferred, hubs penalised)."""
    A = A.tocsr(); rows = np.repeat(np.arange(N), np.diff(A.indptr)); cols = A.indices
    zn = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-8)
    w = (1 + np.einsum("ij,ij->i", zn[rows], zn[cols])) / 2 * (1 / np.sqrt(np.maximum(DEG[cols], 1))) + 1e-6
    tot = np.bincount(rows, w, N); cw = np.zeros_like(w)
    if len(w):
        c = np.cumsum(w); prev = np.r_[0.0, c][A.indptr[:-1]]          # cumulative weight before each row's first edge
        cw = (c - prev[rows]) / tot[rows] + rows        # monotone across rows: row r occupies (r, r+1]
    return dict(indptr=A.indptr, indices=cols, cw=cw, deg=np.diff(A.indptr))
def sample_walks(tab, starts, rng, L=WALK_LEN, restart=RESTART, edge_drop=0.0):
    """returns node ids (n, L) and hop index (n, L): 0 = start, 1-3 = hops since last restart (capped)."""
    n = len(starts); W = np.zeros((n, L), np.int64); H = np.zeros((n, L), np.int64); cur = starts.copy(); hop = np.zeros(n, np.int64); W[:, 0] = starts
    for t in range(1, L):
        r = rng.random(n); has = tab["deg"][cur] > 0
        if edge_drop > 0: has &= rng.random(n) > edge_drop
        nxt = cur.copy()
        if has.any() and len(tab["cw"]):
            q = cur[has] + rng.random(has.sum()) * (1 - 1e-9) + 1e-12
            j = np.searchsorted(tab["cw"], q, side="left"); j = np.clip(j, tab["indptr"][cur[has]], tab["indptr"][cur[has] + 1] - 1); nxt[has] = tab["indices"][j]
        moved = has & (r >= restart); hop = np.where(r < restart, 0, np.where(moved, np.minimum(hop + 1, 3), hop))
        cur = np.where(r < restart, starts, np.where(moved, nxt, cur)); W[:, t] = cur; H[:, t] = hop
    return W, H

# %% [markdown]
# ## 4. Models

# %%
def class_w(y): pos = max(1, (y == 1).sum()); neg = max(1, (y == 0).sum()); return torch.tensor([len(y) / (2 * neg), len(y) / (2 * pos)], dtype=torch.float32, device=DEVICE)
def fit_tab(model, Z, seed, trees, train_idx=None):
    tr = TR if train_idx is None else train_idx
    if model in ("rf", "rf30"):      # rf30: same share of candidate columns per split as 50 of 165
        m = RandomForestClassifier(n_estimators=trees, max_features=max(1, round(Z.shape[1] * 50 / 165)) if model == "rf30" else 50 if Z.shape[1] > 50 else "sqrt", n_jobs=-1 if not LOCAL_DUMMY else 1, random_state=seed, class_weight=None)
    else:
        m = xgb.XGBClassifier(n_estimators=40 if LOCAL_DUMMY else 400, max_depth=6, learning_rate=0.1, subsample=0.9, colsample_bytree=0.8, tree_method="hist",
                              device="cuda" if DEVICE == "cuda" else "cpu", random_state=seed, n_jobs=1 if LOCAL_DUMMY else -1, eval_metric="logloss")
    m.fit(Z[tr], Y[tr]); t0 = time.time(); p = m.predict_proba(Z)[:, 1]; INF_T["sec"] = time.time() - t0; INF_T["n"] = len(Z); return p
class SAGE(nn.Module):
    def __init__(s, f, h=64, agg=True):
        super().__init__(); s.agg = agg; s.l1s, s.l2s = nn.Linear(f, h), nn.Linear(h, h); s.l1n, s.l2n = (nn.Linear(f, h), nn.Linear(h, h)) if agg else (None, None)
        s.bn1, s.bn2 = nn.BatchNorm1d(h), nn.BatchNorm1d(h); s.out = nn.Linear(h, 2); s.dp = nn.Dropout(0.3)
    def forward(s, x, A=None):
        h = s.l1s(x) + (s.l1n(torch.sparse.mm(A, x)) if s.agg else 0); h = s.dp(F.relu(s.bn1(h)))
        h = s.l2s(h) + (s.l2n(torch.sparse.mm(A, h)) if s.agg else 0); h = s.dp(F.relu(s.bn2(h))); return s.out(h)
def sp_torch(A):
    A = sp.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A; A = A.tocoo()
    return torch.sparse_coo_tensor(np.vstack([A.row, A.col]), A.data.astype(np.float32), A.shape).coalesce().to(DEVICE)
def val_auprc(p): return average_precision_score(Y[VA], p[VA]) if len(np.unique(Y[VA])) > 1 else -np.mean((p[VA] - Y[VA]) ** 2)
def fit_gnn(model, Z, seed, protocol, epochs):
    """full-batch. T: training pass over all nodes (batch statistics include the test period); I: steps up to the cut-off only."""
    set_seed(seed); x = torch.tensor(Z, device=DEVICE); agg = model == "sage"
    net = SAGE(Z.shape[1], 64, agg).to(DEVICE); opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=5e-4); w = class_w(Y[TR])
    A_all = sp_torch(A_FULL) if agg else None
    if RULES[protocol]["scaler"] == "all" and protocol == "T": sub = np.arange(N); A_tr = A_all
    else:
        sub = np.where(TS <= CUTOFF)[0]; A_s = A_FULL[sub][:, sub]; A_tr = sp_torch(A_s) if agg else None
    pos = pd.Series(np.arange(len(sub)), index=sub); tr_local = torch.tensor(pos.reindex(TR).values, device=DEVICE); ytr = torch.tensor(Y[TR], device=DEVICE)
    xs = x[torch.tensor(sub, device=DEVICE)]; best, best_state, bad = -1e9, None, 0
    for ep in range(epochs * 5):
        net.train(); out = net(xs, A_tr); loss = F.cross_entropy(out[tr_local], ytr, weight=w); opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad(): p = torch.softmax(net(x, A_all), 1)[:, 1].cpu().numpy()
        v = val_auprc(p)
        if v > best: best, bad, best_state = v, 0, {k: t.detach().clone() for k, t in net.state_dict().items()}
        else: bad += 1
        if bad >= 25: break
    net.load_state_dict(best_state); net.eval()
    t0 = time.time()
    with torch.no_grad(): p = torch.softmax(net(x, A_all), 1)[:, 1].cpu().numpy()
    INF_T["sec"] = time.time() - t0; INF_T["n"] = N; return p
class GT(nn.Module):
    """compact graph transformer: token = linear(node features) + hop embedding (0-3) + position; the encoding of the start token is read out."""
    def __init__(s, f, d, layers, heads):
        super().__init__(); s.inp = nn.Linear(f, d); s.hop = nn.Embedding(4, d); s.pos = nn.Embedding(WALK_LEN, d); s.mask_tok = nn.Parameter(torch.zeros(f))
        s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, heads, 2 * d, 0.1, batch_first=True, norm_first=True), layers)
        s.norm = nn.LayerNorm(d); s.rec = nn.Linear(d, f); s.proj = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, d)); s.head = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Dropout(0.2), nn.Linear(d, 2))
    def encode(s, xw, hw):
        t = s.inp(xw) + s.hop(hw) + s.pos(torch.arange(xw.shape[1], device=xw.device))[None]; return s.norm(s.enc(t))[:, 0]
def walks_to_t(Zt, W, H): return Zt[torch.from_numpy(W).to(DEVICE)], torch.from_numpy(H).to(DEVICE)
def gt_predict(net, Zt, tab, idx, seed, k):
    net.eval(); rng = np.random.default_rng(10_000 + seed); out = np.zeros(len(idx)); bs = 256 if LOCAL_DUMMY else 4096
    with torch.no_grad():
        for _ in range(k):
            W, H = sample_walks(tab, idx, rng); ps = []
            for s0 in range(0, len(idx), bs):
                xw, hw = walks_to_t(Zt, W[s0:s0 + bs], H[s0:s0 + bs]); ps.append(torch.softmax(net.head(net.encode(xw, hw)).float(), 1)[:, 1].cpu().numpy())
            out += np.concatenate(ps) / k
    return out
def pretrain(net, Zt, tab, pool, seed, epochs, tag):
    ck = SUB["checkpoints"] / f"{tag}.pt"
    if ck.exists(): net.load_state_dict(torch.load(ck, map_location=DEVICE, weights_only=False)["model"]); return net
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3 if LOCAL_DUMMY else 5e-4, weight_decay=1e-4); bs = 32 if LOCAL_DUMMY else 512; rng = np.random.default_rng(seed)
    for ep in range(epochs):
        net.train(); perm = rng.permutation(pool); ls = []
        for s0 in range(0, len(perm), bs):
            b = perm[s0:s0 + bs]
            if len(b) < 4: continue
            W1, H1 = sample_walks(tab, b, rng, edge_drop=0.2); W2, H2 = sample_walks(tab, b, rng, edge_drop=0.2)
            x1, h1 = walks_to_t(Zt, W1, H1); x2, h2 = walks_to_t(Zt, W2, H2)
            x1 = x1 + 0.1 * torch.randn_like(x1); x2 = x2 * (torch.rand_like(x2) > 0.1) + 0.1 * torch.randn_like(x2)
            m = torch.rand(len(b), Zt.shape[1], device=DEVICE) < 0.15; xm = x1.clone(); xm[:, 0] = torch.where(m, net.mask_tok.expand_as(m), x1[:, 0])
            e1 = net.encode(xm, h1); e2 = net.encode(x2, h2)
            l_rec = ((net.rec(e1) - Zt[torch.from_numpy(b).to(DEVICE)]) ** 2)[m].mean() if m.any() else torch.zeros((), device=DEVICE)
            z1, z2 = F.normalize(net.proj(e1), dim=1), F.normalize(net.proj(e2), dim=1); lg = z1 @ z2.T / 0.1; lab_ = torch.arange(len(b), device=DEVICE)
            loss = l_rec + (F.cross_entropy(lg, lab_) + F.cross_entropy(lg.T, lab_)) / 2
            opt.zero_grad(); loss.backward(); opt.step(); ls.append(loss.item())
        print(f"  {tag} pretext ep{ep} loss {np.mean(ls):.3f}", flush=True)
    safe_save({"model": net.state_dict()}, ck); return net
def finetune(net, Zt, tab, tr_idx, tr_y, seed, epochs):
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3 if LOCAL_DUMMY else 3e-4, weight_decay=1e-4); bs = 32 if LOCAL_DUMMY else 512; rng = np.random.default_rng(seed + 1)
    w = class_w(tr_y); yt = torch.tensor(tr_y, device=DEVICE); best, best_state, bad = -1e9, None, 0
    for ep in range(epochs):
        net.train(); perm = rng.permutation(len(tr_idx))
        for s0 in range(0, len(perm), bs):
            j = perm[s0:s0 + bs]; W, H = sample_walks(tab, tr_idx[j], rng); xw, hw = walks_to_t(Zt, W, H)
            loss = F.cross_entropy(net.head(net.encode(xw, hw)), yt[torch.from_numpy(j).to(DEVICE)], weight=w); opt.zero_grad(); loss.backward(); opt.step()
        v = val_auprc_idx(gt_predict(net, Zt, tab, VA, seed, 1))
        if v > best: best, bad, best_state = v, 0, {k: t.detach().clone() for k, t in net.state_dict().items()}
        else: bad += 1
        if bad >= 6: break
    net.load_state_dict(best_state); return net
def val_auprc_idx(pv): return average_precision_score(Y[VA], pv) if len(np.unique(Y[VA])) > 1 else -np.mean((pv - Y[VA]) ** 2)
LOUV = {}
def louvain(key, mask):
    if key in LOUV: return LOUV[key]
    import networkx as nx
    keep = mask[src] & mask[dst]; G = nx.Graph(); G.add_nodes_from(np.where(mask)[0]); G.add_edges_from(zip(src[keep].tolist(), dst[keep].tolist()))
    comm = np.full(N, -1);
    for c, members in enumerate(nx.community.louvain_communities(G, resolution=1.0, seed=0)): comm[list(members)] = c
    LOUV[key] = comm; return comm
def pseudo_labels(p, pool, protocol, mask, labelled_idx):
    """stage 1: max prob >= 0.90; stage 2: 0.70-0.90 accepted when >= 70 % of the community's (labelled + stage-1) nodes share the class."""
    pr = p[pool]; conf = np.maximum(pr, 1 - pr); cls_ = (pr >= 0.5).astype(int)
    hi = conf >= GATES["PL_HIGH"]; acc_idx, acc_y = list(pool[hi]), list(cls_[hi])
    comm = louvain(protocol, mask); known = pd.DataFrame({"c": comm[np.r_[labelled_idx, pool[hi]]], "y": np.r_[Y[labelled_idx], cls_[hi]]})
    known = known[known.c >= 0]; sup = known.groupby("c").y.agg(["mean", "size"])
    med = (conf >= GATES["PL_MED"]) & ~hi
    for i, c in zip(pool[med], cls_[med]):
        cm = comm[i]
        if cm in sup.index and sup.loc[cm, "size"] >= 3 and (sup.loc[cm, "mean"] if c == 1 else 1 - sup.loc[cm, "mean"]) >= GATES["PL_COMM"]: acc_idx.append(i); acc_y.append(c)
    return np.array(acc_idx, np.int64), np.array(acc_y, np.int64)

# %% [markdown]
# ## 5. Job runner: every job writes one prediction file; all metrics are computed from these files

# %%
INF_T = {}
def save_pred(df, out, tries=5):
    import tempfile as _tf
    tmp = os.path.join(_tf.gettempdir(), "pred_" + out.name); df.to_parquet(tmp); assert len(pd.read_parquet(tmp)) == len(VA) + len(TE)
    for i in range(tries):
        try: shutil.copyfile(tmp, str(out) + ".tmp"); os.replace(str(out) + ".tmp", str(out)); break
        except OSError:
            if i == tries - 1: raise
            time.sleep(5 * (i + 1))
    os.remove(tmp)
def run_job(model, protocol, featname, seed, variant=""):
    tag = f"{model}{variant}_{protocol}_{featname}_s{seed}_{VERSION}"; out = SUB["predictions"] / f"{tag}.parquet"
    if out.exists(): return out
    set_graph(featname == "CB_noTS"); rule = RULES[protocol]; set_seed(seed); t0 = time.time(); Z = scaled(featname, rmask(rule["scaler"])); assert_protocol(protocol, scaler=np.where(rmask(rule["scaler"]))[0], train_labels=TR)
    if model in ("rf", "rf30", "xgb"): p = fit_tab(model, Z, seed, P["rf_trees"])
    elif model in ("mlp", "sage"): p = fit_gnn(model, Z, seed, protocol, P["ft_epochs"])
    else:
        Zt = torch.tensor(Z, device=DEVICE); tab = walk_table(csr(PAST), Z)       # supervised walks: training-period graph
        tab_inf = walk_table(A_FULL, Z)       # inference graph: each test step is visited only through its own (intra-step) edges
        pre_pool = np.where(rmask(rule["ssl"]))[0]; tab_pre = walk_table(csr(rmask(rule["ssl"])), Z); assert_protocol(protocol, ssl=pre_pool)
        set_seed(seed); net = GT(Z.shape[1], P["d"], P["layers"], P["heads"]).to(DEVICE)
        if model in ("gt_ssl", "gt_ssl_pl"):
            enc_tag = f"enc_sc{rule['scaler']}_ssl{rule['ssl']}_{featname}_s{seed}_e{P['ssl_epochs']}_{VERSION}"     # shared by configs with the same scaler/pretext rules
            net = pretrain(net, Zt, tab_pre, pre_pool, seed, P["ssl_epochs"], enc_tag)
        set_seed(seed + 50_000)      # fine-tuning starts from the same random state whether the encoder was trained or loaded
        tr_idx, tr_y = TR, Y[TR]
        net = finetune(net, Zt, tab, tr_idx, tr_y, seed, P["ft_epochs"])
        if model == "gt_ssl_pl":
            pl_pool = np.setdiff1d(np.where(rmask(rule["pl"]))[0], np.r_[TR, VA]); assert_protocol(protocol, pl=pl_pool)   # "all": test-period nodes (labels hidden); val never pseudo-labelled
            for r in range(P["pl_rounds"]):
                p_all = gt_predict(net, Zt, tab_inf, pl_pool, seed, 1); pfull = np.zeros(N); pfull[pl_pool] = p_all
                ai, ay = pseudo_labels(pfull, pl_pool, rule["louvain"], rmask(rule["louvain"]), TR)
                status(f"  {tag} PL round {r+1}: {len(ai)} pseudo-labels ({int(ay.sum()) if len(ai) else 0} illicit; test-period {int((TS[ai] >= TEST_START).sum()) if len(ai) else 0})")
                net = finetune(net, Zt, tab, np.r_[TR, ai], np.r_[Y[TR], ay], seed + 100 * (r + 1), max(2, P["ft_epochs"] // 2))
        p = np.zeros(N); idx = np.r_[VA, TE]; t1 = time.time(); p[idx] = gt_predict(net, Zt, tab_inf, idx, seed, P["walks_eval"]); INF_T["sec"] = time.time() - t1; INF_T["n"] = len(idx)
        del net, Zt
        if DEVICE == "cuda": torch.cuda.empty_cache()
    idx = np.r_[VA, TE]
    pd.DataFrame({"node": idx, "ts": TS[idx], "y": Y[idx], "p": p[idx].astype(np.float32), "split": np.r_[["val"] * len(VA), ["test"] * len(TE)],
                  "job_sec": time.time() - t0, "inf_ms_per_1k": 1000 * INF_T.get("sec", np.nan) / max(1, INF_T.get("n", 1)) * 1000}).pipe(save_pred, out)
    print(f"  {tag} done in {time.time()-t0:.0f}s", flush=True); return out

# %% [markdown]
# ## 6. The 350 jobs (35 cells, 10 seeds); finished jobs are skipped when the script is started again

# %%
JOBS = []; CLEAN = "CF_noTS"
for seed in P["seeds"]:      # seed by seed, so that an interrupted run still holds complete pairs
    for fs in [MAIN_FEAT, CLEAN, "NA_noTS", "NF_noTS"]:
        for m in P["tab_models"] + ["sage", "mlp"]: JOBS.append((m, "I", fs, seed, ""))
    for m in ["sage", "mlp"]: JOBS.append((m, "T", CLEAN, seed, ""))
    JOBS.append(("rf30", "I", CLEAN, seed, ""))
    for m in ["sage", "gt_nossl", "gt_ssl"]: JOBS.append((m, "I", "CB_noTS", seed, ""))
    for m in ["gt_nossl", "gt_ssl", "gt_ssl_pl"]: JOBS += [(m, "I", MAIN_FEAT, seed, ""), (m, "I", CLEAN, seed, "")]
    JOBS.append(("gt_ssl_pl", "I+lvpl", MAIN_FEAT, seed, ""))
    for pr in ["I+sc", "I+ssl", "I+lv", "I+pl", "I+lvpl", "T"]: JOBS.append(("gt_ssl_pl", pr, CLEAN, seed, ""))
status(f"{len(JOBS)} jobs planned")
for k, (m, pr, fs, seed, v) in enumerate(JOBS):
    try: run_job(m, pr, fs, seed, v)
    except Exception as e:
        status(f"JOB FAILED {m} {pr} {fs} s{seed}: {type(e).__name__}: {str(e)[:200]}")
        if "out of memory" in str(e).lower() and DEVICE == "cuda": torch.cuda.empty_cache()
    if (k + 1) % 5 == 0: status(f"jobs {k+1}/{len(JOBS)}")

# %% [markdown]
# ## 7. Metrics: tuned threshold, F1, AUPRC, alert budgets, recall at a false-positive rate of 1%

# %%
def parse(fp):
    stem = fp.stem.replace(f"_{VERSION}", ""); seed = int(stem.rsplit("_s", 1)[1]); rest = stem.rsplit("_s", 1)[0]
    for fs in ["AF_noTS", "CF_noTS", "CB_noTS", "NA_noTS", "NF_noTS"]:
        if rest.endswith("_" + fs): featname = fs; rest = rest[: -len(fs) - 1]; break
    model, protocol = rest.rsplit("_", 1); return model, protocol, featname, seed
over, step_rows, bud_rows, fpr_rows = [], [], [], []
for fp in sorted(SUB["predictions"].glob(f"*_{VERSION}.parquet")):
    model, protocol, featname, seed = parse(fp)
    d = pd.read_parquet(fp); va, te = d[d.split == "val"], d[d.split == "test"]
    grid = np.unique(np.r_[np.quantile(va.p, np.linspace(0, 1, 201)), 0.5]); f1v = [f1_score(va.y, va.p >= t, zero_division=0) for t in grid]; thr = float(grid[int(np.argmax(f1v))])
    licit_v = np.sort(va.p[va.y == 0].values); thr_fpr = float(licit_v[int(np.ceil((1 - FPR_TARGET) * len(licit_v))) - 1]) if len(licit_v) else 0.5
    key = dict(model=model, protocol=protocol, featset=featname, seed=seed)
    yt, pt = te.y.values, te.p.values; two = len(np.unique(yt)) > 1
    over.append(dict(key, thr_val=thr, f1_val=float(max(f1v)), job_sec=float(d.job_sec.iloc[0]), inf_ms_per_1k=float(d.inf_ms_per_1k.iloc[0]), f1_illicit=f1_score(yt, pt >= thr, zero_division=0), f1_at_05=f1_score(yt, pt >= 0.5, zero_division=0),
                     precision=precision_score(yt, pt >= thr, zero_division=0), recall=recall_score(yt, pt >= thr, zero_division=0),
                     auprc=average_precision_score(yt, pt) if two else np.nan, auroc=roc_auc_score(yt, pt) if two else np.nan,
                     f1_35_42=f1_score(yt[te.ts < DARK_STEP], pt[te.ts < DARK_STEP] >= thr, zero_division=0), f1_43_49=f1_score(yt[te.ts >= DARK_STEP], pt[te.ts >= DARK_STEP] >= thr, zero_division=0)))
    for t, g in te.groupby("ts"):
        y_, p_ = g.y.values, g.p.values; licit = np.sort(p_[y_ == 0]); fr = {}
        if len(licit) and (y_ == 1).any():
            fpr, tpr, _ = roc_curve(y_, p_); fr["recall_at_1fpr_oracle"] = float(np.interp(FPR_TARGET, fpr, tpr))
        fr["recall_at_1fpr_valcal"] = float((p_[y_ == 1] >= thr_fpr).mean()) if (y_ == 1).any() else np.nan
        fr["realised_fpr_valcal"] = float((licit >= thr_fpr).mean()) if len(licit) else np.nan
        step_rows.append(dict(key, ts=int(t), n=len(g), illicit=int(y_.sum()), f1_illicit=f1_score(y_, p_ >= thr, zero_division=0), **fr))
        order = np.argsort(-p_)
        for b in BUDGETS:
            k = max(1, int(round(b * len(g)))); hit = y_[order[:k]].sum()
            bud_rows.append(dict(key, ts=int(t), scope="per_step", budget=b, k=k, precision_at_k=hit / k, recall_at_k=hit / max(1, y_.sum())))
    _b1 = [r_["recall_at_k"] for r_ in bud_rows if r_.get("scope") == "per_step" and r_["budget"] == 0.01 and all(r_[k_] == key[k_] for k_ in key)]
    over[-1]["rec_at_1pct"] = float(np.mean(_b1)) if _b1 else np.nan
    _p1 = [r_["precision_at_k"] for r_ in bud_rows if r_.get("scope") == "per_step" and r_["budget"] == 0.01 and all(r_[k_] == key[k_] for k_ in key)]
    over[-1]["prec_at_1pct"] = float(np.mean(_p1)) if _p1 else np.nan
    order = np.argsort(-pt)
    for k in K_ALERTS:
        k_ = min(k, len(pt)); hit = yt[order[:k_]].sum(); bud_rows.append(dict(key, ts=-1, scope="pooled", budget=k, k=k_, precision_at_k=hit / k_, recall_at_k=hit / max(1, yt.sum())))
    fpr, tpr, _ = roc_curve(yt, pt) if two else (np.array([0, 1]), np.array([0, 1]), None)
    fpr_rows.append(dict(key, recall_at_1fpr_oracle=float(np.interp(FPR_TARGET, fpr, tpr)), recall_at_1fpr_valcal=float((pt[yt == 1] >= thr_fpr).mean()) if (yt == 1).any() else np.nan,
                         realised_fpr_valcal=float((pt[yt == 0] >= thr_fpr).mean()) if (yt == 0).any() else np.nan,
                         r1fpr_35_42=float((pt[(yt == 1) & (te.ts.values < DARK_STEP)] >= thr_fpr).mean()) if ((yt == 1) & (te.ts.values < DARK_STEP)).any() else np.nan,
                         r1fpr_43_49=float((pt[(yt == 1) & (te.ts.values >= DARK_STEP)] >= thr_fpr).mean()) if ((yt == 1) & (te.ts.values >= DARK_STEP)).any() else np.nan))
OV, STEP, BUD, FPR = pd.DataFrame(over), pd.DataFrame(step_rows), pd.DataFrame(bud_rows), pd.DataFrame(fpr_rows)
save_csv(OV, SUB["tables"] / "overall.csv"); save_csv(STEP, SUB["tables"] / "per_step.csv")
if len(STEP):      # per-step F1 with seed t-CI and illicit counts (post-shutdown steps have few illicit cases)
    PSS = STEP.groupby(["model", "protocol", "featset", "ts"]).agg(f1_mean=("f1_illicit", "mean"), f1_sd=("f1_illicit", "std"), n_seeds=("seed", "nunique"), illicit=("illicit", "first"), n=("n", "first")).reset_index()
    PSS["ci_half"] = st.t.ppf(0.975, (PSS.n_seeds - 1).clip(lower=1)) * PSS.f1_sd / np.sqrt(PSS.n_seeds); save_csv(PSS, SUB["tables"] / "per_step_summary.csv")
save_csv(BUD, SUB["tables"] / "budget.csv"); save_csv(FPR, SUB["tables"] / "fpr_budget.csv")
main = OV[OV.featset == MAIN_FEAT]
if len(main): print(main.groupby(["model", "protocol"])[["f1_illicit", "auprc", "f1_35_42", "f1_43_49"]].mean().round(3).to_string())
# node-level bootstrap CI (within time steps) of pooled test F1, first seed of each main configuration
boot_rows = []
for fp in sorted(SUB["predictions"].glob(f"*_s{P['seeds'][0]}_{VERSION}.parquet")):
    model, protocol, featname, seed = parse(fp)
    if featname not in (MAIN_FEAT, CLEAN, "CB_noTS"): continue
    d = pd.read_parquet(fp); te = d[d.split == "test"].reset_index(drop=True); thr = OV[(OV.model == model) & (OV.protocol == protocol) & (OV.featset == featname) & (OV.seed == seed)].thr_val.iloc[0]
    grp = [np.where(te.ts.values == t)[0] for t in np.unique(te.ts)]; rng = np.random.default_rng(0); bs_ = []
    for _ in range(P["boot"]):
        ii = np.concatenate([rng.choice(g, len(g)) for g in grp]); bs_.append(f1_score(te.y.values[ii], te.p.values[ii] >= thr, zero_division=0))
    boot_rows.append(dict(model=model, protocol=protocol, featset=featname, f1=f1_score(te.y, te.p >= thr, zero_division=0), ci_lo=np.percentile(bs_, 2.5), ci_hi=np.percentile(bs_, 97.5), reps=P["boot"]))
save_csv(pd.DataFrame(boot_rows), SUB["tables"] / "bootstrap_f1.csv")

# %% [markdown]
# ## 8. Paired comparisons, Holm adjustment, equivalence tests, summary tables

# %%
METR = ["f1_illicit", "auprc", "f1_at_05"]; M_ = GATES["MARGIN"]; res = []
def ser(model, protocol, fs, metric): return OV[(OV.model == model) & (OV.protocol == protocol) & (OV.featset == fs)].set_index("seed")[metric]
def diff(a, b): j = a.index.intersection(b.index); return (a.loc[j] - b.loc[j]).values
def add(family, name, d, metric):
    m, sd, lo, hi, p, dz = tci(d); pl, ph, pt = tost(d, M_)
    if len(d) > 1 and sd == 0: ph = 0.0 if m < M_ else 1.0; pt = 0.0 if abs(m) < M_ else 1.0      # identical runs: the difference is constant
    res.append(dict(family=family, contrast=name, metric=metric, n_seeds=len(d), diff=m, sd=sd, ci_lo=lo, ci_hi=hi, p=p, d_z=dz, p_tost=pt, p_nonsup=ph))
ALLM = ["rf", "xgb", "sage", "mlp", "gt_nossl", "gt_ssl", "gt_ssl_pl"]; ARMS = ["I+sc", "I+ssl", "I+lv", "I+pl", "I+lvpl", "T"]
for mt in METR:
    for m in ALLM: add("A: 57 minus 165 columns", m, diff(ser(m, "I", CLEAN, mt), ser(m, "I", MAIN_FEAT, mt)), mt)
    for a in ARMS: add("B: channel arm minus I, 57 columns", a, diff(ser("gt_ssl_pl", a, CLEAN, mt), ser("gt_ssl_pl", "I", CLEAN, mt)), mt)
    add("C: I+lvpl minus I, 165 columns", "I+lvpl", diff(ser("gt_ssl_pl", "I+lvpl", MAIN_FEAT, mt), ser("gt_ssl_pl", "I", MAIN_FEAT, mt)), mt)
    for fs, nm in ((CLEAN, "57"), (MAIN_FEAT, "165")):
        for m in ["gt_nossl", "gt_ssl", "gt_ssl_pl"]: add(f"D: graph transformer minus random forest, {nm} columns", m, diff(ser(m, "I", fs, mt), ser("rf", "I", fs, mt)), mt)
        for m in ["sage", "mlp", "xgb"]: add(f"D2: other model minus random forest, {nm} columns", m, diff(ser(m, "I", fs, mt), ser("rf", "I", fs, mt)), mt)
    for m in ["sage", "gt_nossl", "gt_ssl"]:
        add("H: backward-only minus two-way graph, 57 columns", m, diff(ser(m, "I", "CB_noTS", mt), ser(m, "I", CLEAN, mt)), mt)
        add("H2: backward-only graph with 57 columns minus random forest, 57 columns", m, diff(ser(m, "I", "CB_noTS", mt), ser("rf", "I", CLEAN, mt)), mt)
    add("A2: forest with equal column share, 57 minus 165 columns", "rf30", diff(ser("rf30", "I", CLEAN, mt), ser("rf", "I", MAIN_FEAT, mt)), mt)
    for m in ["sage", "mlp"]: add("E: T minus I, 57 columns", m, diff(ser(m, "T", CLEAN, mt), ser(m, "I", CLEAN, mt)), mt)
    for m in ["rf", "xgb", "sage", "mlp"]:
        for fs in ["NA_noTS", "NF_noTS"]: add("F: one group removed minus 165 columns", f"{m} {fs}", diff(ser(m, "I", fs, mt), ser(m, "I", MAIN_FEAT, mt)), mt)
    x = [ser("gt_ssl_pl", a, CLEAN, mt) for a in ("I+lvpl", "I+lv", "I+pl", "I")]; j = x[0].index.intersection(x[1].index).intersection(x[2].index).intersection(x[3].index)
    add("G: interaction (I+lvpl - I+lv - I+pl + I), 57 columns", "interaction", (x[0].loc[j] - x[1].loc[j] - x[2].loc[j] + x[3].loc[j]).values, mt)
CT = pd.DataFrame(res); CT["p_holm"] = np.nan; CT["p_tost_holm"] = np.nan
for (fa, mt), g in CT.groupby(["family", "metric"]):
    for c, o in (("p", "p_holm"), ("p_tost", "p_tost_holm")):
        ok = g.index[g[c].notna()]
        if len(ok): CT.loc[ok, o] = multipletests(CT.loc[ok, c], method="holm")[1]
CT["classification"] = np.where((CT["diff"].abs() >= M_) & (CT.p_holm < 0.05), "material", np.where(CT.p_tost_holm < 0.05, "negligible", "inconclusive"))
save_csv(CT, SUB["tables"] / "contrasts.csv")
SUMM = OV.groupby(["featset", "model", "protocol"]).agg(n=("seed", "nunique"), **{f"{m}_{s_}": (m, s_) for m in METR + ["f1_35_42", "f1_43_49", "prec_at_1pct"] for s_ in ("mean", "std")}, thr_mean=("thr_val", "mean")).reset_index()
save_csv(SUMM, SUB["tables"] / "summary.csv")
# comparisons with the tree references (Holm within metric and reference) and of GraphSAGE with the perceptron (Holm over the three metrics); added after the runs
def pair(a, b, mt, how):
    m, sd, lo, hi, p_, _ = tci(diff(ser(a[0], "I", a[1], mt), ser(b[0], "I", b[1], mt))); return dict(set=how, arm="/".join(a), reference="/".join(b), metric=mt, diff=m, ci_lo=lo, ci_hi=hi, p=p_)
G_ = [("sage", CLEAN), ("gt_nossl", CLEAN), ("gt_ssl", CLEAN), ("gt_ssl_pl", CLEAN), ("sage", "CB_noTS"), ("gt_nossl", "CB_noTS"), ("gt_ssl", "CB_noTS")]
EX = pd.DataFrame([pair(a, (ref, CLEAN), mt, "tree references") for mt in METR for ref in ("xgb", "rf30") for a in G_ + ([("rf30", CLEAN)] if ref == "xgb" else [])]
                  + [pair(("sage", CLEAN), ("mlp", CLEAN), mt, "GraphSAGE and MLP") for mt in METR]); EX["p_holm"] = np.nan
for g in [EX.index[(EX.set == "tree references") & (EX.metric == mt) & (EX.reference == f"{ref}/{CLEAN}")] for mt in METR for ref in ("xgb", "rf30")] + [EX.index[EX.set == "GraphSAGE and MLP"]]:
    if EX.loc[g, "p"].notna().all(): EX.loc[g, "p_holm"] = multipletests(EX.loc[g, "p"], method="holm")[1]
save_csv(EX, SUB["tables"] / "added_comparisons.csv")
# precision among all top-1% alerts of the test steps taken together
b1 = BUD[(BUD.scope == "per_step") & (BUD.budget == 0.01)]; b1 = b1.assign(hit=b1.k * b1.precision_at_k).groupby(["featset", "model", "protocol", "seed"])[["hit", "k"]].sum()
save_csv((b1.hit / b1.k).groupby(["featset", "model", "protocol"]).mean().rename("pooled_precision_top1pct").reset_index(), SUB["tables"] / "alerts_pooled.csv")
exp_ = {f"{m}{v}_{pr}_{fs}_s{sd}_{VERSION}.parquet" for (m, pr, fs, sd, v) in JOBS}; have_ = {f.name for f in SUB["predictions"].glob("*.parquet")}; miss_ = sorted(exp_ - have_)
gpu = torch.cuda.get_device_name(0) if DEVICE == "cuda" else "cpu"
save_text(json.dumps(dict(python=sys.version, torch=torch.__version__, numpy=np.__version__, pandas=pd.__version__, xgboost=xgb.__version__, device=gpu), indent=1), SUB["config"] / "env_lock.json")
save_text(json.dumps(dict(P=P, GATES=GATES, RULES=RULES, FEATS={k: [int(i) + 1 for i in v] for k, v in FEATS.items()}), indent=1, default=str), SUB["config"] / "settings.json")
status(f"{'DONE' if not miss_ else 'INCOMPLETE'} | missing predictions: {miss_ or 'none'}")
