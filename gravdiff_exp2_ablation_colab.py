# =====================================================================
# GravDiff-EMG  |  Experiment 2 ABLATION: no own Earth/Moon input
# ---------------------------------------------------------------------
# Identical to the main Experiment 2 script except that the diffusion
# model does NOT see the test person's own Earth and Moon strides. It
# predicts Mars from gait, speed and other people's Mars data only
# (residual over the training participants' average Mars profile for
# that gait). Amplitude units are the same as the main experiment.
# Design fixed on 2026-11-29 before any test results were seen.
# =====================================================================
# GravDiff-EMG  |  Experiment 2: personalized Mars-gravity prediction
# ---------------------------------------------------------------------
# Task: for a person never seen in training, predict their Mars (0.38 g)
# EMG strides from their OWN Earth (1.00 g) and Moon (0.17 g) strides.
# Data: 33 matched Earth/Moon/Mars sets (walking 1.11 & 1.39 m/s,
#       skipping 1.39 m/s, running 3.06 m/s) from 11 participants.
# Design: leave-one-participant-out (11 folds), next participant in the
#       ring = validation (checkpoint selection only).
# Models: (1) conditional DDPM (residual over linear interpolation)
#         (2) deterministic U-Net (same backbone, MSE)  -> ablation
#         (3) baselines: Moon-only, Earth-only, linear interpolation,
#             learned-weight interpolation, linear + mean residual,
#             nested-CV ridge, and a simple stride generator.
# Output: /content/GravDiff_Exp2_Results.zip (downloads automatically)
# Runtime: GPU (T4) -- about 1.5-2.5 h for all 11 folds.
# =====================================================================

import os, glob, json, time, zipfile, shutil, math, sys
import numpy as np
import pandas as pd

# ------------------------------- settings ----------------------------
DRY_RUN = os.environ.get("GRAVDIFF_DRY_RUN") == "1"   # pipeline test without training
RUN_DETERMINISTIC = False  # not needed for this ablation
CONDITION_ON_OWN = False   # ablation switch: no own Earth/Moon input
DIFFUSION_STEPS = 1000     # T (same as Experiment 1 after the fix)
BETA_START, BETA_END = 1e-4, 0.02
DIFF_EPOCHS = 400          # max epochs, diffusion
DIFF_EVAL_EVERY = 25       # validation every N epochs (from epoch 50)
DET_EPOCHS = 200           # max epochs, deterministic ablation
DET_EVAL_EVERY = 10
BATCH = 32
LR, WD = 2e-4, 1e-4
EMA_DECAY = 0.999
N_BOOT = 64                # bootstrap conditioning means per set
VAL_SAMPLES = 32           # samples per validation set (DDIM)
DDIM_STEPS = 50
N_GEN = 128                # generated Mars strides per test set (DDPM)
SEED = 2026
W_LIN = (0.38 - 0.17) / (1.00 - 0.17)   # 0.2530
START_FOLD = 1             # change only if told to: first fold to run (1-11)
OUT = "/content/GravDiff_Exp2_Ablation_Results"
DIFF_LABEL = "Diffusion, no own Earth/Moon"
GAITS = {"W": 0, "S": 1, "R": 2}

# ------------------------------- data --------------------------------
def locate_data():
    hits = sorted(glob.glob("/content/**/GravDiff_Exp2_Data*.zip", recursive=True))
    if not hits:
        try:
            from google.colab import files
            print("Upload GravDiff_Exp2_Data.zip ...")
            up = files.upload()
            hits = [os.path.join("/content", k) for k in up if k.startswith("GravDiff_Exp2_Data")]
        except Exception:
            pass
    if not hits:
        sys.exit("GravDiff_Exp2_Data.zip not found. Upload it to /content and run again.")
    root = "/content/exp2_data"
    if not os.path.exists(root):
        with zipfile.ZipFile(hits[0]) as z:
            z.extractall(root)
    for folder, _, files_ in os.walk(root):
        if "exp2_envelopes.npz" in files_:
            return folder
    sys.exit("exp2_envelopes.npz missing inside the zip.")


def build_sets(X, M, ch, rng):
    """One entry per participant x gait x speed set. Units: each channel is
    divided by the mean activation of that set's Earth and Moon strides
    (Mars data are never used for scaling)."""
    sets = {}
    for sid, grp in M.groupby("set_id", sort=True):
        d = dict(participant=grp.participant.iloc[0], gait=grp.gait.iloc[0],
                 speed=float(grp.speed.iloc[0]))
        mask = np.ones(len(ch), bool)
        for rc in grp.rail_channels.dropna():
            for c in str(rc).split(";"):
                if c:
                    mask[ch.index(c)] = False
        d["mask"] = mask
        raw = {}
        for g, key in [(1.0, "E"), (0.17, "Mo"), (0.38, "Ma")]:
            raw[key] = X[grp.index[np.isclose(grp.gravity.values, g)]].astype(np.float32)
        scale = 0.5 * (raw["E"].mean(axis=(0, 2)) + raw["Mo"].mean(axis=(0, 2)))
        d["scale"] = scale
        for k, v in raw.items():
            d[k] = v / scale[None, :, None]
        for k in ["E", "Mo"]:
            n = len(d[k])
            idx = rng.integers(0, n, size=(N_BOOT, n))
            d[k + "_boot"] = d[k][idx].mean(axis=1).astype(np.float32)
        sets[sid] = d
    return sets

# ------------------------------- metrics -----------------------------
def profile_metrics(pred, obs, mask):
    p, o = pred[mask], obs[mask]
    e = p - o
    r_ch = np.nanmean([np.corrcoef(p[j], o[j])[0, 1] for j in range(p.shape[0])])
    return dict(MAE=float(np.mean(np.abs(e))), RMSE=float(np.sqrt(np.mean(e ** 2))),
                r_vec=float(np.corrcoef(p.ravel(), o.ravel())[0, 1]), r_ch=float(r_ch))


def stride_metrics(gen, obs, mask):
    from scipy.stats import wasserstein_distance
    g, o = gen[:, mask], obs[:, mask]
    sd_g, sd_o = g.std(0), o.std(0)
    w1 = np.mean([wasserstein_distance(g[:, j].mean(1), o[:, j].mean(1)) for j in range(g.shape[1])])
    return dict(SD_ratio=float(sd_g.mean() / sd_o.mean()),
                var_err=float(np.mean(np.abs(sd_g - sd_o))), W1=float(w1))

# ------------------------------- baselines ---------------------------
def lin_of(d, E=None, Mo=None):
    E = d["E"].mean(0) if E is None else E
    Mo = d["Mo"].mean(0) if Mo is None else Mo
    return Mo + W_LIN * (E - Mo)


def fit_learned_w(train_sets):
    num = den = 0.0
    for d in train_sets:
        m = d["mask"]
        a = d["E"].mean(0) - d["Mo"].mean(0)
        b = d["Ma"].mean(0) - d["Mo"].mean(0)
        num += np.sum(a[m] * b[m]); den += np.sum(a[m] ** 2)
    return num / den


def mean_residual(train_sets, w=W_LIN):
    res = np.zeros((12, 256)); cnt = np.zeros(12)
    for d in train_sets:
        m = d["mask"]
        E, Mo = d["E"].mean(0), d["Mo"].mean(0)
        r = d["Ma"].mean(0) - (Mo + w * (E - Mo))
        res[m] += r[m]; cnt[m] += 1
    return res / np.maximum(cnt, 1)[:, None]


def ridge_features(d):
    E, Mo = d["E"].mean(0), d["Mo"].mean(0)
    mk = d["mask"][:, None]
    E, Mo = np.where(mk, E, 0), np.where(mk, Mo, 0)
    lin = Mo + W_LIN * (E - Mo)
    oh = np.zeros(3); oh[GAITS[d["gait"]]] = 1
    return np.concatenate([(E - Mo).ravel(), lin.ravel()]), oh, lin


def ridge_fit_predict(train_sets, test_sets, alpha, ncomp):
    from sklearn.decomposition import PCA
    from sklearn.linear_model import Ridge
    F, O, Y = [], [], []
    for d in train_sets:
        f, oh, lin = ridge_features(d)
        F.append(f); O.append(oh)
        Y.append(np.where(d["mask"][:, None], d["Ma"].mean(0) - lin, 0).ravel())
    F, O, Y = np.array(F), np.array(O), np.array(Y)
    k = min(ncomp, len(F) - 1)
    pca = PCA(k).fit(F)
    mdl = Ridge(alpha=alpha).fit(np.hstack([pca.transform(F), 10 * O]), Y)
    out = []
    for d in test_sets:
        f, oh, lin = ridge_features(d)
        z = np.hstack([pca.transform(f[None]), 10 * oh[None]])
        out.append(lin + mdl.predict(z).reshape(12, 256))
    return out


def ridge_nested(train_sets, test_sets):
    """Choose alpha / n components by inner leave-one-participant-out on
    the training participants only, then refit on all of them."""
    grid = [(a, n) for a in [10, 100, 1000, 10000] for n in [3, 5, 10]]
    parts = sorted({d["participant"] for d in train_sets})
    best, best_mae = None, np.inf
    for a, n in grid:
        maes = []
        for p in parts:
            tr = [d for d in train_sets if d["participant"] != p]
            te = [d for d in train_sets if d["participant"] == p]
            for d, pr in zip(te, ridge_fit_predict(tr, te, a, n)):
                maes.append(profile_metrics(pr, d["Ma"].mean(0), d["mask"])["MAE"])
        if np.mean(maes) < best_mae:
            best, best_mae = (a, n), np.mean(maes)
    return ridge_fit_predict(train_sets, test_sets, *best), best


def simple_generator(d, mean_pred, rng, n):
    """Interpolated mean + the person's own stride-to-stride deviations
    (resampled from their Earth and Moon strides)."""
    dev = np.concatenate([d["E"] - d["E"].mean(0), d["Mo"] - d["Mo"].mean(0)])
    return mean_pred[None] + dev[rng.integers(0, len(dev), n)]

def population_reference(sets_):
    """Average Mars profile per gait over the given (training) sets."""
    out = {}
    for g in GAITS:
        acc = np.zeros((12, 256)); cnt = np.zeros(12)
        for d in sets_:
            if d["gait"] == g:
                m = d["mask"]; acc[m] += d["Ma"].mean(0)[m]; cnt[m] += 1
        out[g] = (acc / np.maximum(cnt, 1)[:, None]).astype(np.float32)
    return out

# ------------------------------- model -------------------------------
def make_model_code():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    def sinusoid(t, dim=64):
        half = dim // 2
        f = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
        a = t.float()[:, None] * f[None]
        return torch.cat([a.sin(), a.cos()], 1)

    class Res(nn.Module):
        def __init__(self, cin, cout, emb=128, drop=0.1):
            super().__init__()
            self.n1, self.c1 = nn.GroupNorm(8, cin), nn.Conv1d(cin, cout, 3, padding=1)
            self.e = nn.Linear(emb, cout)
            self.n2, self.c2 = nn.GroupNorm(8, cout), nn.Conv1d(cout, cout, 3, padding=1)
            self.drop = nn.Dropout(drop)
            self.skip = nn.Conv1d(cin, cout, 1) if cin != cout else nn.Identity()

        def forward(self, x, e):
            h = self.c1(F.silu(self.n1(x))) + self.e(e)[:, :, None]
            h = self.c2(self.drop(F.silu(self.n2(h))))
            return h + self.skip(x)

    class Up(nn.Module):
        def __init__(self, c):
            super().__init__()
            self.c = nn.Conv1d(c, c, 3, padding=1)

        def forward(self, x):
            return self.c(F.interpolate(x, scale_factor=2, mode="nearest"))

    class UNet(nn.Module):
        """Input: noisy residual (12) + own Earth mean (12) + own Moon mean (12)
        + channel-validity mask (12) = 48 channels x 256 points."""
        def __init__(self, cin=48, cout=12):
            super().__init__()
            self.t = nn.Sequential(nn.Linear(64, 128), nn.SiLU(), nn.Linear(128, 128))
            self.g = nn.Embedding(3, 128)
            self.s = nn.Sequential(nn.Linear(1, 64), nn.SiLU(), nn.Linear(64, 128))
            self.inc = nn.Conv1d(cin, 64, 3, padding=1)
            self.d1 = Res(64, 64); self.ds1 = nn.Conv1d(64, 64, 4, 2, 1)
            self.d2 = Res(64, 128); self.ds2 = nn.Conv1d(128, 128, 4, 2, 1)
            self.d3 = Res(128, 256)
            self.m1, self.m2 = Res(256, 256), Res(256, 256)
            self.u3 = Res(512, 256); self.us2 = Up(256)
            self.u2 = Res(384, 128); self.us1 = Up(128)
            self.u1 = Res(192, 64)
            self.on = nn.GroupNorm(8, 64)
            self.out = nn.Conv1d(64, cout, 3, padding=1)
            nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

        def forward(self, x, t, gait, speed):
            e = self.t(sinusoid(t)) + self.g(gait) + self.s(speed[:, None])
            h1 = self.d1(self.inc(x), e)
            h2 = self.d2(self.ds1(h1), e)
            h3 = self.d3(self.ds2(h2), e)
            m = self.m2(self.m1(h3, e), e)
            u = self.u3(torch.cat([m, h3], 1), e)
            u = self.u2(torch.cat([self.us2(u), h2], 1), e)
            u = self.u1(torch.cat([self.us1(u), h1], 1), e)
            return self.out(F.silu(self.on(u)))

    return torch, UNet


def speed_norm(s):
    return (s - 1.11) / (3.06 - 1.11)


def train_and_predict(fold, train_sets, val_sets, test_sets, log):
    """Returns dict with diffusion samples and deterministic means for test sets."""
    torch, UNet = make_model_code()
    import copy
    dev = "cuda"
    torch.manual_seed(SEED + fold); np.random.seed(SEED + fold)

    # ---- training tensors ----
    Ma, sidx = [], []
    for i, d in enumerate(train_sets):
        Ma.append(d["Ma"]); sidx += [i] * len(d["Ma"])
    Ma = torch.tensor(np.concatenate(Ma), device=dev)
    sidx = torch.tensor(sidx, device=dev)
    bootE = torch.tensor(np.stack([d["E_boot"] for d in train_sets]), device=dev)
    bootM = torch.tensor(np.stack([d["Mo_boot"] for d in train_sets]), device=dev)
    masks = torch.tensor(np.stack([d["mask"] for d in train_sets]).astype(np.float32), device=dev)
    gaits = torch.tensor([GAITS[d["gait"]] for d in train_sets], device=dev)
    speeds = torch.tensor([speed_norm(d["speed"]) for d in train_sets], device=dev, dtype=torch.float32)
    pop = population_reference(train_sets)
    ref_of = (lambda d: lin_of(d)) if CONDITION_ON_OWN else (lambda d: pop[d["gait"]])
    refs_train = torch.tensor(np.stack([pop[d["gait"]] for d in train_sets]), device=dev)
    # residual scale (training data only)
    r_all = np.concatenate([(d["Ma"] - ref_of(d)[None])[:, d["mask"]].ravel() for d in train_sets])
    sigma_y = float(np.std(r_all))
    N = len(Ma)

    betas = torch.linspace(BETA_START, BETA_END, DIFFUSION_STEPS, device=dev)
    alphas = 1 - betas
    ab = torch.cumprod(alphas, 0)
    ab_prev = torch.cat([torch.ones(1, device=dev), ab[:-1]])
    post_var = betas * (1 - ab_prev) / (1 - ab)

    def batch(ix):
        s = sidx[ix]
        k = torch.randint(0, N_BOOT, (len(ix),), device=dev)
        E, Mo = bootE[s, k], bootM[s, k]
        m = masks[s][:, :, None]
        if CONDITION_ON_OWN:
            lin = Mo + W_LIN * (E - Mo)
            cond = torch.cat([E * m, Mo * m, m.expand(-1, -1, 256)], 1)
        else:
            lin = refs_train[s]
            cond = torch.cat([torch.zeros_like(E), torch.zeros_like(Mo), m.expand(-1, -1, 256)], 1)
        y = (Ma[ix] - lin) / sigma_y * m
        return y, cond, m, gaits[s], speeds[s]

    def cond_for(sets_):
        C, L, Mk, G, S = [], [], [], [], []
        for d in sets_:
            E, Mo = d["E"].mean(0), d["Mo"].mean(0)
            m = d["mask"].astype(np.float32)[:, None]
            if not CONDITION_ON_OWN:
                E, Mo = np.zeros_like(E), np.zeros_like(Mo)
            C.append(np.concatenate([E * m, Mo * m, np.repeat(m, 256, 1)]))
            L.append(ref_of(d)); Mk.append(d["mask"])
            G.append(GAITS[d["gait"]]); S.append(speed_norm(d["speed"]))
        return (torch.tensor(np.stack(C), device=dev), np.stack(L), Mk,
                torch.tensor(G, device=dev), torch.tensor(S, device=dev, dtype=torch.float32))

    @torch.no_grad()
    def ddim(net, cond, g, s, n, seed):
        gen = torch.Generator(device=dev).manual_seed(seed)
        B = cond.shape[0]
        c = cond.repeat_interleave(n, 0); gg = g.repeat_interleave(n); ss = s.repeat_interleave(n)
        x = torch.randn((B * n, 12, 256), device=dev, generator=gen)
        tau = np.linspace(DIFFUSION_STEPS - 1, 0, DDIM_STEPS).round().astype(int)
        for i, t in enumerate(tau):
            tt = torch.full((B * n,), int(t), device=dev)
            eps = net(torch.cat([x, c], 1), tt, gg, ss)
            t = int(t)
            x0 = ((x - (1 - ab[t]).sqrt() * eps) / ab[t].sqrt()).clamp(-20, 20)
            a_prev = ab[int(tau[i + 1])] if i + 1 < len(tau) else torch.tensor(1.0, device=dev)
            x = a_prev.sqrt() * x0 + (1 - a_prev).sqrt() * eps
        return x.view(B, n, 12, 256)

    @torch.no_grad()
    def ddpm(net, cond, g, s, n, seed):
        gen = torch.Generator(device=dev).manual_seed(seed)
        B = cond.shape[0]
        c = cond.repeat_interleave(n, 0); gg = g.repeat_interleave(n); ss = s.repeat_interleave(n)
        x = torch.randn((B * n, 12, 256), device=dev, generator=gen)
        for t in range(DIFFUSION_STEPS - 1, -1, -1):
            tt = torch.full((B * n,), t, device=dev)
            eps = net(torch.cat([x, c], 1), tt, gg, ss)
            mean = (x - betas[t] / (1 - ab[t]).sqrt() * eps) / alphas[t].sqrt()
            if t > 0:
                x = mean + post_var[t].sqrt() * torch.randn(x.shape, device=dev, generator=gen)
            else:
                x = mean
        return x.view(B, n, 12, 256)

    def val_mae(pred_means, sets_):
        return float(np.mean([profile_metrics(p, d["Ma"].mean(0), d["mask"])["MAE"]
                              for p, d in zip(pred_means, sets_)]))

    vc, vlin, vmask, vg, vs = cond_for(val_sets)
    tc, tlin, tmask, tg, ts = cond_for(test_sets)
    out = {"sigma_y": sigma_y, "n_train_strides": N, "n_train_sets": len(train_sets)}

    def run(kind):
        net = UNet().to(dev)
        ema = copy.deepcopy(net).eval()
        opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WD)
        ema_p, net_p = list(ema.parameters()), list(net.parameters())
        epochs = DIFF_EPOCHS if kind == "diffusion" else DET_EPOCHS
        every = DIFF_EVAL_EVERY if kind == "diffusion" else DET_EVAL_EVERY
        start_eval = 50 if kind == "diffusion" else 10
        best, best_ep, best_state, curve = np.inf, 0, None, []
        t0 = time.time()
        for ep in range(1, epochs + 1):
            net.train(); perm = torch.randperm(N, device=dev); tot = 0.0
            for b in range(0, N, BATCH):
                ix = perm[b:b + BATCH]
                y, cond, m, g, s = batch(ix)
                if kind == "diffusion":
                    t = torch.randint(0, DIFFUSION_STEPS, (len(ix),), device=dev)
                    eps = torch.randn_like(y)
                    xt = ab[t].sqrt()[:, None, None] * y + (1 - ab[t]).sqrt()[:, None, None] * eps
                    pred = net(torch.cat([xt, cond], 1), t, g, s)
                    target = eps
                else:
                    t = torch.zeros(len(ix), dtype=torch.long, device=dev)
                    pred = net(torch.cat([torch.zeros_like(y), cond], 1), t, g, s)
                    target = y
                loss = ((pred - target) ** 2 * m).sum() / (m.sum() * 256)
                opt.zero_grad(set_to_none=True); loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
                with torch.no_grad():
                    torch._foreach_mul_(ema_p, EMA_DECAY)
                    torch._foreach_add_(ema_p, net_p, alpha=1 - EMA_DECAY)
                tot += loss.item() * len(ix)
            if ep >= start_eval and ep % every == 0:
                if kind == "diffusion":
                    smp = ddim(ema, vc, vg, vs, VAL_SAMPLES, SEED).mean(1).cpu().numpy()
                else:
                    tz = torch.zeros(len(vc), dtype=torch.long, device=dev)
                    with torch.no_grad():
                        smp = ema(torch.cat([torch.zeros((len(vc), 12, 256), device=dev), vc], 1), tz, vg, vs).cpu().numpy()
                vm = val_mae(vlin + sigma_y * smp, val_sets)
                curve.append((ep, tot / N, vm))
                log(f"    [{kind}] epoch {ep:3d}  loss {tot / N:.4f}  val MAE {vm:.4f}  ({time.time() - t0:.0f}s)")
                if vm < best:
                    best, best_ep = vm, ep
                    best_state = {k: v.detach().clone() for k, v in ema.state_dict().items()}
        ema.load_state_dict(best_state)
        return ema, dict(best_val_mae=best, best_epoch=best_ep, curve=curve, train_s=time.time() - t0)

    net, info = run("diffusion")
    t0 = time.time()
    smp = ddpm(net, tc, tg, ts, N_GEN, SEED + 100 + fold).cpu().numpy()
    out["diffusion"] = tlin[:, None] + sigma_y * smp            # (sets, N_GEN, 12, 256)
    info["sample_s"] = time.time() - t0
    out["diffusion_info"] = info
    if RUN_DETERMINISTIC:
        net, info = run("deterministic")
        tz = torch.zeros(len(tc), dtype=torch.long, device=dev)
        with torch.no_grad():
            p = net(torch.cat([torch.zeros((len(tc), 12, 256), device=dev), tc], 1), tz, tg, ts).cpu().numpy()
        out["deterministic"] = tlin + sigma_y * p
        out["deterministic_info"] = info
    return out


def dry_predict(fold, train_sets, val_sets, test_sets, log):
    """Pipeline test without a GPU: linear + mean residual + noise."""
    rng = np.random.default_rng(fold)
    res = mean_residual(train_sets)
    gen = []
    for d in test_sets:
        mu = lin_of(d) + res
        gen.append(mu[None] + 0.3 * rng.standard_normal((N_GEN, 12, 256)))
    return {"diffusion": np.stack(gen), "deterministic": np.stack([lin_of(d) + res for d in test_sets]),
            "diffusion_info": {"best_epoch": 0}, "deterministic_info": {"best_epoch": 0},
            "sigma_y": 1.0, "n_train_strides": 0, "n_train_sets": len(train_sets)}

# ------------------------------- main --------------------------------
def main():
    os.makedirs(OUT, exist_ok=True)
    log_path = os.path.join(OUT, "log.txt")

    def log(msg):
        print(msg, flush=True)
        with open(log_path, "a") as f:
            f.write(msg + "\n")

    if not DRY_RUN:
        import torch
        if not torch.cuda.is_available():
            sys.exit("No GPU. Runtime > Change runtime type > T4 GPU, then run again.")
        log(f"GPU: {torch.cuda.get_device_name(0)} | torch {torch.__version__}")

    root = locate_data()
    X = np.load(os.path.join(root, "exp2_envelopes.npz"))["X"]
    M = pd.read_csv(os.path.join(root, "exp2_metadata.csv"))
    ch = json.load(open(os.path.join(root, "exp2_channels.json")))
    S = build_sets(X, M, ch, np.random.default_rng(SEED))
    sids = sorted(S)
    parts = sorted({S[s]["participant"] for s in sids})
    log(f"Data: {X.shape[0]} strides, {len(sids)} sets, {len(parts)} participants")

    predict = dry_predict if DRY_RUN else train_and_predict
    for fi, p in enumerate(parts, start=1):
        if fi < START_FOLD:
            continue
        fdir = os.path.join(OUT, f"fold_{fi:02d}_{p}")
        if os.path.exists(os.path.join(fdir, "results.csv")):
            log(f"Fold {fi:02d} ({p}) already done, skipping.")
            continue
        os.makedirs(fdir, exist_ok=True)
        vp = parts[fi % len(parts)]
        test = [S[s] for s in sids if S[s]["participant"] == p]
        val = [S[s] for s in sids if S[s]["participant"] == vp]
        train = [S[s] for s in sids if S[s]["participant"] not in (p, vp)]
        nontest = train + val            # baselines need no validation set
        test_ids = [s for s in sids if S[s]["participant"] == p]
        log(f"\n=== Fold {fi:02d}: test {p} ({len(test)} sets), validation {vp}, train {len(train)} sets ===")
        t0 = time.time()
        res = predict(fi, train, val, test, log)
        rng = np.random.default_rng(SEED + 500 + fi)

        # baselines
        by_gait = {}
        for d in test:
            gset = [x for x in nontest if x["gait"] == d["gait"]]
            if d["gait"] not in by_gait:
                w = fit_learned_w(gset)
                by_gait[d["gait"]] = (w, mean_residual(gset), mean_residual(gset, w))
        ridge_preds, ridge_hp = ridge_nested(nontest, test)
        pop_ref = population_reference(nontest)

        rows = []
        for k, (sid, d) in enumerate(zip(test_ids, test)):
            E, Mo, Ma = d["E"].mean(0), d["Mo"].mean(0), d["Ma"].mean(0)
            w, res0, resw = by_gait[d["gait"]]
            lin = lin_of(d)
            preds = {
                "Moon-only": Mo, "Earth-only": E, "Linear interpolation": lin,
                "Linear, learned weight": Mo + w * (E - Mo),
                "Linear + mean residual": lin + res0,
                "Learned weight + mean residual": Mo + w * (E - Mo) + resw,
                "Ridge (nested CV)": ridge_preds[k],
                "Population mean (no own shape)": pop_ref[d["gait"]],
                DIFF_LABEL: res["diffusion"][k].mean(0),
            }
            if "deterministic" in res:
                preds["Deterministic U-Net"] = res["deterministic"][k]
            for name, pr in preds.items():
                row = dict(fold=fi, participant=p, set_id=sid, gait=d["gait"], speed=d["speed"],
                           method=name, n_mars=len(d["Ma"]), **profile_metrics(pr, Ma, d["mask"]))
                if name.startswith("Diffusion"):
                    row.update(stride_metrics(res["diffusion"][k], d["Ma"], d["mask"]))
                rows.append(row)
            simp = simple_generator(d, lin + res0, rng, N_GEN)
            row = dict(fold=fi, participant=p, set_id=sid, gait=d["gait"], speed=d["speed"],
                       method="Simple generator (lin+res+own variability)", n_mars=len(d["Ma"]),
                       **profile_metrics(simp.mean(0), Ma, d["mask"]), **stride_metrics(simp, d["Ma"], d["mask"]))
            rows.append(row)
            np.save(os.path.join(fdir, f"gen_diffusion_noown_{sid}.npy"), res["diffusion"][k].astype(np.float16))
            if "deterministic" in res:
                np.save(os.path.join(fdir, f"pred_deterministic_{sid}.npy"), res["deterministic"][k].astype(np.float32))
        R = pd.DataFrame(rows)
        info = dict(fold=fi, test=p, validation=vp, train_sets=len(train), ridge_hp=list(ridge_hp),
                    sigma_y=res["sigma_y"], n_train_strides=res["n_train_strides"],
                    diffusion=res["diffusion_info"], deterministic=res.get("deterministic_info"),
                    fold_seconds=time.time() - t0, learned_w={g: v[0] for g, v in by_gait.items()})
        json.dump(info, open(os.path.join(fdir, "fold_info.json"), "w"), default=float, indent=1)
        R.to_csv(os.path.join(fdir, "results.csv"), index=False)
        summ = R.groupby("method").MAE.mean().sort_values()
        log(f"Fold {fi:02d} done in {(time.time() - t0) / 60:.1f} min. MAE by method:\n{summ.round(3).to_string()}")
        # safety copy: download this fold right away (small zip)
        fz = shutil.make_archive(f"/content/Ablation_fold_{fi:02d}_{p}", "zip", fdir)
        try:
            from google.colab import files
            files.download(fz)
        except Exception:
            pass

    # ---- combine ----
    R = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(OUT, "fold_*", "results.csv")))])
    R.to_csv(os.path.join(OUT, "results_by_set.csv"), index=False)
    P = R.groupby(["method", "participant"]).mean(numeric_only=True).reset_index()
    P.to_csv(os.path.join(OUT, "results_by_participant.csv"), index=False)
    cols = [c for c in ["MAE", "RMSE", "r_vec", "r_ch", "SD_ratio", "var_err", "W1"] if c in P]
    summary = P.groupby("method")[cols].mean().sort_values("MAE")
    summary.to_csv(os.path.join(OUT, "summary.csv"))
    log("\n===== SUMMARY (mean over participants) =====\n" + summary.round(3).to_string())
    try:
        from scipy.stats import wilcoxon
        piv = P.pivot(index="participant", columns="method", values="MAE")
        d0 = piv[DIFF_LABEL]
        lines = []
        for m in piv.columns:
            if m.startswith("Diffusion"):
                continue
            st = wilcoxon(d0, piv[m], method="exact")
            lines.append(f"  diffusion vs {m:42s} median diff {np.median(d0 - piv[m]):+.3f}  "
                         f"wins {int((d0 < piv[m]).sum())}/{len(d0)}  p={st.pvalue:.4f}")
        log("\nDiffusion vs each method (participant MAE, exact Wilcoxon, uncorrected):\n" + "\n".join(lines))
    except Exception as e:
        log(f"(statistics skipped: {e})")

    zip_path = shutil.make_archive("/content/GravDiff_Exp2_Ablation_Results", "zip", OUT)
    log(f"\nSaved {zip_path}")
    try:
        from google.colab import files
        files.download(zip_path)
    except Exception:
        pass


if __name__ == "__main__":
    main()
