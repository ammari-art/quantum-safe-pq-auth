"""Experiment A (revision): exp_a.py plus stronger baselines (HyPACE+conformal, linear quantile regression, heteroscedastic Gaussian GBR)."""
import json, time
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import QuantileRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import sim

rng = np.random.default_rng(2026)
DEV = list(sim.DEVICES)

# ------------------------------------------------ 1. characterisation (RP2040, nRF52840 on 802.15.4)
char = {}
for dev in ["RP2040 (M0+)", "nRF52840 (M4F)", "ESP32-S3 (LX7)"]:
    for loss in [0.0, 0.025, 0.05, 0.075, 0.10, 0.125, 0.15]:
        for fam in sim.FAM_NAMES:
            lat, en, f = sim.simulate(dev, fam, "IEEE 802.15.4/6LoWPAN", loss, 50, 20000, rng)
            hq, _, _ = sim.hypace_quantiles(dev, fam, "IEEE 802.15.4/6LoWPAN", loss, 50, rng, n=4000)
            char[f"{dev}|{fam}|{loss}"] = dict(p50=float(np.quantile(lat, .5)), p95=float(np.quantile(lat, .95)),
                                               p99=float(np.quantile(lat, .99)), mean=float(lat.mean()),
                                               energy=float(en.mean()), fail=float(f.mean()),
                                               hp50=float(hq[0]), hp95=float(hq[1]), hp99=float(hq[2]))
# CCDF samples for figure
ccdf = {}
for fam in sim.FAM_NAMES:
    lat, _, _ = sim.simulate("RP2040 (M0+)", fam, "IEEE 802.15.4/6LoWPAN", 0.10, 50, 50000, rng)
    ccdf[fam] = np.sort(lat)[::25].tolist()
# all links summary for RP2040 & nRF at moderate loss
links_tab = {}
for dev in ["RP2040 (M0+)", "nRF52840 (M4F)"]:
    for link in sim.LINK_NAMES:
        L = sim.LINKS[link]
        loss = min(0.05, L["loss"][1]); rtt = float(np.mean(L["rtt"]))
        for fam in sim.FAM_NAMES:
            lat, en, f = sim.simulate(dev, fam, link, loss, rtt, 20000, rng)
            links_tab[f"{dev}|{link}|{fam}"] = dict(p50=float(np.quantile(lat, .5)), p99=float(np.quantile(lat, .99)),
                                                    energy=float(en.mean()))
print("characterisation done")

# ------------------------------------------------ 2. scenario dataset
def make_scen(dev, n_scen, n_hs):
    rows = []
    for _ in range(n_scen):
        fam = sim.FAM_NAMES[rng.integers(6)]
        link = sim.LINK_NAMES[rng.integers(4)]
        L = sim.LINKS[link]
        loss = float(rng.uniform(*L["loss"])); rtt = float(rng.uniform(*L["rtt"]))
        hq, _, _ = sim.hypace_quantiles(dev, fam, link, loss, rtt, rng, n=400)
        lat, _, _ = sim.simulate(dev, fam, link, loss, rtt, n_hs, rng)
        sf = sim.static_features(dev, fam, link, loss, rtt)
        sf.update(fam_idx=sim.FAM_NAMES.index(fam), link_idx=sim.LINK_NAMES.index(link),
                  hp50=np.log(hq[0]), hp95=np.log(hq[1]), hp99=np.log(hq[2]), device=dev)
        rows.append((sf, lat))
    return rows

t0 = time.time()
TRAIN = {d: make_scen(d, 400, 150) for d in DEV}
TEST = {d: make_scen(d, 120, 1500) for d in DEV}
print("dataset", time.time() - t0)

BASE_F = ["client_crypto_ms", "server_crypto_ms", "total_bytes", "max_flight_bytes", "n_frames", "n_flights",
          "payload", "rate", "frame_ovh", "ll_retries", "rtt", "loss", "kem_auth", "pq", "fam_idx", "link_idx"]
HYB_F = BASE_F + ["hp50", "hp95", "hp99"]


def explode(rows, feats):
    X = np.vstack([np.repeat([[r[0][f] for f in feats]], len(r[1]), axis=0) for r in rows])
    y = np.concatenate([r[1] for r in rows])
    g = np.concatenate([np.full(len(r[1]), i) for i, r in enumerate(rows)])
    return X, y, g


def fit_q(X, y, q):
    m = HistGradientBoostingRegressor(loss="quantile", quantile=q, max_iter=250, learning_rate=0.08,
                                      max_leaf_nodes=31, random_state=0)
    m.fit(X, np.log(y))
    return m


def conformal_offset(m, X, y, alpha):
    s = np.log(y) - m.predict(X)
    n = len(s)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    return np.sort(s)[min(k, n) - 1]


def evaluate(train_rows, test_rows, feats, alpha=0.05):
    idx = rng.permutation(len(train_rows))
    ncal = int(0.2 * len(train_rows))
    cal = [train_rows[i] for i in idx[:ncal]]; tr = [train_rows[i] for i in idx[ncal:]]
    Xtr, ytr, _ = explode(tr, feats); Xc, yc, _ = explode(cal, feats)
    m95 = fit_q(Xtr, ytr, 0.95); m99 = fit_q(Xtr, ytr, 0.99)
    off = conformal_offset(m95, Xc, yc, alpha)
    res = dict(ape99=[], ape95=[], cov_raw=[], cov_cqr=[], width=[])
    for sf, lat in test_rows:
        x = np.array([[sf[f] for f in feats]])
        p95 = np.exp(m95.predict(x)[0]); p99 = np.exp(m99.predict(x)[0]); U = p95 * np.exp(off)
        e95, e99 = np.quantile(lat, .95), np.quantile(lat, .99)
        res["ape99"].append(abs(p99 - e99) / e99); res["ape95"].append(abs(p95 - e95) / e95)
        res["cov_raw"].append(float((lat <= p95).mean())); res["cov_cqr"].append(float((lat <= U).mean()))
        res["width"].append(U / e95)
    return {k: float(np.mean(v)) for k, v in res.items()} | {"offset": float(off)}, m99


def hypace_eval(test_rows):
    ape99, ape95, cov = [], [], []
    for sf, lat in test_rows:
        hp95, hp99 = np.exp(sf["hp95"]), np.exp(sf["hp99"])
        e95, e99 = np.quantile(lat, .95), np.quantile(lat, .99)
        ape99.append(abs(hp99 - e99) / e99); ape95.append(abs(hp95 - e95) / e95); cov.append(float((lat <= hp95).mean()))
    return dict(ape99=float(np.mean(ape99)), ape95=float(np.mean(ape95)), cov_raw=float(np.mean(cov)))



def baselines_eval(train_rows, test_rows, alpha=0.05):
    """Stronger baselines, same split rule and conformal calibration as evaluate()."""
    rb_ = np.random.default_rng(99)  # own generator: leaves the original results unchanged
    idx = rb_.permutation(len(train_rows)); ncal = int(0.2 * len(train_rows))
    cal = [train_rows[i] for i in idx[:ncal]]; tr = [train_rows[i] for i in idx[ncal:]]
    Xtr, ytr, _ = explode(tr, HYB_F); Xc, yc, _ = explode(cal, HYB_F)
    ly = np.log(ytr); sub = rb_.choice(len(ly), min(20000, len(ly)), replace=False)
    out = {}
    # (1) HyPACE + split-conformal (no learning): calibrate HyPACE's own p95
    hc = np.log(yc) - Xc[:, HYB_F.index("hp95")]
    off_h = np.sort(hc)[min(int(np.ceil((len(hc) + 1) * (1 - alpha))), len(hc)) - 1]
    # (2) linear quantile regression on the hybrid features (log target), standardized
    lq95 = make_pipeline(StandardScaler(), QuantileRegressor(quantile=0.95, alpha=0.0, solver="highs")).fit(Xtr[sub], ly[sub])
    lq99 = make_pipeline(StandardScaler(), QuantileRegressor(quantile=0.99, alpha=0.0, solver="highs")).fit(Xtr[sub], ly[sub])
    off_l = conformal_offset(lq95, Xc, yc, alpha)
    # (3) heteroscedastic Gaussian GBR on log latency: mean and log-variance models
    gm = HistGradientBoostingRegressor(max_iter=250, learning_rate=0.08, max_leaf_nodes=31, random_state=0).fit(Xtr, ly)
    res2 = (ly - gm.predict(Xtr)) ** 2
    gv = HistGradientBoostingRegressor(max_iter=250, learning_rate=0.08, max_leaf_nodes=31, random_state=0).fit(Xtr, np.log(res2 + 1e-6))
    sd = lambda X: np.sqrt(np.exp(gv.predict(X)))
    sc = (np.log(yc) - gm.predict(Xc)) / sd(Xc)
    off_g = np.sort(sc)[min(int(np.ceil((len(sc) + 1) * (1 - alpha))), len(sc)) - 1]
    acc = {k: dict(ape99=[], ape95=[], cov_raw=[], cov_cqr=[], width=[]) for k in ["hypace_cqr", "linear_qr", "gauss_gbr"]}
    for sf, lat in test_rows:
        x = np.array([[sf[f] for f in HYB_F]])
        e95, e99 = np.quantile(lat, .95), np.quantile(lat, .99)
        h95, h99 = np.exp(sf["hp95"]), np.exp(sf["hp99"])
        l95, l99 = np.exp(lq95.predict(x)[0]), np.exp(lq99.predict(x)[0])
        mu, s_ = gm.predict(x)[0], sd(x)[0]
        g95, g99 = np.exp(mu + 1.6449 * s_), np.exp(mu + 2.3263 * s_)
        for k, p95, p99, U in [("hypace_cqr", h95, h99, h95 * np.exp(off_h)), ("linear_qr", l95, l99, l95 * np.exp(off_l)),
                               ("gauss_gbr", g95, g99, np.exp(mu + off_g * s_))]:
            a = acc[k]; a["ape99"].append(abs(p99 - e99) / e99); a["ape95"].append(abs(p95 - e95) / e95)
            a["cov_raw"].append(float((lat <= p95).mean())); a["cov_cqr"].append(float((lat <= U).mean())); a["width"].append(U / e95)
    return {k: {m: float(np.mean(v)) for m, v in a.items()} for k, a in acc.items()}


lodo = {}
for d in DEV:
    tr = [r for dd in DEV if dd != d for r in TRAIN[dd]]
    te = TEST[d]
    rb, _ = evaluate(tr, te, BASE_F)
    rh, _ = evaluate(tr, te, HYB_F)
    lodo[d] = dict(hypace=hypace_eval(te), ml=rb, hybrid=rh) | baselines_eval(tr, te)
    print(d, json.dumps(lodo[d]))

# in-distribution (all devices) + importance
tr_all = [r for d in DEV for r in TRAIN[d]]
te_all = [r for d in DEV for r in TEST[d]]
indist = dict(hypace=hypace_eval(te_all))
indist["ml"], _ = evaluate(tr_all, te_all, BASE_F)
indist["hybrid"], m99 = evaluate(tr_all, te_all, HYB_F)
print("in-dist", json.dumps(indist))

Xi, yi, _ = explode(te_all[::6], HYB_F)
sub = rng.choice(len(yi), 20000, replace=False)
def pinball(est, X, y):
    r = np.log(y) - est.predict(X)
    return -np.mean(np.maximum(0.99 * r, (0.99 - 1) * r))
pi = permutation_importance(m99, Xi[sub], yi[sub], scoring=pinball, n_repeats=5, random_state=0)
imp = sorted(zip(HYB_F, pi.importances_mean.tolist()), key=lambda t: -t[1])

# scatter data predicted vs empirical p99 (in-distribution hybrid + hypace)
scatter = []
for sf, lat in te_all[::3]:
    x = np.array([[sf[f] for f in HYB_F]])
    scatter.append((float(np.quantile(lat, .99)), float(np.exp(m99.predict(x)[0])), float(np.exp(sf["hp99"]))))

json.dump(dict(char=char, ccdf=ccdf, links=links_tab, lodo=lodo, indist=indist, importance=imp,
               scatter=scatter, n_train_rows=int(sum(len(r[1]) for r in tr_all)),
               n_test_scen=len(te_all)), open("res_a2.json", "w"))
print("done")
