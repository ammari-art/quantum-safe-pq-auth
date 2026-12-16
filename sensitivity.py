"""Sensitivity of the paper's conclusions to the ASSUMED parameters of sim.py.

Each assumed quantity is multiplied by a factor theta (nominal 1). The factor is applied to the
reference emulator ("the real world") only. HyPACE, the trained predictor, its conformal offset,
the shield and the bandit warm start all keep the nominal assumptions, i.e. they are wrong
whenever theta != 1.

usage: python sensitivity.py {fit|run}     (needs sim.py and train_rows.pkl from exp_a.py)
"""
import json, os, pickle, sys, time
from multiprocessing import Pool
import numpy as np
import sim

OUT = os.environ.get("SENS_OUT", ".")
FACTORS = ["ecc", "fndsa", "devscale", "overhead", "rto", "burst_p", "burst_x", "jitter", "radio"]
LABEL = {"ecc": "ECC cost on MCUs", "fndsa": "FN-DSA signing cost on MCUs", "devscale": "Device speed scaling",
         "overhead": "Per-frame overhead", "rto": "Initial retransmission timeout", "burst_p": "Burst probability",
         "burst_x": "Burst severity", "jitter": "Scheduler and RTT jitter", "radio": "Radio power"}
NOM = {k: 1.0 for k in FACTORS}
A154 = "IEEE 802.15.4/6LoWPAN"
DEV = list(sim.DEVICES)


# ------------------------------------------------------------------ perturbed emulator
def op_time(device, kind, op, n, rng, th):
    if kind == "comp44":
        return op_time(device, "mldsa44", op, n, rng, th) + op_time(device, "ecdsa", op, n, rng, th)
    if device == "gateway":
        (tab, mult), mcu = sim.GATEWAY, False
    else:
        tab, mult, _, mcu = sim.DEVICES[device]
        if device not in ("RP2040 (M0+)", "RPi 4 (A72)"):      # the two measured boards are anchors
            mult = mult * th["devscale"]
    s = tab[kind][op]
    if isinstance(s, tuple):
        t = s[1] + s[2] * rng.geometric(s[3], size=n)
    else:
        t = float(s) * rng.lognormal(0, 0.01, n)
    if mcu and kind in ("ecdh", "ecdsa"):
        t = t * th["ecc"]
    if mcu and kind == "falcon512" and op == "sign":
        t = t * th["fndsa"]
    t = t * mult * rng.lognormal(0, 0.05 * th["jitter"], n)
    if mcu:
        t = t + (rng.random(n) < 0.03 * th["jitter"]) * rng.exponential(15.0, n)
    return t


def send(B, L, p, rtt, n, rng, th):
    nf = int(np.ceil(B / L["payload"])); last = B - (nf - 1) * L["payload"]
    ovh = L["ovh"] * th["overhead"]
    ft = np.full(nf, ovh + L["payload"] * 8 / L["rate"]); ft[-1] = ovh + last * 8 / L["rate"]
    total = np.zeros(n); air = np.zeros(n); idx = np.arange(n); rto = sim.RTO0 * th["rto"]
    for _ in range(sim.MAX_RETX + 1):
        if idx.size == 0:
            break
        bad = rng.random(idx.size) < 0.15 * th["burst_p"]
        pp = np.where(bad, np.minimum(0.6, 3 * th["burst_x"] * p + 0.02), p)
        pp = np.clip(pp, 1e-9, 0.95)[:, None]
        g = rng.geometric(1 - pp, size=(idx.size, nf))
        used = np.minimum(g, L["k"] + 1); fail = (g > L["k"] + 1).any(axis=1)
        a = used @ ft; t = a
        if L["csma"]:
            t = t + (used * rng.uniform(0, 2.24, size=used.shape)).sum(axis=1)
        air[idx] += a
        total[idx] += np.where(fail, rto, t + rtt / 2 * rng.lognormal(0, 0.25 * th["jitter"], idx.size))
        idx = idx[fail]; rto *= 2
    failed = np.zeros(n, bool); failed[idx] = True
    return total, air, failed


def world(device, fam, link, loss, rtt, n, rng, th):
    """Handshake latency (ms), client energy (mJ) in the perturbed emulator."""
    L = sim.LINKS[link]; fl, s_post, _ = sim.flights(fam)
    lat = np.zeros(n); cpu = np.zeros(n); tx = np.zeros(n); rx = np.zeros(n); failed = np.zeros(n, bool)
    for snd, B, cops, sops in fl:
        for k, o in cops:
            t = op_time(device, k, o, n, rng, th); lat += t; cpu += t
        for k, o in sops:
            lat += op_time("gateway", k, o, n, rng, th)
        t, air, f = send(B, L, loss, rtt, n, rng, th); lat += t; failed |= f
        if snd == "c": tx += air
        else: rx += air
    for k, o in s_post:
        lat += op_time("gateway", k, o, n, rng, th)
    lat = np.where(failed, sim.FAIL_MS, lat)
    en = (cpu * sim.DEVICES[device][2] + th["radio"] * (tx * L["ptx"] + rx * L["prx"])) / 1000.0
    return lat, en


# ------------------------------------------------------------------ conditions
def conditions(n_joint=40):
    c = [("nominal", dict(NOM))]
    for f in FACTORS:
        c += [(f"{f}|0.5", {**NOM, f: 0.5}), (f"{f}|2", {**NOM, f: 2.0})]
    from scipy.stats import qmc
    U = qmc.LatinHypercube(d=len(FACTORS), seed=11).random(n_joint)
    c += [(f"joint|{i}", dict(zip(FACTORS, (2.0 ** (2 * u - 1)).tolist()))) for i, u in enumerate(U)]
    return c


# ------------------------------------------------------------------ predictor, fitted once on nominal data
FE = ["client_crypto_ms", "server_crypto_ms", "total_bytes", "max_flight_bytes", "n_frames", "n_flights",
      "payload", "rate", "frame_ovh", "ll_retries", "rtt", "loss", "kem_auth", "pq", "fam_idx", "link_idx",
      "hp50", "hp95", "hp99"]


def feats(dev, fam, link, loss, rtt, rng, n):
    hq, hm, he = sim.hypace_quantiles(dev, fam, link, loss, rtt, rng, n=n)
    sf = sim.static_features(dev, fam, link, loss, rtt)
    sf.update(fam_idx=sim.FAM_NAMES.index(fam), link_idx=sim.LINK_NAMES.index(link),
              hp50=np.log(hq[0]), hp95=np.log(hq[1]), hp99=np.log(hq[2]))
    return [sf[f] for f in FE], hq, hm, he


def ex(rows):
    X = np.vstack([np.repeat([[r[0][f] for f in FE]], len(r[1]), 0) for r in rows])
    return X, np.log(np.concatenate([r[1] for r in rows]))


def fit():
    from sklearn.ensemble import HistGradientBoostingRegressor as H
    TR = pickle.load(open("train_rows.pkl", "rb"))["train"]
    models = {}
    for d in DEV + ["all"]:                       # leave-one-device-out, plus all devices for the shield
        rng = np.random.default_rng(5)
        rows = [r for dd in TR if dd != d for r in TR[dd]]
        perm = rng.permutation(len(rows)); nc = len(rows) // 5
        Xt, yt = ex([rows[i] for i in perm[nc:]]); Xc, yc = ex([rows[i] for i in perm[:nc]])
        kw = dict(loss="quantile", max_iter=250, learning_rate=0.08, max_leaf_nodes=31, random_state=0)
        m95 = H(quantile=0.95, **kw).fit(Xt, yt)
        m99 = None if d == "all" else H(quantile=0.99, **kw).fit(Xt, yt)
        s = np.sort(yc - m95.predict(Xc)); off = s[int(np.ceil((len(s) + 1) * 0.95)) - 1]
        models[d] = (m95, m99, float(off)); print("fitted", d, round(float(off), 4), flush=True)
    pickle.dump(models, open("sens_models.pkl", "wb"))


def prepare():
    """Everything that rests on the nominal assumptions: test scenarios, beliefs, warm starts."""
    models = pickle.load(open("sens_models.pkl", "rb"))
    rng = np.random.default_rng(77); S = []
    for d in DEV:
        for role, ns in (("cal", 30), ("test", 80)):
            for _ in range(ns):
                fam = sim.FAM_NAMES[rng.integers(6)]; link = sim.LINK_NAMES[rng.integers(4)]; L = sim.LINKS[link]
                loss = float(rng.uniform(*L["loss"])); rtt = float(rng.uniform(*L["rtt"]))
                x, hq, _, _ = feats(d, fam, link, loss, rtt, rng, 400)
                S.append(dict(dev=d, role=role, fam=fam, link=link, loss=loss, rtt=rtt, x=x, h95=hq[1], h99=hq[2]))
    for d in DEV:
        m95, m99, off = models[d]; ii = [s for s in S if s["dev"] == d]; X = np.array([s["x"] for s in ii])
        for s, a, b in zip(ii, m95.predict(X), m99.predict(X)):
            s.update(lq95=float(a), lq99=float(b), off=off)
    m95, _, off = models["all"]; bel = {}
    for d in BDEV:
        for rn, (loss, rtt) in REG.items():
            for a, fam in enumerate(sim.FAM_NAMES):
                x, hq, hm, he = feats(d, fam, A154, loss, rtt, rng, 2000)
                bel[d, rn, a] = dict(U=float(np.exp(m95.predict([x])[0] + off)), h95=float(hq[1]), hm=float(hm), he=float(he))
    warm = {d: warm_start(d) for d in BDEV}
    return S, bel, warm


# ------------------------------------------------------------------ Method B, vectorised over seeds
BDEV = ["RP2040 (M0+)", "nRF52840 (M4F)", "ESP32-S3 (LX7)"]
REG = {"good": (0.02, 40.0), "moderate": (0.07, 60.0), "bad": (0.14, 100.0)}; RN = list(REG)
T, SEEDS, EB, MU = 4000, 10, 100.0, 2.0
PQ = [1, 2, 3, 4, 5]
lam_of = lambda b: 0.5 * (1.5 - b)


def ctx(loss, rtt, b, rng):
    n = len(loss); lo = (loss + rng.normal(0, 0.005, n)) * 10
    return np.stack([np.ones(n), lo, rtt * rng.lognormal(0, 0.1, n) / 100, np.full(n, b), lo ** 2], 1)


class Lin:
    def __init__(s):
        s.Ai = np.broadcast_to(np.eye(5), (SEEDS, 5, 5, 5)).copy(); s.b = np.zeros((SEEDS, 5, 5)); s.r = np.arange(SEEDS)
    def choose(s, x, allowed):
        Ax = np.einsum("saij,sj->sai", s.Ai, x)
        v = np.einsum("sai,sai->sa", Ax, s.b) + np.sqrt(np.einsum("sai,si->sa", Ax, x))
        return np.where(allowed, v, -1e18).argmax(1)
    def update(s, a, x, r):
        M = s.Ai[s.r, a]; Mx = np.einsum("sij,sj->si", M, x)
        s.Ai[s.r, a] = M - Mx[:, :, None] * Mx[:, None, :] / (1 + (Mx * x).sum(1))[:, None, None]
        s.b[s.r, a] += r[:, None] * x


def warm_start(dev, D=2500.0):
    rng = np.random.default_rng(900 + BDEV.index(dev)); g = Lin()
    for rn in RN:
        loss, rtt = REG[rn]
        for a in PQ:
            l, e, _ = sim.simulate(dev, sim.FAM_NAMES[a], A154, loss, rtt, 30 * SEEDS, rng, emulator=False)
            l = l.reshape(30, SEEDS); e = e.reshape(30, SEEDS)
            for b in (0.9, 0.5):
                for k in range(30):
                    x = ctx(np.full(SEEDS, loss), np.full(SEEDS, rtt), b, rng)
                    g.update(np.full(SEEDS, a - 1), x, -l[k] / D - lam_of(b) * e[k] / EB - MU * (l[k] > D))
    return g


def control(dev, th, bel, warm, D=2500.0, npool=20000):
    rng = np.random.default_rng(300 + BDEV.index(dev))
    PL = np.zeros((3, 5, npool)); PE = np.zeros_like(PL)
    for i, rn in enumerate(RN):
        for a in PQ:
            PL[i, a - 1], PE[i, a - 1] = world(dev, sim.FAM_NAMES[a], A154, *REG[rn], npool, rng, th)
    ml = PL.mean(2); me = PE.mean(2); ms = (PL > D).mean(2)
    rew = lambda lam: -ml / D - lam * me / EB - MU * ms
    B = lambda key: np.array([[bel[dev, rn, a][key] for a in PQ] for rn in RN])
    U, h95, hm, he = B("U"), B("h95"), B("hm"), B("he")
    ok = U <= D; none = ~ok.any(1); ok_s = ok.copy(); ok_s[none] = False; ok_s[none, U[none].argmin(1)] = True
    feas = h95 <= D
    rng = np.random.default_rng(40 + BDEV.index(dev)); reg = np.zeros((T, SEEDS), int)      # same paths in every condition
    cur = np.zeros(SEEDS, int)
    for t in range(T):
        sw = rng.random(SEEDS) < 0.003; cur = np.where(sw, rng.integers(0, 3, SEEDS), cur)
        reg[t] = 2 if T // 2 <= t < T // 2 + 500 else cur
    static = rew(0.5).mean(0).argmax()
    import copy
    ag = {"shielded": copy.deepcopy(warm), "floor_only": Lin()}
    P = ["shielded", "floor_only", "optimiser", "static"]
    hit = {p: np.zeros(SEEDS) for p in P}; rg = {p: np.zeros(SEEDS) for p in P}
    LO = np.array([REG[r][0] for r in RN]); RT = np.array([REG[r][1] for r in RN]); ss = np.arange(SEEDS)
    for t, b in enumerate(np.linspace(1.0, 0.2, T)):
        i = reg[t]; lam = lam_of(b); R = rew(lam); x = ctx(LO[i], RT[i], b, rng)
        c = np.where(feas, hm / D + lam * he / EB, 1e9); opt = np.where(feas.any(1), c.argmin(1), h95.argmin(1))
        for p in P:
            a = ag["shielded"].choose(x, ok_s[i]) if p == "shielded" else \
                ag["floor_only"].choose(x, np.ones((SEEDS, 5), bool)) if p == "floor_only" else \
                opt[i] if p == "optimiser" else np.full(SEEDS, static)
            j = rng.integers(0, npool, SEEDS); l = PL[i, a, j]; e = PE[i, a, j]
            if p in ag: ag[p].update(a, x, -l / D - lam * e / EB - MU * (l > D))
            hit[p] += l <= D; rg[p] += R[i].max(1) - R[i, a]
    best_hit = (1 - ms.min(1))[reg].mean()
    return {p: dict(hit=(100 * hit[p] / T).tolist(), regret=rg[p].tolist()) for p in P} | \
        {"no_feasible": float(none[reg].mean()), "ceiling": float(100 * best_hit)}


# ------------------------------------------------------------------ one condition
def job(args):
    name, th, D, S, bel, warm = args
    out = dict(name=name, theta=th, D=D)
    if D == 2500.0:
        # 1. characterisation (RP2040 as in the paper, and ESP32-S3), common random numbers
        ch = {}
        for dev in ("RP2040 (M0+)", "ESP32-S3 (LX7)"):
            for loss in (0.0, 0.05, 0.10, 0.15):
                for k, fam in enumerate(sim.FAM_NAMES):
                    lat, en = world(dev, fam, A154, loss, 50.0, 20000, np.random.default_rng(1000 + k), th)
                    ch[f"{dev}|{loss}|{sim.SHORT[k]}"] = [float(q) for q in np.quantile(lat, [.5, .95, .99])]
        out["char"] = ch
        # 2. predictor
        rng = np.random.default_rng(21); rec = {}
        for d in DEV:
            cal = []
            for s in (s for s in S if s["dev"] == d and s["role"] == "cal"):
                lat, _ = world(d, s["fam"], s["link"], s["loss"], s["rtt"], 50, rng, th); cal.append(np.log(lat) - s["lq95"])
            cs = np.sort(np.concatenate(cal)); off2 = cs[int(np.ceil((len(cs) + 1) * 0.95)) - 1]
            r = []
            for s in (s for s in S if s["dev"] == d and s["role"] == "test"):
                lat, _ = world(d, s["fam"], s["link"], s["loss"], s["rtt"], 1500, rng, th); e99 = np.quantile(lat, .99)
                r.append([abs(s["h99"] - e99) / e99, abs(np.exp(s["lq99"]) - e99) / e99, (lat <= s["h95"]).mean(),
                          (np.log(lat) <= s["lq95"] + s["off"]).mean(), (np.log(lat) <= s["lq95"] + off2).mean(),
                          np.exp(off2 - s["off"])])
            rec[d] = (100 * np.mean(r, 0)).tolist()
        out["pred"] = rec
    out["ctrl"] = {d: control(d, th, bel, warm[d], D) for d in BDEV}
    print(name, flush=True)
    return out


def run():
    t0 = time.time(); S, bel, warm = prepare(); print("prepared", round(time.time() - t0), "s", flush=True)
    jobs = [(n, th, 2500.0, S, bel, warm) for n, th in conditions()]
    for D in (2000.0, 3000.0):       # design choice, known to every policy: warm start uses it too
        jobs.append((f"deadline|{D:.0f}", dict(NOM), D, S, bel, {d: warm_start(d, D) for d in BDEV}))
    with Pool(2) as p:
        res = p.map(job, jobs, chunksize=1)
    json.dump(dict(results=res, shield={f"{k[0]}|{k[1]}|{sim.SHORT[k[2]]}": v for k, v in bel.items()}),
              open(os.path.join(OUT, "res_sens.json"), "w"))
    print("done", round(time.time() - t0), "s")


if __name__ == "__main__":
    {"fit": fit, "run": run}[sys.argv[1]]()
