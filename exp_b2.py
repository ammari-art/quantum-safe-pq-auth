"""Experiment B (revision): exp_b.py plus stronger learning baselines (LinTS, epsilon-greedy, Lagrangian constrained LinUCB)."""
import json, pickle
import numpy as np
from scipy.stats import wilcoxon
from sklearn.ensemble import HistGradientBoostingRegressor
import sim

rng = np.random.default_rng(7)
LINK = "IEEE 802.15.4/6LoWPAN"
DEVS = ["RP2040 (M0+)", "nRF52840 (M4F)", "ESP32-S3 (LX7)"]
REG = {"good": (0.02, 40.0), "moderate": (0.07, 60.0), "bad": (0.14, 100.0)}
RN = list(REG)
P_SWITCH = 0.003
T, SEEDS = 4000, 10
D = 2500.0          # deadline ms
EB = 100.0          # energy budget mJ
MU = 2.0            # deadline-miss penalty
PQ = [i for i, f in enumerate(sim.FAM_NAMES) if sim.FAMILIES[f]["pq"]]

# ---------- shield predictor: hybrid q95 model trained on all devices + split-conformal offset
TR = pickle.load(open("train_rows.pkl", "rb"))["train"]
FE = ["client_crypto_ms", "server_crypto_ms", "total_bytes", "max_flight_bytes", "n_frames", "n_flights",
      "payload", "rate", "frame_ovh", "ll_retries", "rtt", "loss", "kem_auth", "pq", "fam_idx", "link_idx",
      "hp50", "hp95", "hp99"]
rows = [r for d in TR for r in TR[d]]
perm = rng.permutation(len(rows)); ncal = len(rows) // 5
def ex(rs):
    X = np.vstack([np.repeat([[r[0][f] for f in FE]], len(r[1]), 0) for r in rs]); y = np.concatenate([r[1] for r in rs])
    return X, y
Xt, yt = ex([rows[i] for i in perm[ncal:]]); Xc, yc = ex([rows[i] for i in perm[:ncal]])
m95 = HistGradientBoostingRegressor(loss="quantile", quantile=0.95, max_iter=250, learning_rate=0.08,
                                    max_leaf_nodes=31, random_state=0).fit(Xt, np.log(yt))
s = np.sort(np.log(yc) - m95.predict(Xc)); OFF = s[int(np.ceil((len(s) + 1) * 0.95)) - 1]

cache = {}
def model_info(dev, reg_name, a):
    key = (dev, reg_name, a)
    if key not in cache:
        loss, rtt = REG[reg_name]; fam = sim.FAM_NAMES[a]
        hq, hmean, hen = sim.hypace_quantiles(dev, fam, LINK, loss, rtt, rng, n=2000)
        sf = sim.static_features(dev, fam, LINK, loss, rtt)
        sf.update(fam_idx=a, link_idx=0, hp50=np.log(hq[0]), hp95=np.log(hq[1]), hp99=np.log(hq[2]))
        U = float(np.exp(m95.predict(np.array([[sf[f] for f in FE]]))[0] + OFF))
        cache[key] = dict(U95=U, h95=float(hq[1]), hmean=float(hmean), hen=float(hen))
    return cache[key]

# ---------- outcome pools from the reference emulator
POOL = {}
TRUE = {}
for dev in DEVS:
    for rn, (loss, rtt) in REG.items():
        for a, fam in enumerate(sim.FAM_NAMES):
            lat, en, _ = sim.simulate(dev, fam, LINK, loss, rtt, 20000, rng)
            POOL[(dev, rn, a)] = (lat, en)
            TRUE[(dev, rn, a)] = dict(lat=float(lat.mean()), en=float(en.mean()), miss=float((lat > D).mean()),
                                      p95=float(np.quantile(lat, .95)), p99=float(np.quantile(lat, .99)))

def exp_reward(dev, rn, a, lam):
    t = TRUE[(dev, rn, a)]
    return -t["lat"] / D - lam * t["en"] / EB - MU * t["miss"]

def ctx(rn, batt, rng_):
    loss, rtt = REG[rn]
    lo = loss + rng_.normal(0, 0.005); rt = rtt * rng_.lognormal(0, 0.1)
    return np.array([1.0, lo * 10, rt / 100, batt, (lo * 10) ** 2])

class LinUCB:
    def __init__(self, arms, d=5, alpha=1.0):
        self.arms = arms; self.alpha = alpha
        self.A = {a: np.eye(d) for a in arms}; self.b = {a: np.zeros(d) for a in arms}
    def choose(self, x, allowed):
        best, bv = None, -1e18
        for a in allowed:
            Ai = np.linalg.inv(self.A[a]); th = Ai @ self.b[a]
            v = th @ x + self.alpha * np.sqrt(x @ Ai @ x)
            if v > bv: best, bv = a, v
        return best
    def update(self, a, x, r):
        self.A[a] += np.outer(x, x); self.b[a] += r * x

class LinTS(LinUCB):
    """Linear Thompson sampling (Agrawal & Goyal 2013), Gaussian posterior with scale v."""
    def __init__(self, arms, d=5, v=0.3, seed=0):
        super().__init__(arms, d); self.v = v; self.r = np.random.default_rng(seed)
    def choose(self, x, allowed):
        best, bv = None, -1e18
        for a in allowed:
            Ai = np.linalg.inv(self.A[a]); th = self.r.multivariate_normal(Ai @ self.b[a], self.v ** 2 * Ai)
            if th @ x > bv: best, bv = a, th @ x
        return best

class EpsGreedy(LinUCB):
    def __init__(self, arms, d=5, eps=0.05, seed=0):
        super().__init__(arms, d); self.eps = eps; self.r = np.random.default_rng(seed)
    def choose(self, x, allowed):
        if self.r.random() < self.eps: return allowed[self.r.integers(len(allowed))]
        return max(allowed, key=lambda a: (np.linalg.solve(self.A[a], self.b[a])) @ x)

class LagrangeUCB:
    """Constrained LinUCB with a dual variable on the deadline-miss rate (target delta),
    in the style of primal-dual constrained bandits; no model-based shield."""
    def __init__(self, arms, d=5, alpha=1.0, delta=0.05, eta=0.05):
        self.R = LinUCB(arms, d, alpha); self.M = LinUCB(arms, d, 0.0); self.lmb = 0.0; self.delta = delta; self.eta = eta
    def choose(self, x, allowed):
        def score(a):
            Ai = np.linalg.inv(self.R.A[a]); th = Ai @ self.R.b[a]; mi = np.linalg.solve(self.M.A[a], self.M.b[a])
            return th @ x + self.R.alpha * np.sqrt(x @ Ai @ x) - self.lmb * (mi @ x)
        return max(allowed, key=score)
    def update(self, a, x, r, miss):
        self.R.update(a, x, r + MU * miss); self.M.update(a, x, float(miss))
        self.lmb = max(0.0, self.lmb + self.eta * (float(miss) - self.delta))

NEW = ("LinTS (policy floor)", "Epsilon-greedy (policy floor)", "Lagrangian LinUCB (policy floor)")
def optimiser(dev, rn, lam):
    feas = [a for a in PQ if model_info(dev, rn, a)["h95"] <= D]
    if not feas:
        return min(PQ, key=lambda a: model_info(dev, rn, a)["h95"])
    return min(feas, key=lambda a: model_info(dev, rn, a)["hmean"] / D + lam * model_info(dev, rn, a)["hen"] / EB)

def run(dev, seed):
    r_ = np.random.default_rng(1000 + seed); r2 = np.random.default_rng(5000 + seed)
    # regime trajectory with a forced bad burst at T/2
    reg = []; cur = "good"
    for t in range(T):
        if T // 2 <= t < T // 2 + 500: reg.append("bad"); continue
        if r_.random() < P_SWITCH: cur = RN[r_.integers(3)]
        reg.append(cur)
    batt = np.linspace(1.0, 0.2, T)
    lam_of = lambda b: 0.5 * (1.5 - b)
    # static best-on-average (policy-compliant), chosen offline from TRUE
    static = max(PQ, key=lambda a: np.mean([exp_reward(dev, rn, a, 0.5) for rn in RN]))
    warm = LinUCB(PQ)
    for rn in RN:                       # sim-to-real warm start from HyPACE rollouts
        loss, rtt = REG[rn]
        for a in PQ:
            hl, he, _ = sim.simulate(dev, sim.FAM_NAMES[a], LINK, loss, rtt, 30, r_, emulator=False)
            for b_ in (0.9, 0.5):
                for l_, e_ in zip(hl, he):
                    warm.update(a, ctx(rn, b_, r_), -l_ / D - lam_of(b_) * e_ / EB - MU * (l_ > D))
    pols = {"Shielded LinUCB (ours)": warm, "Ablation: no warm start": LinUCB(PQ),
            "Ablation: policy floor only": LinUCB(PQ), "Unshielded LinUCB": LinUCB(list(range(6))),
            "Constrained optimiser": None, "Static best-on-average": None, "CAAP-style rule": None,
            "LinTS (policy floor)": LinTS(PQ, seed=seed), "Epsilon-greedy (policy floor)": EpsGreedy(PQ, seed=seed),
            "Lagrangian LinUCB (policy floor)": LagrangeUCB(PQ)}
    out = {p: dict(lat=[], en=[], miss=[], regret=[], viol=0, shield=0, choice=[]) for p in pols}
    for t in range(T):
        rn = reg[t]; lam = lam_of(batt[t]); x = ctx(rn, batt[t], r_)
        orc = max(exp_reward(dev, rn, a, lam) for a in PQ)
        for p, agent in pols.items():
            if p in ("Shielded LinUCB (ours)", "Ablation: no warm start"):
                allowed = [a for a in PQ if model_info(dev, rn, a)["U95"] <= D]
                if allowed: a = agent.choose(x, allowed)
                else: a = min(PQ, key=lambda a_: model_info(dev, rn, a_)["U95"]); out[p]["shield"] += 1
            elif p in ("Ablation: policy floor only", "LinTS (policy floor)", "Epsilon-greedy (policy floor)",
                       "Lagrangian LinUCB (policy floor)"): a = agent.choose(x, PQ)
            elif p == "Unshielded LinUCB": a = agent.choose(x, list(range(6)))
            elif p == "Constrained optimiser": a = optimiser(dev, rn, lam)
            elif p == "Static best-on-average": a = static
            else: a = 3 if x[1] > 0.6 else 1
            lat_p, en_p = POOL[(dev, rn, a)]
            j = (r2 if p in NEW else r_).integers(len(lat_p))  # new baselines draw from their own stream
            lat, en = lat_p[j], en_p[j]
            r = -lat / D - lam * en / EB - MU * (lat > D)
            if isinstance(agent, LagrangeUCB): agent.update(a, x, r, lat > D)
            elif agent is not None: agent.update(a, x, r)
            o = out[p]; o["lat"].append(lat); o["en"].append(en); o["miss"].append(lat > D)
            o["regret"].append(orc - exp_reward(dev, rn, a, lam)); o["viol"] += int(a not in PQ); o["choice"].append(a)
    res = {}
    for p, o in out.items():
        lat = np.array(o["lat"]); miss = np.array(o["miss"])
        post = miss[T // 2: T // 2 + 300]
        res[p] = dict(hit=float(1 - miss.mean()), p99=float(np.quantile(lat, .99)), mean_lat=float(lat.mean()),
                      energy=float(np.mean(o["en"])), regret=float(np.sum(o["regret"])), viol=o["viol"],
                      fallback=o["shield"], hit_after_shift=float(1 - post.mean()),
                      cum_regret=np.cumsum(o["regret"])[::40].tolist(),
                      choice_share=np.bincount(o["choice"], minlength=6).tolist())
    return res

ALL = {dev: [run(dev, s) for s in range(SEEDS)] for dev in DEVS}
POLS = list(ALL[DEVS[0]][0])

def ci(v):
    v = np.asarray(v); bs = [np.mean(rng.choice(v, len(v))) for _ in range(2000)]
    return float(v.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))

summary = {}
for dev in DEVS:
    summary[dev] = {}
    for p in POLS:
        runs = [ALL[dev][s][p] for s in range(SEEDS)]
        summary[dev][p] = {k: ci([r[k] for r in runs]) for k in
                           ["hit", "p99", "mean_lat", "energy", "regret", "viol", "fallback", "hit_after_shift"]}
        summary[dev][p]["cum_regret"] = np.mean([r["cum_regret"] for r in runs], axis=0).tolist()
        summary[dev][p]["choice_share"] = np.sum([r["choice_share"] for r in runs], axis=0).tolist()
    ours = [ALL[dev][s]["Shielded LinUCB (ours)"] for s in range(SEEDS)]
    summary[dev]["wilcoxon_regret"] = {}
    for p in POLS[1:]:
        oth = [ALL[dev][s][p] for s in range(SEEDS)]
        try:
            summary[dev]["wilcoxon_regret"][p] = float(wilcoxon([o["regret"] for o in ours], [o["regret"] for o in oth]).pvalue)
        except ValueError:
            summary[dev]["wilcoxon_regret"][p] = None
shield_tab = {f"{d}|{rn}|{sim.SHORT[a]}": cache[(d, rn, a)] | {"true_p95": TRUE[(d, rn, a)]["p95"]}
              for (d, rn, a) in cache}
json.dump(dict(summary=summary, shield=shield_tab, true={f"{k[0]}|{k[1]}|{sim.SHORT[k[2]]}": v for k, v in TRUE.items()},
               offset=float(OFF), D=D, T=T, SEEDS=SEEDS), open("res_b2.json", "w"))
for dev in DEVS:
    print(dev)
    for p in POLS:
        s_ = summary[dev][p]
        print("  %-26s hit %.3f p99 %6.0f E %6.1f regret %7.1f viol %6.0f fb %5.0f post %.3f" % (
            p, s_["hit"][0], s_["p99"][0], s_["energy"][0], s_["regret"][0], s_["viol"][0], s_["fallback"][0], s_["hit_after_shift"][0]))
    print("  wilcoxon", summary[dev]["wilcoxon_regret"])
