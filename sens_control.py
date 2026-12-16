"""Method B under perturbed assumptions, with large independent outcome pools (see sensitivity.py).
Needs fastsend.so (gcc -O3 -shared -fPIC -o fastsend.so fastsend.c) and sens_models.pkl."""
import ctypes, json, os, sys, time, copy, pickle
from multiprocessing import Pool
import numpy as np
import sim, sensitivity as S
H = os.path.dirname(os.path.abspath(__file__))
lib = ctypes.CDLL(os.path.join(H, "fastsend.so")); D_ = ctypes.c_double
nd = lambda t: np.ctypeslib.ndpointer(t, flags="C_CONTIGUOUS")
lib.send_c.argtypes = [ctypes.c_uint64, ctypes.c_long, ctypes.c_int, D_, D_, D_, D_, D_, ctypes.c_int, ctypes.c_int, D_, ctypes.c_int,
                       nd(np.float64), nd(np.float64), nd(np.float64), nd(np.uint8)]
def send(B, L, p, rtt, n, rng, th):
    nf = int(np.ceil(B / L["payload"])); last = B - (nf - 1) * L["payload"]; ovh = L["ovh"] * th["overhead"]
    tot = np.zeros(n); air = np.zeros(n); f = np.zeros(n, np.uint8)
    owd = rtt / 2 * rng.lognormal(0, 0.25 * th["jitter"], n)
    lib.send_c(int(rng.integers(2**63)), n, nf, ovh + L["payload"] * 8 / L["rate"], ovh + last * 8 / L["rate"], p, 0.15 * th["burst_p"],
               th["burst_x"], L["k"], int(L["csma"]), sim.RTO0 * th["rto"], sim.MAX_RETX, owd, tot, air, f)
    return tot, air, f.astype(bool)
send_numpy = S.send
S.send = send
S.SEEDS = SEEDS = 50
NP = 400000
POL = ["shielded", "learned_fallback", "optimiser", "static"]

def control(dev, th, bel, warm, D, poolseed, npool=NP):
    rng = np.random.default_rng([poolseed, S.BDEV.index(dev)]); PL = np.zeros((3, 5, npool)); PE = np.zeros_like(PL)
    for i, rn in enumerate(S.RN):
        for a in S.PQ: PL[i, a - 1], PE[i, a - 1] = S.world(dev, sim.FAM_NAMES[a], S.A154, *S.REG[rn], npool, rng, th)
    ml, me, ms = PL.mean(2), PE.mean(2), (PL > D).mean(2)
    rew = lambda lam: -ml / D - lam * me / S.EB - S.MU * ms
    B = lambda k: np.array([[bel[dev, rn, a][k] for a in S.PQ] for rn in S.RN]); U, h95, hm, he = map(B, ("U", "h95", "hm", "he"))
    ok = U <= D; none = ~ok.any(1); A = {"shielded": ok.copy(), "learned_fallback": ok.copy()}
    A["shielded"][none, U[none].argmin(1)] = True; A["learned_fallback"][none] = True
    feas = h95 <= D; rng = np.random.default_rng([40, S.BDEV.index(dev)]); T = S.T; reg = np.zeros((T, SEEDS), int); cur = np.zeros(SEEDS, int)
    for t in range(T):
        sw = rng.random(SEEDS) < 0.003; cur = np.where(sw, rng.integers(0, 3, SEEDS), cur); reg[t] = 2 if T // 2 <= t < T // 2 + 500 else cur
    static = rew(0.5).mean(0).argmax(); ag = {p: copy.deepcopy(warm) for p in A}
    hit = {p: np.zeros(SEEDS) for p in POL}; rg = {p: np.zeros(SEEDS) for p in POL}; sh = {p: np.zeros((3, 5)) for p in POL}
    LO, RT = np.array([S.REG[r] for r in S.RN]).T
    for t, b in enumerate(np.linspace(1.0, 0.2, T)):
        i = reg[t]; lam = S.lam_of(b); R = rew(lam); x = S.ctx(LO[i], RT[i], b, rng)
        c = np.where(feas, hm / D + lam * he / S.EB, 1e9); opt = np.where(feas.any(1), c.argmin(1), h95.argmin(1))
        for p in POL:
            a = ag[p].choose(x, A[p][i]) if p in ag else opt[i] if p == "optimiser" else np.full(SEEDS, static)
            j = rng.integers(0, npool, SEEDS); l = PL[i, a, j]
            if p in ag: ag[p].update(a, x, -l / D - lam * PE[i, a, j] / S.EB - S.MU * (l > D))
            hit[p] += l <= D; rg[p] += R[i].max(1) - R[i, a]; np.add.at(sh[p], (i, a), 1)
    return {p: dict(hit=(100 * hit[p] / T).tolist(), regret=rg[p].tolist(), share=(sh[p] / sh[p].sum()).tolist()) for p in POL} | dict(
        reward=rew(0.45).tolist(), miss=ms.tolist(), ceiling=float(100 * (1 - ms.min(1))[reg].mean()))

def job(a):
    name, th, D, bel, warm, ps = a
    r = dict(name=name, theta=th, D=D, pool=ps, ctrl={d: control(d, th, bel, warm[d], D, ps) for d in S.BDEV}); print(name, ps, flush=True); return r

if __name__ == "__main__":
    t0 = time.time(); _, bel, warm = S.prepare()
    J = [("nominal", dict(S.NOM), 2500.0, bel, warm, ps) for ps in range(1, 9)] + [(n, th, 2500.0, bel, warm, 1) for n, th in S.conditions() if n != "nominal"]
    for D in (2000.0, 3000.0): J.append((f"deadline|{D:.0f}", dict(S.NOM), D, bel, {d: S.warm_start(d, D) for d in S.BDEV}, 1))
    with Pool(2) as p: R = p.map(job, J, chunksize=1)
    json.dump(R, open(os.path.join(H, "res_ctrl.json"), "w")); print("done", round(time.time() - t0))
