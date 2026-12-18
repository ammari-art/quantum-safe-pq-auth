"""Validate HyPACE's flight-and-timer model against measured TLS 1.3 handshakes
(Paquin, Stebila & Tamvada, PQCrypto 2020; data: github.com/xvzcf/pq-tls-benchmark,
emulation-exp/data/sig/*.csv, columns percent05 and percent095).
Input: paquin2020_measured_quantiles.csv (sig, rtt, loss, med, p95). Output: hypace_tcp_validation.csv."""
import numpy as np, pandas as pd
from scipy.stats import spearmanr
rng = np.random.default_rng(2026)
MSS = 1448
SH_KEX = 65 + 736 + 120
CERT = {"ecdsap256": 2 * (64 + 72 + 330), "dilithium2": 2 * (1184 + 2044 + 330)}
CV = {"ecdsap256": 72, "dilithium2": 2044}
def nseg(sig): return int(np.ceil((SH_KEX + CERT[sig] + CV[sig] + 150) / MSS))
def hypace_tcp(sig, R, p, c, tlp=True, N=60000):
    t = np.full(N, 2 * R + c)
    q = 1 - (1 - p) ** 2; k = rng.geometric(1 - q, N) - 1; t += 1000 * (2 ** k - 1)
    rto = R + max(2 * R, 200.0)
    def flight(n):
        if tlp:
            pto = 2 * R + (200.0 if n == 1 else 0.0)
            lost = rng.binomial(n, p, N); out = np.where(lost > 0, pto + R, 0.0)
            alive = rng.binomial(np.where(lost > 0, lost, 0), p)
        else:
            out = np.zeros(N); alive = rng.binomial(n, p, N)
        r = 0
        while alive.max() > 0 and r < 12:
            fail = alive > 0; out[fail] += rto * 2 ** r; alive = np.where(fail, rng.binomial(alive, p), 0); r += 1
        return out
    return t + flight(1) + flight(nseg(sig))
if __name__ == "__main__":
    meas = pd.read_csv("paquin2020_measured_quantiles.csv"); out = []
    for (sig, R), g in meas.groupby(["sig", "rtt"]):
        c = float(g.loc[g.loss == 0, "med"].iloc[0] - 2 * R)
        for _, r in g.iterrows():
            row = dict(sig=sig, rtt=R, loss=r.loss, med=r.med, p95=r.p95)
            for tag, tl in [("rto", False), ("tlp", True)]:
                t = hypace_tcp(sig, R, r.loss / 100, c, tlp=tl)
                row[f"pmed_{tag}"] = np.median(t); row[f"pp95_{tag}"] = np.quantile(t, 0.95)
            out.append(row)
    P = pd.DataFrame(out); P.to_csv("hypace_tcp_validation.csv", index=False)
    for tag in ["rto", "tlp"]:
        for sg in [None, "ecdsap256", "dilithium2"]:
            d = P if sg is None else P[P.sig == sg]
            print(tag, sg, "MdAPE med %.1f p95 %.1f  w25 med %.1f" % (100 * ((d[f"pmed_{tag}"] - d.med) / d.med).abs().median(),
                  100 * ((d[f"pp95_{tag}"] - d.p95) / d.p95).abs().median(), 100 * (((d[f"pmed_{tag}"] - d.med) / d.med).abs() <= .25).mean()))
        em = (P[f"pmed_{tag}"] - P.med) / P.med; ep = (P[f"pp95_{tag}"] - P.p95) / P.p95
        print(tag, "MdAPE med %.1f p95 %.1f  w25 p95 %.1f  w2x p95 %.1f  rho p95 %.3f rho med %.3f" % (
            100 * em.abs().median(), 100 * ep.abs().median(), 100 * (ep.abs() <= .25).mean(),
            100 * (np.abs(np.log10(P[f"pp95_{tag}"] / P.p95)) <= np.log10(2)).mean(), spearmanr(P[f"pp95_{tag}"], P.p95)[0], spearmanr(P[f"pmed_{tag}"], P.med)[0]))
