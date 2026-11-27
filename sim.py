"""Reference emulator and HyPACE analytical model for PQ/hybrid authentication handshakes.

All parameters are documented in the paper (Tables 1-3). Measured anchors:
 - RP2040 (Cortex-M0+) ML-KEM / ML-DSA latencies: Chhetri et al., arXiv:2603.19340.
 - Raspberry Pi 4 ML-KEM / ML-DSA / Falcon throughput: liboqs figures in arXiv:2503.10238.
Everything else is an explicit modelling assumption.
"""
import numpy as np

# ---------------------------------------------------------------- primitive costs
# M0+ reference (ms). 'geom' = rejection-sampling signing: base + per_iter * Geometric(p)
M0 = {
    "kem512": {"kg": 9.94, "enc": 11.53, "dec": 14.23},
    "kem768": {"kg": 16.02, "enc": 18.58, "dec": 22.02},
    "ecdh":   {"kg": 185.0, "shared": 185.0},                      # assumption
    "mldsa44": {"sign": ("geom", 30.6, 30.2, 1 / 4.25), "verify": 44.0},
    "mldsa65": {"sign": ("geom", 50.0, 40.5, 1 / 5.1), "verify": 72.2},
    "falcon512": {"sign": 520.0, "verify": 18.0},                  # assumption (no FPU)
    "ecdsa":  {"sign": 190.0, "verify": 210.0},                    # assumption
}
# Raspberry Pi 4 (ms) from liboqs throughput (1/ops per s); others assumptions
PI4 = {
    "kem512": {"kg": 1000 / 3807.3, "enc": 1000 / 3462.0, "dec": 1000 / 2783.0},
    "kem768": {"kg": 1000 / 2539.0, "enc": 1000 / 3905.0, "dec": 1000 / 2571.5},
    "ecdh":   {"kg": 0.07, "shared": 0.07},
    "mldsa44": {"sign": ("geom", 0.67, 0.665, 1 / 4.25), "verify": 1000 / 3213.9},
    "mldsa65": {"sign": ("geom", 1.10, 0.88, 1 / 5.1), "verify": 0.50},
    "falcon512": {"sign": 1000 / 615.3, "verify": 1000 / 7866.3},
    "ecdsa":  {"sign": 0.06, "verify": 0.18},
}

# device: (cost table, multiplier, cpu power mW, is_mcu)
DEVICES = {
    "RP2040 (M0+)":        (M0, 1.00, 80.0, True),
    "nRF52840 (M4F)":      (M0, 0.977, 20.0, True),
    "STM32U5 (M33)":       (M0, 0.39, 30.0, True),
    "ESP32-S3 (LX7)":      (M0, 0.30, 150.0, True),
    "RPi Zero 2 W (A53)":  (PI4, 2.5, 1000.0, False),
    "RPi 4 (A72)":         (PI4, 1.0, 3000.0, False),
}
GATEWAY = (PI4, 1.0)

# ---------------------------------------------------------------- sizes (bytes)
PK = {"ecdsa": 65, "mldsa44": 1312, "mldsa65": 1952, "falcon512": 897,
      "comp44": 1312 + 65, "kem512": 800, "kem768": 1184}
SIG = {"ecdsa": 72, "mldsa44": 2420, "mldsa65": 3309, "falcon512": 666, "comp44": 2420 + 72 + 10}
CT = {"kem512": 768, "kem768": 1088}
META = 200   # certificate metadata/encoding
HDR = 80     # per-flight protocol headers
FIN = 32

FAMILIES = {
    "C1 Classical (ECDHE+ECDSA)":       {"kem": None, "ecdh": True, "sig": "ecdsa", "kind": "sig", "pq": False},
    "C2 PQ ML-KEM-512+ML-DSA-44":       {"kem": "kem512", "ecdh": False, "sig": "mldsa44", "kind": "sig", "pq": True},
    "C3 PQ ML-KEM-768+ML-DSA-65":       {"kem": "kem768", "ecdh": False, "sig": "mldsa65", "kind": "sig", "pq": True},
    "C4 PQ ML-KEM-512+FN-DSA-512":      {"kem": "kem512", "ecdh": False, "sig": "falcon512", "kind": "sig", "pq": True},
    "C5 Hybrid KEX+Composite ML-DSA":   {"kem": "kem768", "ecdh": True, "sig": "comp44", "kind": "sig", "pq": True},
    "C6 KEM-based auth (ML-KEM-512)":   {"kem": "kem512", "ecdh": False, "sig": "mldsa44", "kind": "kem", "pq": True},
}
FAM_NAMES = list(FAMILIES)
SHORT = ["C1", "C2", "C3", "C4", "C5", "C6"]

# link: payload B/frame, rate kbps, per-frame overhead ms, LL retries, rtt range ms, loss range, P_tx mW, P_rx mW
LINKS = {
    "IEEE 802.15.4/6LoWPAN": dict(payload=80, rate=250, ovh=2.5, k=3, rtt=(20, 120), loss=(0.0, 0.15), ptx=40, prx=35, csma=True),
    "BLE 5 (1M PHY)":        dict(payload=230, rate=700, ovh=1.0, k=2, rtt=(15, 60), loss=(0.0, 0.10), ptx=25, prx=20, csma=False),
    "NB-IoT":                dict(payload=1000, rate=60, ovh=10.0, k=1, rtt=(300, 1500), loss=(0.0, 0.05), ptx=700, prx=150, csma=False),
    "Wi-Fi 802.11n":         dict(payload=1400, rate=20000, ovh=0.3, k=3, rtt=(2, 30), loss=(0.0, 0.05), ptx=600, prx=300, csma=True),
}
LINK_NAMES = list(LINKS)

RTO0 = 1000.0   # ms, initial retransmission timeout (DTLS 1.3 / CoAP-style)
MAX_RETX = 5
FAIL_MS = 60000.0


def _sample_op(spec, mult, n, rng, emulator, mcu):
    if isinstance(spec, tuple):
        _, base, per, p = spec
        t = base + per * rng.geometric(p, size=n)
    else:
        t = np.full(n, float(spec)) * rng.lognormal(0, 0.01, n)
    t = t * mult
    if emulator:
        t = t * rng.lognormal(0, 0.05, n)
        if mcu:
            pre = rng.random(n) < 0.03
            t = t + pre * rng.exponential(15.0, n)
    return t


def op_cost(device, kind, op, n, rng, emulator):
    if device == "gateway":
        tab, mult, mcu = GATEWAY[0], GATEWAY[1], False
    else:
        tab, mult, _, mcu = DEVICES[device]
    if kind == "comp44":
        return op_cost(device, "mldsa44", op, n, rng, emulator) + op_cost(device, "ecdsa", op, n, rng, emulator)
    return _sample_op(tab[kind][op], mult, n, rng, emulator, mcu)


def mean_op(device, kind, op):
    if device == "gateway":
        tab, mult = GATEWAY
    else:
        tab, mult = DEVICES[device][0], DEVICES[device][1]
    if kind == "comp44":
        return mean_op(device, "mldsa44", op) + mean_op(device, "ecdsa", op)
    s = tab[kind][op]
    if isinstance(s, tuple):
        return (s[1] + s[2] / s[3]) * mult
    return s * mult


def flights(fam):
    """Return list of flights: (sender, bytes, client_ops_before, server_ops_before)."""
    f = FAMILIES[fam]
    kem, sig, ecdh = f["kem"], f["sig"], f["ecdh"]
    if f["kind"] == "sig":
        share = (PK[kem] if kem else 0) + (65 if ecdh else 0)
        ct = (CT[kem] if kem else 0) + (65 if ecdh else 0)
        cert = PK[sig] + SIG[sig] + META
        c_pre1 = ([(kem, "kg")] if kem else []) + ([("ecdh", "kg")] if ecdh else [])
        s_pre2 = ([(kem, "enc")] if kem else []) + ([("ecdh", "kg"), ("ecdh", "shared")] if ecdh else []) + [(sig, "sign")]
        c_pre3 = ([(kem, "dec")] if kem else []) + ([("ecdh", "shared")] if ecdh else []) + \
                 [(sig, "verify"), (sig, "verify"), (sig, "sign")]
        s_post = [(sig, "verify"), (sig, "verify")]
        return [("c", HDR + share, c_pre1, []),
                ("s", HDR + ct + cert + SIG[sig] + FIN, [], s_pre2),
                ("c", HDR + cert + SIG[sig] + FIN, c_pre3, [])], s_post, []
    # KEM-based mutual authentication (AuthKEM / KEMTLS-style)
    cert = PK["kem512"] + SIG["mldsa44"] + META
    return [("c", HDR + PK["kem512"], [("kem512", "kg")], []),
            ("s", HDR + CT["kem512"] + cert, [], [("kem512", "enc")]),
            ("c", HDR + CT["kem512"] + cert, [("kem512", "dec"), ("mldsa44", "verify"), ("kem512", "enc")], []),
            ("s", HDR + CT["kem512"] + FIN, [], [("kem512", "dec"), ("mldsa44", "verify"), ("kem512", "enc")]),
            ("c", HDR + FIN, [("kem512", "dec")], [])], [], []


def handshake_bytes(fam):
    fl, _, _ = flights(fam)
    return sum(b for _, b, _, _ in fl)


def _send(B, L, p, rtt, rng, emulator):
    """Transmit a flight of B bytes for N handshakes with per-attempt loss p (N,)."""
    n = p.shape[0]
    nf = int(np.ceil(B / L["payload"]))
    last = B - (nf - 1) * L["payload"]
    ft_full = L["ovh"] + L["payload"] * 8 / L["rate"]
    ft_last = L["ovh"] + last * 8 / L["rate"]
    ftimes = np.full(nf, ft_full); ftimes[-1] = ft_last
    total = np.zeros(n); air = np.zeros(n)
    pending = np.ones(n, bool)
    rto = RTO0
    for attempt in range(MAX_RETX + 1):
        idx = np.where(pending)[0]
        if idx.size == 0:
            break
        pp = p[idx]
        if emulator:  # Gilbert-Elliott style burst: 15% of flight attempts see a bad channel
            bad = rng.random(idx.size) < 0.15
            pp = np.where(bad, np.minimum(0.6, 3 * pp + 0.02), pp)
        pp = np.clip(pp, 1e-9, 0.95)[:, None]
        g = rng.geometric(1 - pp, size=(idx.size, nf))
        used = np.minimum(g, L["k"] + 1)
        fail = (g > L["k"] + 1).any(axis=1)
        t = (used * ftimes[None, :]).sum(axis=1)
        if emulator and L["csma"]:
            t = t + (used * rng.uniform(0, 2.24, size=(idx.size, nf))).sum(axis=1)
        air[idx] += (used * ftimes[None, :]).sum(axis=1)
        owd = rtt[idx] / 2
        if emulator:
            owd = owd * rng.lognormal(0, 0.25, idx.size)
        total[idx] += np.where(fail, rto, t + owd)
        pending[idx] = fail
        rto *= 2
    total[pending] = FAIL_MS
    return total, air, pending


def simulate(device, fam, link, loss, rtt, n, rng, emulator=True):
    """Return latency_ms, client_energy_mJ, failed (arrays of length n)."""
    L = LINKS[link]
    p = np.full(n, loss)
    rtt_a = np.full(n, float(rtt))
    fl, s_post, _ = flights(fam)
    lat = np.zeros(n); cpu = np.zeros(n); tx = np.zeros(n); rx = np.zeros(n)
    failed = np.zeros(n, bool)
    for sender, B, cops, sops in fl:
        for k_, o in cops:
            t = op_cost(device, k_, o, n, rng, emulator); lat += t; cpu += t
        for k_, o in sops:
            lat += op_cost("gateway", k_, o, n, rng, emulator)
        t, air, f = _send(B, L, p, rtt_a, rng, emulator)
        lat += t; failed |= f
        if sender == "c":
            tx += air
        else:
            rx += air
    for k_, o in s_post:
        lat += op_cost("gateway", k_, o, n, rng, emulator)
    lat = np.where(failed, FAIL_MS, lat)
    pcpu = DEVICES[device][2]
    energy = (cpu * pcpu + tx * L["ptx"] + rx * L["prx"]) / 1000.0
    return lat, energy, failed


def hypace_quantiles(device, fam, link, loss, rtt, rng, n=400):
    lat, en, _ = simulate(device, fam, link, loss, rtt, n, rng, emulator=False)
    return np.quantile(lat, [0.5, 0.95, 0.99]), lat.mean(), en.mean()


def static_features(device, fam, link, loss, rtt):
    f = FAMILIES[fam]
    fl, s_post, _ = flights(fam)
    L = LINKS[link]
    c_ms = sum(mean_op(device, k, o) for _, _, cops, _ in fl for k, o in cops)
    s_ms = sum(mean_op("gateway", k, o) for _, _, _, sops in fl for k, o in sops) + \
        sum(mean_op("gateway", k, o) for k, o in s_post)
    B = [b for _, b, _, _ in fl]
    frames = sum(int(np.ceil(b / L["payload"])) for b in B)
    return dict(client_crypto_ms=c_ms, server_crypto_ms=s_ms, total_bytes=sum(B),
                max_flight_bytes=max(B), n_frames=frames, n_flights=len(B),
                payload=L["payload"], rate=L["rate"], frame_ovh=L["ovh"], ll_retries=L["k"],
                rtt=rtt, loss=loss, kem_auth=int(f["kind"] == "kem"), pq=int(f["pq"]))
