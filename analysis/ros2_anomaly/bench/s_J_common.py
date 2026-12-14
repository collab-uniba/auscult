"""Family J: preprocessing shared by the structural check, J0, J1 and J2. No node name enters the scores; the names only serve to group the columns per node and for the attribution.
"""
import numpy as np

FAMILIES = ("cb_count", "cb_mean_us", "cb_p95_us", "cb_p99_us", "cb_max_us", "cb_std_us", "pub_count",
            "cpu_pct_mean", "cpu_pct_max", "num_threads_mean", "invol_ctx_per_s")
# one tail per family, written before the numbers (J2): upper for the latencies and the CPU, two tails for the counts
TWO_TAILED = {"cb_count", "pub_count", "num_threads_mean", "invol_ctx_per_s"}
MAX_SLOPE = 0.05


def theil_sen(Z):
    """Theil-Sen slope per column of Z (n, J), in units per window."""
    n = len(Z)
    i, j = np.triu_indices(n, 1)
    out = np.empty(Z.shape[1])
    step = 256
    for a in range(0, Z.shape[1], step):
        S = (Z[j, a:a + step] - Z[i, a:a + step]) / (j - i)[:, None]
        out[a:a + step] = np.median(S, axis=0)
    return out


def kept_columns(r, mode="narrow"):
    """Indices of the columns of r used by J. mode 'narrow' (zero MAD dropped) or 'largo' (loose: constants dropped)."""
    met = np.array(r.metric)
    fam_ok = np.isin(met, FAMILIES)
    R = slice(1, r.n_ref)
    z = r.z[R].astype(float)
    finite = np.isfinite(r.x[R]).mean(axis=0) >= 0.8
    med = np.median(z, axis=0)
    mad = np.median(np.abs(z - med), axis=0)
    constant = np.ptp(z, axis=0) == 0
    sd = z.std(axis=0)
    ok = fam_ok & finite & ~constant
    if mode == "narrow":
        ok &= mad > 0
    slope = np.zeros(len(met))
    idx = np.where(ok)[0]
    if len(idx):
        slope[idx] = np.abs(theil_sen(z[:, idx])) / np.where(sd[idx] > 0, sd[idx], 1.0)
    ok &= slope <= MAX_SLOPE
    return np.where(ok)[0]


def per_family(r, cols):
    """{family: column indices} among the kept columns."""
    met = np.array(r.metric)
    return {f: cols[met[cols] == f] for f in FAMILIES if (met[cols] == f).any()}


def target_name(r):
    return "/" + r.target_name.lstrip("/") if r.target_name else ""
