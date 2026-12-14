"""Shared part of the hand-made networks, family C.

Written before the numbers. Every network is trained pooled, per dataset, on the references only of the pool runs (windows 1..n_ref-1 of r.z), without labels and without node names: a node is a set of at most 14 series, one per metric family, and the family (r.metric) is the only identity the network sees, as a fixed slot or as an embedding. Then the network, frozen, is applied to every run with its z.

Fixed choices, decided before looking at any number:
- working space: asinh(z), because z reaches +-50 on the degenerate series;
- internal validation for early stopping: the last 20% in time order of the reference of every pool run; training on the first 80%; never a random permutation;
- AdamW, batches of 1024 samples (node, window), at most 4000 steps, evaluation every 200, patience 5 evaluations, the best state is kept; Huber loss (delta 1) on the present series;
- score of a series: |error| / conformal scale, the scale is the 0.9 quantile of the |errors| of the same series on the reference of the run (the reference windows where the network is defined), with floor FLOOR = 0.5 in asinh(z) units; node = maximum over the present families; window = maximum over the nodes (variant: mean of the 5 highest nodes);
- seed 0; seeds 1 and 2 only for the winners.
GPU 1 only, at most 15 GB of GPU memory, 6 CPU threads.
Shadow saturation: the training uses only the reference, which precedes the fault, so the fault windows of the shadow runs never enter the clean data; the target rule is checked anyway on the pool runs (s_B_common.no_node_reason): a non-shadow run without a target in the graph stops the cell, the shadow runs are counted (Pool.no_node) and the per-node diagnostics judge them "out of the graph" (ros2_anomaly/evaluation/attribution.py). In the launch the seeds of the command line are the ensemble of the repeat: besides the files per seed, "<model>_<var>_ins" is written, the mean of the node scores of the seeds followed by the reduction to the window (as "ins" of Network A), and that is the file that enters.
Attribution: every file also writes the node score that the window reduces (the matrix (rows, nodes) before reduce_window). With BENCH_OUTPUT it writes elsewhere (measurement_bench). The networks are not saved: to get the attribution they must be retrained.

Importing this module reads the launch options of the command line (measurement_bench.options: --dataset, --fold, ...) and the flag --without-training, as the old module did at import, because every C script imports it before anything else; the seeds stay in sys.argv.
"""
import os
import sys
import time

# must precede the import of numpy and torch to take effect (as in the old script)
os.environ.setdefault("OMP_NUM_THREADS", "6")
import numpy as np  # noqa: E402
import torch  # noqa: E402

from ros2_anomaly.bench import measurement_bench as B  # noqa: E402
from ros2_anomaly.config import BENCH_DIR  # noqa: E402

sys.argv = B.options(sys.argv)   # --dataset, --fold, ...; the seeds stay in argv
# --without-training skips train(), initial weights of the seed, without --fold
NO_TRAINING = "--without-training" in sys.argv
sys.argv = [x for x in sys.argv if x != "--without-training"]

DEV = torch.device("cuda:0")


def setup_gpu():
    """Thread count, GPU check and GPU memory cap (the old script did this at import time).

    GPU 0 is reserved: it is used only with an explicit permission, declared with GPU_0_GRANTED=1 from outside."""
    torch.set_num_threads(6)
    if not (os.environ.get("CUDA_VISIBLE_DEVICES") == "1"
            or (os.environ.get("CUDA_VISIBLE_DEVICES") == "0" and os.environ.get("GPU_0_GRANTED") == "1")):
        raise SystemExit("STOP: launch with CUDA_VISIBLE_DEVICES=1 (GPU 0 only with GPU_0_GRANTED=1)")
    torch.cuda.set_per_process_memory_fraction(15.0 / 70.0, 0)


# metric families: the 14 fixed slots of a node, matched against r.metric; restricted to the active metric set
# (BENCH_SET): under v1 the full list, under v1_launch without io_write_kbs
FAMILIES = B.families(["cb_count", "cb_max_us", "cb_mean_us", "cb_p95_us", "cb_p99_us", "cb_std_us", "cpu_pct_max",
                       "cpu_pct_mean", "invol_ctx_per_s", "io_write_kbs", "num_threads_mean", "pub_count", "rss_mb_mean",
                       "vol_ctx_per_s"] + B.I.extra_active())  # the columns outside V1 of a wider set, none under v1_launch
NF = len(FAMILIES)
VAL_SHARE = 0.2
FLOOR = 0.5
QCONF = 0.9
STEPS, BATCH, EVERY, PATIENCE = 4000, 1024, 200, 5
DATASET = B.DATASET            # BENCH_DATASET or --dataset, by default C1_sim and C2_robot
# P37 with --fold (C4_svdd): untrained weights, but the statistics outside the weights (the center of the SVDD, the floor of the scale) are estimated on the training folds only; the file carries training_folds. Without --fold P37 stays fitted on the run as before
P37_WITH_FOLD = NO_TRAINING and bool(B.REQUESTED_FOLDS)
if B.is_launch(DATASET) and (not NO_TRAINING or P37_WITH_FOLD):   # one set of folds per process (--fold)
    B.single_fold()
LOG = BENCH_DIR / "s_C.log"


def write_log(line):
    print(line, flush=True)
    with open(LOG, "a") as h:
        h.write(line + "\n")


def slog(v):
    return np.sign(v) * np.log1p(np.abs(v))


def no_node(ds, data):
    """The target rule of B1 on the pool runs; {run: reason} of the shadow runs, STOP for a non-shadow run without a target in the graph."""
    from ros2_anomaly.bench import s_B_common as SB
    route_of = SB.routes(ds)
    out = {}
    for name in sorted(data):
        r = data[name]
        if r.role == "calibration_pool":
            reason = SB.no_node_reason(r, set(r.node), route_of.get(name))
            if reason is not None:
                out[name] = reason
    return out


class Pool:
    """All the nodes of all the runs of a dataset as series (K, Tmax, 14) on the GPU."""

    def __init__(self, ds):
        self.ds = ds
        self.data = B.load(ds)
        self.runs = sorted(self.data)
        self.no_node = no_node(ds, self.data)
        A, X, P, RS, who = [], [], [], [], []
        for ir, name in enumerate(self.runs):
            r = self.data[name]
            nodes = list(dict.fromkeys(r.node))
            for nd in nodes:
                a = np.zeros((r.z.shape[0], NF), np.float32)
                x = np.zeros((r.z.shape[0], NF), np.float32)
                p = np.zeros(NF, np.float32)
                for j, (n2, m) in enumerate(zip(r.node, r.metric)):
                    if n2 == nd:
                        f = FAMILIES.index(m)
                        a[:, f] = np.arcsinh(r.z[:, j])
                        x[:, f] = r.x[:, j]
                        p[f] = 1.0
                # summary of the reference on the RAW values (windows 1..n_ref-1), log1p transformed
                ref = x[1:r.n_ref]
                med = np.median(ref, axis=0)
                iqr = np.quantile(ref, 0.75, axis=0) - np.quantile(ref, 0.25, axis=0)
                RS.append(np.stack([slog(med), slog(iqr)], -1) * p[:, None])
                A.append(a)
                X.append(slog(x) * p)
                P.append(p)
                who.append((ir, r.z.shape[0], r.n_ref))
        self.K = len(A)
        self.Tmax = max(c[1] for c in who)
        pad = lambda L: np.stack([np.pad(v, ((0, self.Tmax - len(v)), (0, 0))) for v in L])  # noqa: E731
        self.A = torch.from_numpy(pad(A)).to(DEV)            # asinh(z)   (K, Tmax, 14)
        self.X = torch.from_numpy(pad(X)).to(DEV)            # log1p(x)   (K, Tmax, 14)
        self.P = torch.from_numpy(np.stack(P)).to(DEV)       # presence   (K, 14)
        self.RS = torch.from_numpy(np.stack(RS).astype(np.float32)).to(DEV)  # (K, 14, 2)
        self.run_k = np.array([c[0] for c in who])
        self.T_k = np.array([c[1] for c in who])
        self.nref_k = np.array([c[2] for c in who])
        self.calibration_pool_k = np.array([self.data[self.runs[c[0]]].role == "calibration_pool" for c in who])

    def reference_indices(self, t_min):
        """Pairs (k, t) of the pool: training on the first 80% of the reference, validation on the last 20%."""
        tr, va = [], []
        for k in np.where(self.calibration_pool_k)[0]:
            n = self.nref_k[k]
            cut = 1 + int(np.floor((1 - VAL_SHARE) * (n - 1)))
            tr += [(k, t) for t in range(t_min, cut)]
            va += [(k, t) for t in range(max(t_min, cut), n)]
        return (torch.tensor(np.array(tr), device=DEV), torch.tensor(np.array(va), device=DEV))

    def history(self, K, T, L, which=None):
        """The L windows up to t-1, indices kept in [1, t-1] (padding with the first useful value)."""
        S = self.A if which is None else which
        off = torch.arange(-L, 0, device=DEV)
        tt = torch.maximum(T[:, None] + off[None, :], torch.ones(1, device=DEV, dtype=torch.long))
        tt = torch.minimum(tt, (T - 1).clamp(min=1)[:, None])
        return S[K[:, None], tt]                             # (B, L, 14)


def random_mask(pres, gen):
    """One present family at random with probability 0.5, otherwise every present family at 30% (at least one)."""
    Bn = pres.shape[0]
    u = torch.rand(Bn, NF, device=DEV, generator=gen)
    m30 = (u < 0.3) & (pres > 0)
    weights = pres + 1e-9
    one = torch.zeros_like(pres, dtype=torch.bool)
    choice = torch.multinomial(weights, 1, generator=gen)[:, 0]
    one[torch.arange(Bn, device=DEV), choice] = True
    none = ~m30.any(1)
    m30[none] = one[none]
    single = torch.rand(Bn, device=DEV, generator=gen) < 0.5
    m = torch.where(single[:, None], one, m30)
    return (m & (pres > 0)).float()


def huber(pred, y, w):
    loss = torch.nn.functional.huber_loss(pred, y, reduction="none", delta=1.0)
    return (loss * w).sum() / w.sum().clamp(min=1.0)


def train(model, loss_fn, tr, va, seed, lr=1e-3, wd=1e-4, name=""):
    """loss_fn(model, KT, gen) -> scalar. Early stopping on the temporal validation."""
    torch.manual_seed(seed)
    gen = torch.Generator(device=DEV)
    gen.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    best, state, waits, t0 = np.inf, None, 0, time.time()
    for step in range(STEPS + 1):
        if step % EVERY == 0:
            model.eval()
            gv = torch.Generator(device=DEV)
            gv.manual_seed(12345)                       # fixed validation masks
            with torch.no_grad():
                lv = np.mean([loss_fn(model, va[i:i + 8192], gv).item() for i in range(0, len(va), 8192)])
            model.train()
            if lv < best - 1e-5:
                best, waits = lv, 0
                state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                waits += 1
            if step % (EVERY * 5) == 0:
                # the plan parses this line into the training curves (plan.curves_from_log): its words must not change
                write_log(f"    {name} passo {step} val {lv:.4f} migliore {best:.4f}")
            if waits >= PATIENCE or step == STEPS:
                break
        sel = torch.randint(0, len(tr), (BATCH,), device=DEV, generator=gen)
        loss = loss_fn(model, tr[sel], gen)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    model.load_state_dict(state)
    write_log(f"    {name} stopped at step {step}, best val {best:.4f}, {time.time() - t0:.0f} s")
    return model.eval(), step, best


def reduce_window(nodes):
    """nodes (T, N): window = maximum over the nodes, variant mean of the 5 highest."""
    k = min(5, nodes.shape[1])
    top = -np.sort(-nodes, axis=1)[:, :k]
    return {"max": nodes.max(axis=1), "top5": top.mean(axis=1)}


def scores_from_errors(pool, E, t_min):
    """E: (K, Tmax, 14) |errors| in asinh(z), NaN where the network is not defined. Conformal scale on the reference of the run, node = maximum over the present families, window = reduction over the nodes."""
    out = {}
    for ir, name in enumerate(pool.runs):
        r = pool.data[name]
        ks = np.where(pool.run_k == ir)[0]
        e = E[ks, :r.z.shape[0]]                              # (N, T, 14)
        ref = e[:, t_min:r.n_ref]
        scale = np.maximum(np.quantile(ref, QCONF, axis=1), FLOOR)          # (N, 14)
        s = e / scale[:, None, :]
        s = np.where(pool.P[ks].cpu().numpy()[:, None, :] > 0, s, -np.inf).max(axis=2)   # (N, T)
        out[name] = {k: v[r.idx] for k, v in reduce_window(s.T).items()}
        out[name]["nodes"] = (s.T[r.idx], list(dict.fromkeys(r.node)))   # attribution: nodes of the Pool
    return out


def scores_from_nodes(pool, D, t_min, floor):
    """D: (K, Tmax) raw node score; conformal scale per node on the reference of the run."""
    out = {}
    for ir, name in enumerate(pool.runs):
        r = pool.data[name]
        ks = np.where(pool.run_k == ir)[0]
        d = D[ks, :r.z.shape[0]]
        scale = np.maximum(np.quantile(d[:, t_min:r.n_ref], QCONF, axis=1), floor)
        s = d / scale[:, None]
        out[name] = {k: v[r.idx] for k, v in reduce_window(s.T).items()}
        out[name]["nodes"] = (s.T[r.idx], list(dict.fromkeys(r.node)))   # attribution: nodes of the Pool
    return out


def all_kt(pool, t_min):
    """All the pairs (k, t) to score: t from t_min to the last row of r.idx."""
    kt = [(k, t) for k in range(pool.K) for t in range(t_min, pool.T_k[k] - 1)]
    return torch.tensor(np.array(kt), device=DEV)


# written into the npz info
NODE_SCORE_DESCRIPTION = ("|error| / conformal scale of the series, maximum over the families present in the node (C1, C2, C3, C5) or "
                          "node score / conformal scale (C4)")


def write_all(model_name, ds, scores, seed, info, suffix=None):
    names = []
    attr = "nodes" in next(iter(scores.values()))
    for var in ("max", "top5"):
        m = f"{model_name}_{var}" + (f"_{suffix}" if suffix else (f"_s{seed}" if seed else ""))
        a = dict(nodes={r: v["nodes"] for r, v in scores.items()}, attribution="node", how=NODE_SCORE_DESCRIPTION,
                 check=B.check_max() if var == "max" else B.check_top5()) if attr else {}
        B.write(m, ds, {r: v[var] for r, v in scores.items()}, scalar=m, network_seed=seed, seed=seed, **info, **a)
        names.append(m)
    return names


def seed_ensemble(per_seed):
    """The ensemble of the seeds of a repeat. per_seed: list of {run: scores} (one per seed). With the node scores: mean of the matrices (rows, nodes) over the seeds, then reduce_window; without them (R6banco): mean of the window scores."""
    out = {}
    for name in per_seed[0]:
        xs = [p[name] for p in per_seed]
        if "nodes" in xs[0]:
            M = np.mean([x["nodes"][0] for x in xs], axis=0)
            out[name] = dict(reduce_window(M), nodes=(M, xs[0]["nodes"][1]))
        else:
            out[name] = {v: np.mean([x[v] for x in xs], axis=0) for v in ("max", "top5")}
    return out


def write_metric_set(model_name, per_ds_seed, seeds, info=None):
    """In the launch, with at least two seeds: the "_ins" file per dataset, the ensemble of the seeds (seed "ins:a,b", as Network A); the set written here is the seed ensemble of seed_ensemble(), not a metric set. Returns the names."""
    if not (B.is_launch(DATASET) and len(seeds) > 1):
        return []
    names = []
    for ds in DATASET:
        p = seed_ensemble([per_ds_seed[(ds, s)] for s in seeds])
        names += write_all(model_name, ds, p, "ins:" + ",".join(map(str, seeds)),
                           dict(info or {}, ensemble_seeds=str(list(seeds))), suffix="ins")
    write_log(f"{model_name}: seed ensemble {list(seeds)} written ({names})")
    return names


def no_node_info(sn):
    """In the launch, in the info of the file: the pool runs without a culprit node; sn = no_node(). The keys and the text of the rule are written into the npz info and stay as they are."""
    if not B.is_launch(DATASET):
        return {}
    return dict(labels_without_node=dict(rule="shadow saturation without a culprit node; family "
                                          "C trains on the reference only, which precedes the fault",
                                          run=len(sn), list=sorted(sn)))


def main_driver(model_name, build, loss_fn, errors, t_min, description, lr=1e-3, wd=1e-4):
    """build(pool) -> model; loss_fn(pool) -> (m, KT, gen) -> scalar; errors(m, pool, KT) -> (|err| (B,14) or (B,)). Seeds from the command line (default 0)."""
    setup_gpu()
    seeds = [int(s) for s in sys.argv[1:]] or [0]
    if NO_TRAINING:              # P37, the same name with the suffix, never mistaken for the model
        model_name += "_P37"
    per_ds_seed = {}                    # Scores per (dataset, seed), for the seed ensemble in the launch
    for seed in seeds:
        names = []
        for ds in DATASET:
            t0 = time.time()
            pool = Pool(ds)
            tr, va = pool.reference_indices(t_min) if not NO_TRAINING else ([], [])
            torch.manual_seed(seed)
            m = build(pool).to(DEV)
            npar = sum(p.numel() for p in m.parameters())
            # the plan parses this line into the training curves (plan.curves_from_log): its words must not change
            write_log(f"{model_name} {ds} seme {seed}: {pool.K} nodi, {len(tr)} campioni di addestramento, "
                      f"{len(va)} di validazione, {npar} parametri ({description})")
            t_pr = time.time() - t0
            t1 = time.time()
            if NO_TRAINING:          # P37: torch.manual_seed(seed) and build() as above, no step
                m, steps, val = m.eval(), 0, float("nan")
            else:
                m, steps, val = train(m, loss_fn(pool), tr, va, seed, lr=lr, wd=wd, name=model_name)
            t_tr = time.time() - t1
            t2 = time.time()
            kt = all_kt(pool, t_min)
            with torch.no_grad():
                parts = [errors(m, pool, kt[i:i + 4096]).float().cpu().numpy() for i in range(0, len(kt), 4096)]
            e = np.concatenate(parts)
            kt = kt.cpu().numpy()
            if e.ndim == 2:
                E = np.full((pool.K, pool.Tmax, NF), np.nan, np.float32)
                E[kt[:, 0], kt[:, 1]] = e
                p = scores_from_errors(pool, E, t_min)
            else:
                D = np.full((pool.K, pool.Tmax), np.nan, np.float32)
                D[kt[:, 0], kt[:, 1]] = e
                who = (range(pool.K) if NO_TRAINING and not P37_WITH_FOLD    # P37: references
                       else np.where(pool.calibration_pool_k)[0])                          # (P37 with fold: pool)
                ref = np.concatenate([D[k, t_min:pool.nref_k[k]] for k in who])            # of the runs
                p = scores_from_nodes(pool, D, t_min, floor=0.1 * float(np.median(ref)))
            t_sc = time.time() - t2
            # steps, val, parameters, without_training, catalogue_role are info keys of the npz
            names += write_all(model_name, ds, p, seed, dict(steps=steps, val=val, parameters=npar,
                                                              **({"without_training": True, "catalogue_role": "control"} if NO_TRAINING else {}),
                                                              **no_node_info(pool.no_node)))
            if B.is_launch(DATASET) and len(seeds) > 1:
                per_ds_seed[(ds, seed)] = p
            write_log(f"TIMES {model_name} {ds} seed {seed}: preparation {t_pr:.0f} s, training "
                      f"{t_tr:.0f} s ({steps} steps), scoring {t_sc:.0f} s")
            del m, pool
            torch.cuda.empty_cache()
        write_log(f"peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
        B.measure(names)
    write_metric_set(model_name, per_ds_seed, seeds,        # P37 carries its fields into the _ins file too
                     {"without_training": True, "catalogue_role": "control"} if NO_TRAINING else None)
