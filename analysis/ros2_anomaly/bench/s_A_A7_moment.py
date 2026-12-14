"""A7: MOMENT-1-large fine-tuned in reconstruction on the references of the pool.

Fine-tuning: for every dataset, from the references only (rows 1 .. n_ref - 1) of the pool runs, univariate sequences ending at a random row of the reference, right-aligned and masked on the left (input_mask), with 30% of the patches hidden (Masking of momentfm, as in pre-training); MSE loss on the hidden and observed positions. No labels, no scored row: the pool stays out of sample. Then the causal reconstruction as R4: for every row i the sequence ending at i, and the residual |z_i - reconstruction_i| at the last position. The rows of the reference are reconstructed too, for the variant with the conformal scale of A3.
Scores: A7_max/top5 (raw residual, as R4), A7_A3_max/top5 (residual / max(q0.9 of the residuals of the reference, FLOOR_A7)).
Usage: CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=6 HF_HUB_OFFLINE=1 python -m ros2_anomaly.bench.s_A_A7_moment
"""
import os
import sys
import time

import numpy as np

from ros2_anomaly.bench import s_A_common as A

B = A.B
SEQ = int(os.environ.get("A7_SEQ", "512"))
STEPS = int(os.environ.get("A7_STEPS", "600"))
BATCH = 64
FLOOR_A7 = float(os.environ.get("A7_PAV", "0.25"))


def load_moment():
    torch = A.gpu()
    torch.backends.cuda.matmul.allow_tf32 = True
    from momentfm import MOMENTPipeline
    m = MOMENTPipeline.from_pretrained("AutonLab/MOMENT-1-large", model_kwargs={"task_name": "reconstruction"})
    m.init()
    return m.cuda()


def sequence(z, j, end, seq=SEQ):
    """Series j up to row `end` included, from row 1, right-aligned."""
    x = np.zeros(seq, np.float32)
    m = np.zeros(seq, np.float32)
    v = z[max(1, end + 1 - seq):end + 1, j]
    x[seq - len(v):] = v
    m[seq - len(v):] = 1.0
    return x, m


def fine_tune(model, training_pool, seed=0):
    import torch
    from momentfm.utils.masking import Masking
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    masker = Masking(mask_ratio=0.3, patch_len=8)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=1e-4)
    for p in range(STEPS):
        xs, ms = [], []
        for _ in range(BATCH):
            r = training_pool[rng.integers(len(training_pool))]
            j = int(rng.integers(r.z.shape[1]))
            end = int(rng.integers(min(16, r.n_ref - 1), r.n_ref))
            x, m = sequence(r.z, j, end)
            xs.append(x)
            ms.append(m)
        x = torch.from_numpy(np.stack(xs))[:, None, :].cuda()
        im = torch.from_numpy(np.stack(ms)).cuda()
        mask = masker.generate_mask(x=x, input_mask=im).cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            rec = model(x_enc=x, input_mask=im, mask=mask).reconstruction
        hidden = ((1 - mask) * im)[:, None, :]
        loss = (((rec.float() - x) ** 2) * hidden).sum() / hidden.sum().clamp(min=1)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if p % 100 == 0:
            A.write_log(f"A7 step {p} loss {loss.item():.4f}")
    model.eval()
    return model


def causal_reconstruction(model, r, rows, batch=2048):
    """(rows, series): |z_i - reconstruction of the last position| with the sequence ending at i."""
    import torch
    ns = r.z.shape[1]
    out = np.zeros((len(rows), ns), np.float32)
    pairs = [(k, j) for k in range(len(rows)) for j in range(ns)]
    for a in range(0, len(pairs), batch):
        chunk = pairs[a:a + batch]
        xs, ms = zip(*(sequence(r.z, j, int(rows[k])) for k, j in chunk))
        x = torch.from_numpy(np.stack(xs))[:, None, :].cuda()
        im = torch.from_numpy(np.stack(ms)).cuda()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            rec = model(x_enc=x, input_mask=im, mask=torch.ones_like(im)).reconstruction
        res = (rec[:, 0, -1].float() - x[:, 0, -1]).abs().cpu().numpy()
        kk = np.array([k for k, _ in chunk])
        jj = np.array([j for _, j in chunk])
        out[kk, jj] = res
    return out


def main(dss):
    names = set()
    for ds in dss:
        data = B.load(ds)
        t0 = time.time()
        model = fine_tune(load_moment(), [r for r in data.values() if r.role == "calibration_pool"])
        t_fit = time.time() - t0
        A.write_log(f"A7 {ds}: fine-tuning {t_fit:.0f} s")
        var = {}
        for run, r in data.items():
            c = A.read_cache(f"moment_a7_{SEQ}", ds, run, r.columns)
            if c is None:
                rows = np.arange(A.MIN_REF_ROW, int(r.idx.max()) + 1)
                # the keys are the npz keys of the cache file
                c = {"rows": rows, "res": causal_reconstruction(model, r, rows)}
                A.save_cache(f"moment_a7_{SEQ}", ds, run, r.columns, **c)
            res_t = c["res"][A.rows_of(c, r.idx)]
            res_r = c["res"][A.rows_of(c, np.arange(A.MIN_REF_ROW, r.n_ref))]
            scale = np.maximum(np.quantile(res_r, 0.9, axis=0), FLOOR_A7)
            for name, S in (("", res_t), ("A3_", res_t / scale[None, :])):
                for k, v in A.reduce_series(S).items():
                    var.setdefault(f"{name}{k}", {})[run] = v
        sec = time.time() - t0
        names |= set(A.write_variants("A7", ds, var, f"MOMENT-1-large fine-tuned, causal reconstruction {SEQ}",
                                      seconds=sec, tuning_seconds=t_fit, steps=STEPS))
        A.write_log(f"A7 {ds}: {sec:.0f} s in total")
        del model
    A.measure_models(sorted(names), "A7")


if __name__ == "__main__":
    main(sys.argv[1:] or list(A.DATASET))
