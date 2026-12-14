#!/usr/bin/env python3
"""THE SINGLE LAUNCH: preliminary checks, plan of the cells, executor with the two GPUs, downstream steps (meter, metrics, selection) and state. Called by the launch script; on its own it serves the trials.

The design follows the launch decisions (points 29-38) and the model catalogue (1.1-1.2, route C3 of the bench). In short:
- bench cells per launch dataset: the ones adapted on the run once (seed 0, repeat 0); B1 per repeat r with nested --fold (25 fold sets in one process) and the seeds (2r, 2r+1) as an ensemble (one tree per seed, mean of the logits; point 38); Network A, Network B and family C per repeat r with the seeds (2r, 2r+1) and the 15 «rings» fold sets (5 outer and 10 without outer and inner); for the networks one training per seed and fold set, then a «write» cell with the two seeds (the «ins» file is the ensemble of the two seeds, and it is the one that enters the meter);
- orchestrator cells (scheduler plan --stage launch + resume, a wave of its own per dataset and lane; the root of the waves is <output>/orchestrator_waves via WAVES_ROOT, in the trials too, never the waves folder of the orchestrator; the per-fold files are written by worker.run_launch, and the downstream steps read them from outcomes/launch_outcomes.jsonl);
- downstream steps per dataset when all its cells are FINISHED: listing, launch meter, MLflow metrics --mode launch; then the launch selection on the meters of all the datasets of the plan. fix_selection is NOT done here.
Every cell leaves a row in state/launch_outcomes.jsonl and an MLflow run (experiment launch/cells), FAILED if it fails; a resume skips the FINISHED cells with the same sha256 of the plan; nothing is overwritten (the outputs of a failed attempt are moved aside with a suffix that carries the time).

The programs of the launch (bench scripts, scheduler, meter, selection, MLflow services and this module) run as modules of the package (python -m); every flag and argument of their command lines is as it was.
"""
from __future__ import annotations

import argparse, fcntl, hashlib, itertools, json, os, re, shutil, signal, subprocess, sys, time
from datetime import datetime
from pathlib import Path

from ros2_anomaly import config
from ros2_anomaly.config import BENCH_CACHE_DIR, BENCH_DIR, CAMPAIGN_DIR, LAUNCH_DIR, RUNS_DIR
from ros2_anomaly.orchestration.launch import transfer as TL   # Transfer lane and adaptation axis

# The orchestrator folder of the campaign: working folder of the cells that run the scheduler, the downstream steps
# and the gate (the cwd written in the plan), and home of the fold assignment of the launch.
ORCHESTRATOR_DIR = RUNS_DIR
BENCH = BENCH_DIR
CAMPAIGN = CAMPAIGN_DIR
PY = os.environ.get("LAUNCH_PY", str(config.LAUNCH_PYTHON))
REAL_URI = "http://127.0.0.1:5000"     # Server on SQLite (tracking/mlflow_server.py), copy on the campaign disk (tracking/mlflow_copy.py)
REAL_OUTPUT = LAUNCH_DIR
REAL_ASSIGNMENT = Path(ORCHESTRATOR_DIR, "launch_fold_registry.json")
REAL_REGISTRY = config.LAUNCH_REGISTRY_FILE
REAL_BENCH_CACHE = BENCH_CACHE_DIR                 # the cache root of the bench (default of BENCH_ROOT)
DATASETS =("simulation", "tiago", "tiago_pro", "two_robots", "all_three")
DATASET_ORDER = ("tiago_pro", "tiago", "simulation", "two_robots", "all_three")    # Run per dataset, the transfer lanes after
POOL = ("two_robots", "all_three")
K = 5
REPEATS = {0: (0, 1), 1: (2, 3), 2: (4, 5), 3: (6, 7)}          # point 38
# B1 follows point 38 too: the two seeds of the repeat, as an ensemble (it was a single seed)

# bench families adapted on the run: one cell per dataset (route C3 of the bench); the bench programs run as modules
ADAPTED = {"simple": ["ros2_anomaly.bench.r_pretrained", "SIMPLE"], "e9_e10": ["ros2_anomaly.bench.s_E9_E10"],
           "e5": ["ros2_anomaly.bench.s_E5_mixture"], "e23": ["ros2_anomaly.bench.s_E23_new_simple_models"],
           "j": ["ros2_anomaly.bench.s_J_models"], "s4": ["ros2_anomaly.bench.s_S4_machine"]}
# family C: the phase of the cell (the name of the old bench script without «s_» and «.py», as in the cell ids) and
# the module that runs it
FAMILY_C = {"C_relational": "ros2_anomaly.bench.s_C_relational", "C_tcn": "ros2_anomaly.bench.s_C_tcn",
            "C_svdd": "ros2_anomaly.bench.s_C_svdd", "C_masked": "ros2_anomaly.bench.s_C_masked",
            "C_conditioned": "ros2_anomaly.bench.s_C_conditioned", "C_r6": "ros2_anomaly.bench.s_C_r6"}
# orchestrator lanes: candidates, nulls, floors and controls of catalogue 1.1-1.2
ORCHESTRATOR = {"orc_step": ["voting_ensemble", "zscore"],
                "orc_bc": ["pca_node_two_stage", "zero", "ecod_simplified"],
                "orc_slow_drift": ["isolation_forest_segment_mean_sd", "lstm_autoencoder", "segment_null"],
                "orc_name_free": ["name_free_masked_autoencoder_affine_map", "name_free_null", "name_free_random", "name_free_robust_zscore"]}
ORCHESTRATOR_STAGE = "launch"                    # five-fold lane (orchestration.plan._launch_cells, worker.run_launch)
ORCHESTRATOR_GPU = {"orc_name_free": 1, "orc_slow_drift": 1}   # GPU tokens of the scheduler (M15 and lstm_autoencoder on cuda); the others 0
# The few shot models of the orchestrator, group 2. «Supervised» mode
# (orchestration.plan.MECHANISM_MODE): the anomalous branch learns from the injected rows of the pool, that is
# from the runs of the training folds only (M12_few_shot.cell_pool, a white list); 25 nested sets per
# configuration (protocol.launch_fold_sets, as for B1), the file carries the judged runs only (worker.run_launch). The target ablations remove from the pool the rows of the target of the pool runs, they do not read the
# judged run. Seeds of point 38: M13 and M12 siamese and contrastive (model catalogue) in 4 repeats of 2 seeds.
# M13 on cuda: one GPU token. Neither of the two chooses the runs by itself or reads the test (guard of M1: the pool
# runs are given by the worker, and a judged run in the list stops the cell, in M12_few_shot).
ORCHESTRATOR.update({"orc_few_shot": ["name_free_prototype_distance", "name_free_two_phase_prototypes", "name_free_two_phase_prototypes_hard_negatives",
                                      "name_free_two_phase_prototypes_triplet_weights", "name_free_two_phase_prototypes_contrastive_weights", "name_free_two_phase_prototypes_without_target_rows"],
                     "orc_deep_few_shot": ["name_free_prototypical_network", "name_free_siamese_network", "name_free_contrastive_network",
                                               "name_free_siamese_without_target_rows"]})
# M13 in a trial (tiago): 197 s per cell (two seeds), 179 s of CPU, ~0.95 GiB per process (nvidia-smi):
# the cell is bound to the CPU, not to the card. With one token the 3,100 cells per dataset went in a queue (172 hours
# on tiago): four tokens, four cells together on card 0 (budget: 4 x 2.0 GiB declared).
ORCHESTRATOR_GPU.update({"orc_deep_few_shot": 4})
# Family A of the external pretrained models, group 2, adapted on the run (weights
# never touched, forecast on the reference of the run): the bench module s_A_launch, one cell per dataset; A6 (Toto)
# samples and goes per repeat with the seeds (2r, 2r+1). A2 reads the caches of A1 and A3 (CPU only). A7 tuned on the
# references of the pool is NOT here (it is an adaptation axis; its cache does not carry the fold set): excluded and
# declared in s_A_launch, like R1-R6 of r_pretrained. A7z is MOMENT without tuning.
PRETRAINED_A = {"a1": "A1", "a3": "A3", "a4": "A4", "a5": "A5", "a6": "A6", "a7z": "A7z", "a2": "A2"}
CPU_A, STOCHASTIC_A, DEPENDS_A = ("a2",), ("a6",), {"a2": ("a1", "a3")}


# Group 2 of the orchestrator measured in E12, catalogue rows 41-100 and 1.7, on five folds
# (orchestration.plan._launch_cells, worker.run_launch). Out, with the reason: KitNET (decision 24, excluded from the
# campaign), M1 (reads the test, run choice first_n), M2-M6 and M8 (no window score or first_n:
# orchestration.plan.launch_lane blocks them), geom_* (executor TO_WRITE), segment_accumulation_axes and
# name_free_lane_axes (axes, not models). The deep lanes (cuda for scheduler.gpu_models) have a GPU token, the others
# none.
ORCHESTRATOR.update({"orc_step_g2": ["median_mad_band", "median_mad_band_k_series", "peaks_over_threshold_interval_rule", "adaptive_window"],
                     "orc_bc_g2": ["mahalanobis_node_ledoit_wolf", "pca_whole_window", "theil_sen_pair_residual", "loda"],
                     "orc_bc_deep_g2": ["dense_autoencoder", "usad"],   # usad: pair_alpha_beta split in
                     # worker._launch_bc (point 40.2), trial ok on tiago
                     "orc_sd_g2": ["robust_zscore_segment_mean_sd", "robust_zscore_segment_publication_sd", "robust_zscore_segment_slopes", "two_sample_contrast_segment_halves",
                                   "pca_flattened_segment", "mahalanobis_flattened_segment", "autoregressive_segment_residual", "isolation_forest_segment_mean_sd_slopes"],
                     "orc_sd_deep_g2": ["gru_forecaster", "tcn_autoencoder", "transformer_encoder_masked_tail", "deep_svdd_segments"],
                     "orc_name_free_g2": ["name_free_mahalanobis", "name_free_pca", "name_free_isolation_forest", "name_free_lof", "name_free_one_class_svm"],
                     "orc_mech_g2": ["name_free_quantile_depth_share_outside", "name_free_quantile_depth_max"],
                     "orc_mech_network_g2": ["name_free_masked_autoencoder_shared", "name_free_masked_autoencoder_rescaled", "name_free_masked_autoencoder_two_phase"]})
ORCHESTRATOR_GPU.update({"orc_bc_deep_g2": 1, "orc_sd_deep_g2": 1, "orc_mech_network_g2": 1})
# Measured in a trial on tiago, GPU 0 with 32 cores, one-seed cells: with 8 tcn_ae + 8 lstm_ae
# together the card is saturated (90-96% use in training, 24.4 GiB, ~1.5 GiB per cell), the CPU is not (31% of the
# system, 0.6 cores per cell); the training pace grows by ~3.2 times compared with a single cell. Eight tokens for
# each of the two deep lanes of the Slow Drift (16 cells on card 0), 1.6 GiB per token.
# The two deep lanes of the Slow Drift on BOTH cards, 8 cells per card per lane (16 tokens,
# SCHEDULER_CARDS=2: even slots on 0, odd ones on 1); the memory budget of the lane is split in half between the two
# cards (orchestrator_cards). The other GPU lanes stay on card 0.
TWO_CARDS_ORCHESTRATOR = ("orc_slow_drift", "orc_sd_deep_g2")
ORCHESTRATOR_GPU.update({"orc_slow_drift": 16, "orc_sd_deep_g2": 16})
# M15 affine and M14-M16 with one token went in a queue: on tiago 676 and ~600 s per cell, 79 and
# 200 hours per lane (21 days on all_three). Measured with 8 tokens on card 0: the cell is not slower (510 s against 702)
ORCHESTRATOR_GPU.update({"orc_name_free": 8, "orc_mech_network_g2": 8})


def orchestrator_rss(ds):
    """Memory ceiling of a scheduler worker. 8 GB (scheduler.RSS_MAX_GB) are enough everywhere except on all_three, where
    the P1 of the Slow Drift lanes exceeded it in a trial; the value comes from a later measurement."""
    return float(os.environ.get("LAUNCH_RSS_ORC_GB") or ORCHESTRATOR_RSS_GB.get(ds, 8.0))


ORCHESTRATOR_RSS_GB = {"all_three": 24.0}


def orchestrator_waves(U):
    """The root of the waves of the launch orchestrator (WAVES_ROOT of the scheduler): under the output."""
    return Path(U) / "orchestrator_waves"


ROLES = {"zscore_largest_column": "floor", "mahalanobis_node_plain": "floor", "theil_sen_strong_pairs": "floor",
         "zscore": "floor", "zero": "null", "name_free_null": "null", "segment_null": "null",
         "name_free_random": "null", "name_free_robust_zscore": "control", "ecod_simplified": "control"}
ESTIMATE_S = {"network_a/train": 2300, "network_a/write": 120, "network_b/train": 4500, "network_b/write": 240,
              "c/train": 60, "b1/nested": 1800, "adapted/one": 300, "orc/scheduler": 7200, "downstream/meter": 300,
              "downstream/metrics": 300, "downstream/selection": 120}
# Budget of the GPU memory per card (a single Network B ceiling that gives the other processes 1.25 GiB would be
# false for family C). Peaks per process measured in the general trial (gpu_mem.csv, nvidia-smi
# every 5 s, maximum per process): Network B 6.81 GiB (all_three), Network A 1.13 (1.25 is kept), family C 6.28 (C_r6;
# C_conditioned and C_masked 3.08, C_tcn 1.36, the others 1.05; one value per family, the highest, because family
# C was not measured on all_three), orchestrator lanes with a GPU token 1.01 (name_free_masked_autoencoder_affine_map; lstm_autoencoder not measured,
# 2.0 is kept). A GPU cell starts only if the sum of the peaks of the live processes on the card plus its own stays
# under 85% of 69.7 GiB (59.2) AND if the memory used now (nvidia-smi) plus its peak stays under the same budget: the
# worst case never reaches 70 GiB.
GPU_MEM_GIB, GPU_MARGIN = 69.7, 0.15
PEAK_GIB = {"network_b": 6.81, "network_a": 1.25, "c": 6.3, "orc_gpu": 2.0}
ORCHESTRATOR_CARD = 0          # the orchestrator lanes with a GPU token go on card 0 (SCHEDULER_FIXED_CARD)


def gpu_budget_gib():
    return GPU_MEM_GIB * (1 - GPU_MARGIN)


# Guard of the RAM. Peaks per worker measured on all_three P0 and P1 (ps every 6 s, process group; the maximum of P0 and
# P1): deep Slow Drift 7.5 GiB, lstm 7.3, windowed 7.0, classic 4.1, M15 3.5, M14-M16 3.2, deep BC 3.0, M13 2.9, M12
# 2.1, bench cells up to 4.6. Scale per dataset from the peaks on tiago (0.61) and tiago_pro (0.47), two_robots
# estimated. A cell starts only if the maximum between the declared sum of the live cells and the RAM used now, plus its
# peak, stays under LAUNCH_RAM_MAX_GIB (230): the large lanes of all_three do not fit together, the others do not notice
# the limit.
WORKER_RAM_GIB = {"orc_sd_deep_g2": 7.5, "orc_sd_g2": 7.0, "orc_slow_drift": 7.3, "orc_name_free_g2": 4.1,
                  "orc_name_free": 3.5, "orc_mech_network_g2": 3.2, "orc_bc_deep_g2": 3.0,
                  "orc_deep_few_shot": 2.9, "orc_few_shot": 2.1}
OTHER_RAM_GIB, CELL_RAM_GIB = 2.5, 4.6
RAM_SCALE = {"all_three": 1.0, "two_robots": 0.8, "tiago": 0.62, "simulation": 0.62, "tiago_pro": 0.5, "transfer": 1.0, "all": 1.0}
GPU_ONLY_ORCHESTRATOR = ("orc_sd_deep_g2", "orc_bc_deep_g2", "orc_deep_few_shot", "orc_mech_network_g2")


def ram_gib(c):
    """The declared RAM peak of a cell: workers times the peak per worker, scaled on the dataset."""
    scale = RAM_SCALE.get(c["dataset"], 1.0)
    if c["family"] in ORCHESTRATOR:
        w, g, _ = orchestrator_parallelism(c["family"], c["dataset"])
        n = g if c["family"] in GPU_ONLY_ORCHESTRATOR else w + g
        return max(n, 1) * WORKER_RAM_GIB.get(c["family"], OTHER_RAM_GIB) * scale
    return CELL_RAM_GIB * scale


def used_ram_gib():
    """MemTotal minus MemAvailable, in GiB; 0 if it cannot be read."""
    try:
        m = {line.split(":")[0]: int(line.split()[1]) for line in open("/proc/meminfo")}
        return (m["MemTotal"] - m["MemAvailable"]) / 2**20
    except Exception:
        return 0.0


def peak_gib(c):
    """Declared peak of GPU memory of a cell: its process, or the GPU tokens of a scheduler lane."""
    if c["family"] in ORCHESTRATOR:
        return c.get("gpu_orc", 0) * PEAK_GIB.get(c["family"], PEAK_GIB["orc_gpu"])   # M13 1.0
    return PEAK_GIB.get(c["family"], PEAK_GIB["c"]) if c["resource"] != "cpu" else 0.0


def orchestrator_cards(c):
    """The cards a cell weighs on: the TWO_CARDS_ORCHESTRATOR lanes on 0 and 1 (half of the peak each), the other
    orchestrator lanes on ORCHESTRATOR_CARD; not used for the cells that are not of the orchestrator."""
    return (0, 1) if c["family"] in TWO_CARDS_ORCHESTRATOR else (ORCHESTRATOR_CARD,)


def used_gpu_memory_gib():
    """{card: GiB used now} from nvidia-smi; {} if it does not answer (then only the declared budget applies)."""
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=20)
        return {int(x.split(",")[0]): float(x.split(",")[1]) / 1024 for x in r.stdout.strip().splitlines()}
    except Exception:
        return {}


ALL_FAMILIES = list(ADAPTED) + ["b1", "network_a", "network_b", "c"] + list(ORCHESTRATOR)
ALL_FAMILIES += list(PRETRAINED_A)            # Family A (a2 after a1 and a3, which are its dependencies)
ALL_FAMILIES += list(TL.TRANSFER_FAMILIES)
PEAK_GIB.update({"sd": PEAK_GIB["orc_gpu"], "network_mech": PEAK_GIB["orc_gpu"]})   # point 43.1: orchestrator networks in the transfer lane, like their lanes (2.0 GiB declared)
PEAK_GIB.update({f: PEAK_GIB[m] for f, m in TL.PLAN_FAMILY.items()})   # A 1.25, B 6.81, C 6.3 GiB
# One model per cell (the cells on a machine train five, 4 folds and the whole); from the
# trial (sim, 51 runs): Network A 300 steps 7 s, Network B 200 steps 14-20 s, C 200 steps 1 s, plus 10-20 s of
# loading; here the full values (6000, 3000, 4000 steps) with a margin of 4 for the largest sources
ESTIMATE_S.update({"transfer/network_a/train": 600, "transfer/network_b/train": 1200, "transfer/c/train": 120,
                   "transfer/network_a/write": 120, "transfer/network_b/write": 180, "transfer/c/write": 120,
                   "downstream/transfer_meter": 3600, "downstream/transfer_trace": 300})
# Orchestrator networks in the lane (point 43.1). Measured in a trial (simulation -> TIAGo, g0, GPU 1, 8 cores): Slow
# Drift source 17-101 s, A0+A1 25-29 s, A3 22-235 s (tcn_ae the most expensive); M14 and M16 source 22-26 s, A0+A1 30-38
# s, A3 48-85 s. Here the maximum times three (sources and targets larger than the simulation alone)
ESTIMATE_S.update({"transfer/sd/train": 700, "transfer/sd/write": 120, "transfer/network_mech/train": 300,
                   "transfer/network_mech/write": 120})
ROLES.update({"name_free_prototype_distance": "floor", "name_free_two_phase_prototypes_without_target_rows": "control",
              "name_free_siamese_without_target_rows": "control"})       # Catalogue 1.7 rows 103, 108, 112
# Controls of group 3 on the launch meter, role «check» (the launch selection excludes them from the candidates).
# s_launch_controls: clock and steadiness adapted on the run (one cell); positional oracle and blind decider read
# the labels of the pool only, hence supervised with the 25 nested sets (one cell, like B1). Deterministic: repeat
# 0.
BENCH_CONTROLS = {"run_checks": ["ros2_anomaly.bench.s_launch_controls", "adapted"],
                  "position_checks": ["ros2_anomaly.bench.s_launch_controls", "positional", "--fold", "nested"]}
ADAPTED.update(BENCH_CONTROLS)          # the same cell construction as the adapted families (command + --dataset)
ALL_FAMILIES += list(BENCH_CONTROLS)
ROLES.update({m: "control" for m in ("clock", "steadiness", "positional_oracle", "blind_decider")})
# The weight networks with the initial weights of the seeds of the repeat and no training; adapted on the run (no
# --fold), one file per dataset and repeat (the ensemble of the two seeds), role check. Out: C4_svdd (the centre
# is estimated on the pool) and C_r6.
P37 = {"p37_network_a": [("ros2_anomaly.bench.s_R_network_a", "without_training", ["without_training"])],
       "p37_network_b": [("ros2_anomaly.bench.s_RB_network_b", "without_training", ["without_training"])],
       "p37_c": [(FAMILY_C[ph], ph, ["--without-training"]) for ph in FAMILY_C if ph not in ("C_svdd", "C_r6")]}
ALL_FAMILIES += list(P37)
ESTIMATE_S.update({f"{f}/{phase}": 600 for f, v in P37.items() for _, phase, _ in v})
PEAK_GIB.update({"p37_network_a": PEAK_GIB["network_a"], "p37_network_b": PEAK_GIB["network_b"], "p37_c": PEAK_GIB["c"]})
ROLES.update({f"{b}_P37_{v}_ins": "control" for b in ("R_A_cusum", "RB", "C2_relational", "C5_tcn", "C1_masked",
                                                        "C3_conditioned") for v in ("max", "top5")})
# P37 of C4_svdd. The centre of the Deep SVDD is estimated with the untrained weights of the seed on the
# references of the runs of the training folds only (s_C_common --without-training with --fold): one cell per
# repeat and fold set (the 15 rings), not adapted on the run, role check. C_r6 stays out (point 42).
P37_FOLD = {"p37_svdd": [("ros2_anomaly.bench.s_C_svdd", "C_svdd", ["--without-training"])]}
ALL_FAMILIES += list(P37_FOLD)
ESTIMATE_S.update({"p37_svdd/C_svdd": 120})
PEAK_GIB.update({"p37_svdd": PEAK_GIB["c"]})
ROLES.update({f"C4_svdd_P37_{v}_ins": "control" for v in ("max", "top5")})
# Role floor, as the catalogue says
ROLES.update({m: "floor" for m in ("robust_zscore_segment_mean_sd", "autoregressive_segment_residual", "robust_zscore_segment_slopes")})
# The controls of the catalogue that are not separate cells of this plan, with the reason; the texts are written
# into the plan document (checks_not_run).
CONTROLS_NOT_RUN = {
    "constant_node": "a control of the «where», not a score: already a column of every attribution row "
                     "(attribution; launch_meter --attribution)",
    "blind_prior": "RUN (point 42): columns pav_blind_prior_* of the attribution next to the constant node "
                    "(attribution Cell, blind_prior=; launch_meter --attribution). Definition of the catalogue "
                    "(row 31, floors): it ranks the nodes knowing only which ones are probes of the injector, a "
                    "list declared by the manifest on the assigned development runs, the same for all the runs; "
                    "with no live probe in the window of the alarm it abstains",
    "oracle_constant_node": "EXCLUDED (decision 4; point 44): a control of the «where» that chooses the name by "
                             "looking at the labels of the judged runs; it stays in the screening meter (floors) "
                             "and does not enter the launch",
    "A7_tuned": "EXCLUDED (decision 4; point 44): MOMENT tuned on the references of the pool: its cache does not "
                        "carry the fold set, and between two sets the forecast of a model tuned on the judged run too "
                        "would be needed; A7z without tuning stays",
    "R1-R4_pretrained": "EXCLUDED (decision 4; point 44): duplicates of the A cells or tuning without folds: R1 = "
                           "A3_R1 on the same forecasts, R2 = A4 without the recent rows, R3 tuned in pool, R4 = A7z",
    "leak_gate": "RUN (decision 4; point 44): gate family, one cell per dataset and protocol on the development "
                 "boots only; the verdict LEAK fills the leak column of the listing of the meter, and select_launch "
                 "discards the configuration with the reason",
    "random_400_seeds": "not a separate control: it is name_free_random (already in the launch, lane orc_name_free) "
                        "with 400 seeds instead of the 4 x 2 of point 38; the launch meter judges per repeat",
    "P37_weights_not_trained": "run for Network A, Network B and C relational, tcn, masked, conditioned (families "
                               "p37_network_a, p37_network_b, p37_c, adapted on the run) and for C4_svdd (family "
                               "p37_svdd: centre from the untrained weights on the training folds only, one cell per "
                               "fold set). Out only C_r6: it is in the launch (family c, 300 cells), but it always "
                               "restarts from new weights and has no mode without training distinct from the "
                               "initialisation; for the same reason it is out of the transfer lane (point 42)",
    "B2-B5": "the supervised family is covered by B1 (catalogue; point 42)",
    "node_presence, rule_io_write, n_sigma, best_univariate": "analysis controls the method does not ask for "
                                                                    "(point 42): n_sigma is name_free_robust_zscore, "
                                                                    "already in the launch; io_write is forbidden to "
                                                                    "the models (V10); best_univariate looks at the "
                                                                    "judged labels",
}
# Declarations written into the plan document (declarations)
DECLARATIONS = {
    "n_ref_max_launch": "the symbolic threshold «canonical» of the BC lanes of the orchestrator (pca_node_two_stage "
                        "and the others with canonical in the model catalogue) is n_ref + 1, with n_ref the MAXIMUM "
                        "of the reference windows over the development runs of ALL the boots of the cell, pool and "
                        "judged together (worker._launch_bc, _launch_max_n_ref(ds, sv, pool | judged)): it reads the "
                        "length of the reference of the judged runs, which precedes the fault and carries no labels, "
                        "as the rule of the screening does (plans.screening.max_n_ref). A reference without windows "
                        "in the manifest stops the cell, no fallback",
    "network_b_not_deterministic": "Network B is not deterministic to the byte in training on the GPU (correlation "
                                 "0.99998 between two trainings of the same seed; point 42)",
}
# Peaks per process (nvidia-smi every 3 s, trial on tiago, 42 development runs): A1 2.58 GiB, A3
# 2.02, A6 (the Toto process, one seed at a time) 18.58; A2 CPU only. A4, A5 and A7z not measured: the ceiling of the
# process, 20 GiB (s_A_launch.launch_gpu, set_per_process_memory_fraction) plus 0.6 of CUDA context. M13:
# 0.94 GiB per cell, under the 2.0 per token of orc_gpu. Durations (s) on tiago: A1 1162, A3 1140, A2 40, A6 369 per repeat.
PEAK_GIB.update({"a1": 2.6, "a3": 2.1, "a6": 18.6, "a4": 20.6, "a5": 20.6, "a7z": 20.6})
ESTIMATE_S.update({"a1/one": 1200, "a3/one": 1200, "a4/one": 1200, "a5/one": 1200, "a2/one": 60, "a6/one": 400,
                   "a7z/one": 7200})
# Full OAT grid of M12 and M13, siamese and contrastive with randomness. Cost of the few shot lanes from a trial on
# tiago (67 runs in folds.json): M12 deterministic 80 s per cell (medians: fixed_prototype, the floor, 72; two_phase
# 89), M12 siamese and contrastive 2 seeds per cell, 170 s ESTIMATED (not measured), M13 166 s (prototypical, median;
# 169 s of CPU: one core, the card almost idle). Cells per dataset from the scheduler (oat plan): M12 600 deterministic
# + 1,800 with seeds, M13 3,100. It is scaled with the runs of the dataset (folds.json), linearly: in the pooled
# datasets the pool grows too, so it is an underestimate.
RUNS_PER_DATASET = {"simulation": 69, "tiago": 67, "tiago_pro": 36, "two_robots": 103, "all_three": 172}
ORCHESTRATOR_CPU_S_L238 = {"orc_few_shot": 600 * 80 + 1800 * 170, "orc_deep_few_shot": 3100 * 166}
ORCHESTRATOR_CELLS_PER_DATASET = {"orc_few_shot": 2400, "orc_deep_few_shot": 3100}
# Scheduler workers per lane and dataset (one = one core). About 1,600 CPU hours in all: with 8 workers on the
# three longest lanes and 4 on the others no lane exceeds 55 hours, and together they ask for 13 units of 4 cores against
# the 4-6 of cap_cpu; the executor always leaves one to the others (below): about 100 wall-clock hours, within the week
# of the GPU cells. M13: GPU tokens = workers, so the card does not slow it down (0.94 GiB per cell measured).
ORCHESTRATOR_WORKERS = {("orc_few_shot", "all_three"): 8, ("orc_deep_few_shot", "all_three"): 8,
                        ("orc_deep_few_shot", "two_robots"): 8}
PEAK_GIB.update({"orc_deep_few_shot": 1.0})      # per token (peak_gib), instead of the 2.0 of orc_gpu
PEAK_GIB.update({"orc_slow_drift": 1.6, "orc_sd_deep_g2": 1.6})   # ~1.5 measured


# Bench families of group 2 that were missing. Adapted on the run, one
# cell per dataset: D3 (s_D_theil_sen, scale from the reference of the run), cusum_strong_pair_residual (q_rel_cusum), scan_statistic_no_threshold and
# the eight I2 (s_I_many_streams without --fold: they do not read the pool). Trained NOT supervised and deterministic:
# one fold set per cell, the 15 «anelli» (rings), repeat 0, no seed (point 38: the deterministic ones run once): D1
# and D2 (natural drift from the pool), the variants of I1 with tau from the pool, maha and rel_strong with the shape
# in pool (o_pool); the pool is out of sample per inner fold (the fold). E11 per repeat and fold set, after its
# components (masked_net_hidden_family_max, causal_cnn_learned_cusum_max, ridge_cost_on_work_top5). Out, with the reason: E11b (in the launch it
# coincides with E11_c1_ra_e9), E4 and K (calibration rules, not models), L (validator), analysis variants a..q (row 148).
ADAPTED.update({"d3": ["ros2_anomaly.bench.s_D_theil_sen"], "cusum_strong_pair_residual": ["ros2_anomaly.bench.q_rel_cusum"],
                "i_run": ["ros2_anomaly.bench.s_I_many_streams", "write"]})
BENCH_RINGS = {"d1": ["ros2_anomaly.bench.s_D_cusum"], "d2": ["ros2_anomaly.bench.s_D_glr"],
               "i_training_pool": ["ros2_anomaly.bench.s_I_many_streams", "write"], "pool": ["ros2_anomaly.bench.o_pool"]}
ALL_FAMILIES += ["d3", "cusum_strong_pair_residual", "i_run"] + list(BENCH_RINGS) + ["e11"]
ALL_FAMILIES += ["gate"]                       # Leak_gate per dataset and protocol, a control cell
# durations per cell measured in a trial on tiago (42 runs): D1 7 s, D2 8 s, i_pool 10 s, pool 150 s per
# fold set; here with a margin for all_three (172 runs)
ESTIMATE_S.update({"d1/rings": 60, "d2/rings": 60, "i_training_pool/rings": 120, "pool/rings": 900, "e11/one": 120})
ESTIMATE_S.update({"network_a/weights_p0": 120, "network_b/weights_p0": 120, "gate/leak_gate": 300})


def orchestrator_cpu_s(f, ds):
    """Estimated CPU seconds of a few shot lane on a dataset; None for the other lanes (not measured)."""
    return ORCHESTRATOR_CPU_S_L238[f] * RUNS_PER_DATASET.get(ds, 67) / 67 if f in ORCHESTRATOR_CPU_S_L238 else None


def orchestrator_parallelism(f, ds):
    """(CPU workers of the scheduler, GPU tokens, weight in the executor = cores / 4). The other lanes as before."""
    if f not in ORCHESTRATOR_CPU_S_L238:
        return 8, ORCHESTRATOR_GPU.get(f, 0), 2
    w = ORCHESTRATOR_WORKERS.get((f, ds), 4)
    return w, (w if ORCHESTRATOR_GPU.get(f) else 0), max(1, w // 4)


for _f in ORCHESTRATOR_CPU_S_L238:                   # honest ETA: wall clock = CPU / workers, per dataset
    for _d in RUNS_PER_DATASET:
        ESTIMATE_S[f"orc/{_f}/{_d}"] = round(orchestrator_cpu_s(_f, _d) / orchestrator_parallelism(_f, _d)[0])


def now():
    return datetime.now().isoformat(timespec="seconds")


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def md5_file(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def in_test_mode():
    return os.environ.get("PERIMETER_TEST_MODE", "") == "1"


def uri():
    return os.environ.get("MLFLOW_TRACKING_URI") or REAL_URI


MLFLOW_MIN_GB_LAUNCH, MLFLOW_MIN_INODES_LAUNCH = 40, 2_000_000
MLFLOW_GUARD_GB, MLFLOW_GUARD_INODES = 10, 500_000     # below these, the launch stops as for the campaign disk


def local_store() -> str:
    return os.environ.get("LAUNCH_MLFLOW_DIR") or str(config.LAUNCH_MLFLOW_DIR)


# The curves are read from the progress lines that Network A, Network B and the family C print in the log of the cell.
# Those lines are an interface between the bench programs and this module, and their words stay as the bench prints them
# (seme = seed, piega = fold, passo = step, perdita di controllo = control loss): "<name> seme <s> piega <fold|all>
# passo <n> perdita di controllo <x> AUC <kind> <y>", "<model> <dataset> seme <s>: ..." and "<name> passo <n> val <x>
# ...". The fold word ends up in the MLflow metric names.
_RE_NETWORK = re.compile(r"(\S+) seme (\d+) piega (\S+) passo (\d+) perdita di controllo ([\d.]+) AUC \S+ ([\d.]+)")
_RE_C_SEED = re.compile(r"^(\S+) \S+ seme (\d+):")
_RE_C = re.compile(r"(\S+) passo (\d+) val ([\d.]+)")


def curves_from_log(logf) -> list:
    """The curves of Network A, Network B and family C from the log of the cell: [(key, value, step)]."""
    out, seed = [], "0"
    try:
        text = Path(logf).read_text(errors="replace")
    except OSError:
        return out
    for line in text.splitlines():
        m = _RE_NETWORK.search(line)
        if m:
            n, s, p, st, pe, auc = m.groups()
            out += [(f"curve/{n}_s{s}_fold{p}/loss", float(pe), int(st)), (f"curve/{n}_s{s}_fold{p}/auc", float(auc), int(st))]
            continue
        m = _RE_C_SEED.match(line)
        if m:
            seed = m.group(2)
        m = _RE_C.search(line)
        if m:
            out.append((f"curve/{m.group(1)}_s{seed}/val", float(m.group(3)), int(m.group(2))))
    return out


def cell_name(c) -> str:
    """Readable name of the cell in MLflow (the run name); the exact id stays in the parameter id."""
    parts = [c["family"], c["dataset"], c.get("protocol", "P0"), str(c["phase"]).split("_sim")[0]]
    if c.get("fold"):
        parts.append("fold " + "-".join(map(str, c["fold"])))
    if c.get("repetition") not in (None, 0):
        parts.append(f"r{c['repetition']}")
    if c.get("seed") not in (None, 0):
        parts.append(f"seed {c['seed']}")
    return " · ".join(parts)


def cell_note(c, outcome, rc, reason, dur, tail) -> str:
    """The description of a cell of the plan, the MLflow note of its run."""
    rows = [f"**{c['family']}**, phase `{c['phase']}`", "", f"- Dataset: {c['dataset']}",
            f"- Protocol: {c.get('protocol', 'P0')}", f"- Fold: {c.get('fold')}", f"- Repetition: {c.get('repetition')}",
            f"- Seed: {c.get('seed')}", f"- Outcome: {outcome} (rc {rc}) in {dur / 60:.1f} minutes"]
    if reason:
        rows.append(f"- Reason: {reason[:300]}")
    if tail:
        rows += ["", "```", tail[-800:], "```"]
    return "\n".join(rows)


def assignment_file():
    return Path(os.environ.get("BENCH_ASSIGNMENT") or REAL_ASSIGNMENT)


def ring_fold_sets():
    t = set(range(K))
    out = [sorted(t - {e}) for e in range(K)]
    out += [sorted(t - {e, j}) for e, j in itertools.combinations(range(K), 2)]
    return out


def fold_tag(f):
    return "fa" + "-".join(map(str, f))


# ------------------------------------------------------------------ preliminary checks
def _passed(ok, pb, n0, text):
    if len(pb) == n0:
        ok.append(text)


LAUNCH_PROTOCOLS = ("P0", "P1")   # point 43(2): P0 and P1 (P2 and P3, long sessions and unions, no)
# Every lane of the launch runs on P1 too (point 43(2), rule «all the protocols»; reference = the baseline of the meta
# of P1: robot the baseline of the block, simulation the nearest development baseline, point 30). A P1 cell carries
# «|P1» at the end of the id, «--protocol P1» in the command (measurement_bench.options) and BENCH_PROTOCOL or
# LAUNCH_PROTOCOL in the environment; the P0 cells stay byte for byte (id, command, outputs). Out of P1, with the reason
# in the plan (PROTOCOLS_OUT): the transfer lane (it stays P0, point 43) and the long clean runs (without a P1 leg).
# Selection on P0; P1 alongside (downstream selection --protocol P1), never used to choose.
ORCHESTRATOR_WITHOUT_PROTOCOL = ()          # the Slow Drift on P1 too (__test scaled on the baseline of P1)
# The shared network refuses a reference already seen in training, and in simulation
# decision 2c takes it precisely from the training boots. The guard stays: no P1 there.
EXCLUDED_P1 = {("orc_mech_network_g2", "simulation"), ("orc_mech_network_g2", "all_three")}
FORBIDDEN_ROLES = ("unknown", "outside_launch", "never_in_paper", "to_extract")
FORBIDDEN_IN_POOL = FORBIDDEN_ROLES + ("sealed", "division_test", "pilot")



def _names_machine(m: str, text: str, machines) -> bool:
    """True when the machine m is named in the text. The public names of the machines can contain each other (tiago and
    tiago_pro): the longer names are taken out of the text before looking for a shorter one."""
    for other in sorted(machines, key=len, reverse=True):
        if other != m and m in other:
            text = text.replace(other, " ")
    return m in text

def check_perimeter_per_run(reg, datasets, P):
    """The rule, second draft. For every dataset of the launch, run by run (folds.json and manifest) and reference
    session by reference session:
    - refusal if a pair (machine, block) is unknown, outside_launch, never_in_paper or to be extracted, or pilot in a
      dataset that the registry does not declare pilot ("pilot": true); sealed boots, test of the split and reserved
      are admitted (only the final test with the seal reads them) and are counted in the summary;
    - a session without a block (long July sessions, robot_A, pool_*, unions) is admitted only if no run names it as
      the reference of a protocol read by the launch (LAUNCH_PROTOCOLS); a pool must have blocks_in_pool without
      forbidden blocks (FORBIDDEN_IN_POOL); a missing field gives a warning, not a refusal.
    Returns (problems, rows of the summary and warnings). P is the perimeter module."""
    pb, rows = [], []
    try:
        doc = P.read()
    except (SystemExit, Exception) as e:
        return [f"perimeter unreadable for the run-by-run check: {e}"], rows
    for ds in datasets:
        v = (reg.get("dataset") or {}).get(ds) or {}
        c = Path(v.get("folder", ""))
        try:
            man, fo = json.loads((c / "manifest.json").read_text()), json.loads((c / "folds.json").read_text())
        except Exception as e:
            pb.append(f"{ds}: manifest or folds unreadable for the run-by-run check: {e}")
            continue
        forbidden = FORBIDDEN_ROLES + (() if v.get("pilot") is True else ("pilot",))
        ses, runs = man.get("sessions") or {}, man.get("runs") or {}
        run_f = {r for vv in fo.values() for r in vv}
        read_by = {}                                 # session -> runs that read it in a protocol of the launch
        for rn, rv in runs.items():
            for p in LAUNCH_PROTOCOLS:
                x = rv.get(f"{p.lower()}_reference")
                if x:
                    read_by.setdefault(x, []).append(f"{rn}/{p}")
        groups = {}
        for k in ses:
            ref = k.endswith("__baseline") or "__" not in k
            groups.setdefault(("reference", k) if ref else ("run", k.rsplit("__", 1)[0]), []).append(k)
        for r in sorted(run_f - {n for t, n in groups if t == "run"}):
            pb.append(f"{ds}: run {r} in folds.json without sessions in the manifest")
        count = {"run": {}, "reference": {}}
        for (kind, name), kk in sorted(groups.items()):
            pairs, without = set(), []
            for k in kk:
                s = ses[k]
                bl = set(P.blocks_of_name(k)) | set(P.blocks_of_name(json.dumps([s.get(x) for x in
                                                                                ("origin", "sidecar")])))
                if not s.get("machine"):
                    pb.append(f"{ds}: {kind} {name}: machine not derivable ({k})")
                if bl:
                    pairs |= {(s.get("machine"), b) for b in bl}
                else:
                    without.append(k)
            for k in without:
                s = ses[k]
                if kind == "run":
                    pb.append(f"{ds}: run {name}: session {k} without a block")
                    continue
                if k in read_by:
                    pb.append(f"{ds}: session without a block {k} read by the launch ({', '.join(read_by[k][:3])})")
                pool = k.startswith("pool_") or str(s.get("origin", "")).startswith("union")
                if pool and s.get("blocks_in_pool") is None:
                    rows.append(f"WARNING: {ds}: pool {k} without blocks_in_pool: blocks not verifiable")
                elif pool:
                    bp = set()
                    for x in s.get("blocks_in_pool") or []:
                        x = x.get("block") if isinstance(x, dict) else x
                        bp |= set(P.blocks_of_name(x)) if "block" in str(x) else (
                            {int(x)} if str(x).isdigit() else set())
                    # A mixed pool (robot + sim) can label all the blocks with the machine of the robot (defect
                    # of the wrapper). Block numbers are unique across machines: every block is resolved on the
                    # machines the pool covers (machine of the session, machines named in the name or in the origin,
                    # «sim» in the name = the sim_* machines); refusal only if it is forbidden or unknown on all of
                    # them, a warning for the entries with the wrong machine.
                    m0, text = s.get("machine"), f"{k} {s.get('origin', '')}"
                    covers = [m0] + [m for m in doc["machines"] if m != m0 and (_names_machine(m, text, doc["machines"]) or (
                        "simulation" in k.split("_") and m.startswith("simulation")))]
                    fp, wrong = [], []
                    for b in sorted(bp):
                        rr = {m: P.role(m, b, doc) for m in covers}
                        if all(r in FORBIDDEN_IN_POOL for r in rr.values()):
                            fp.append(f"{b}: " + ", ".join(f"{m}={r}" for m, r in rr.items()))
                        elif rr[m0] in FORBIDDEN_IN_POOL:
                            wrong.append(f"{m0}/{b}->" + next(f"{m}={r}" for m, r in rr.items()
                                                              if r not in FORBIDDEN_IN_POOL))
                    if wrong:
                        rows.append(f"WARNING: {ds}: pool {k}: {len(wrong)} blocks labelled with the wrong machine, "
                                    f"resolved on the machines of the pool {covers}: {', '.join(wrong[:8])}"
                                    + (" ..." if len(wrong) > 8 else ""))
                    if fp:
                        pb.append(f"{ds}: pool {k} with forbidden or unknown blocks on all the machines {covers}: "
                                  f"{'; '.join(fp)}")
                count[kind]["without_block"] = count[kind].get("without_block", 0) + 1
            roles = {P.role(m, b, doc) for m, b in pairs}
            out = sorted(f"{m}/{b}={P.role(m, b, doc)}" for m, b in pairs if P.role(m, b, doc) in forbidden)
            if out:
                pb.append(f"{ds}: {kind} {name} on forbidden pairs: {', '.join(out)}")
            for r in roles:
                count[kind][r] = count[kind].get(r, 0) + 1
        rows.append(f"{ds}: runs {sum(1 for t, _ in groups if t == 'run')} per role {count['run']}, reference "
                    f"sessions {sum(1 for t, _ in groups if t == 'reference')} per role {count['reference']}"
                    f" (runs in the folds {len(run_f)})")
    return pb, rows


def check(a, ok=None, summary=None) -> list:
    """Returns the list of the problems (empty = the launch starts). Writes nothing. ok, summary: lists that receive the
    checks passed and the summary of the run-by-run perimeter."""
    ok = [] if ok is None else ok
    summary = [] if summary is None else summary
    pb = []
    if a.test_mode and not in_test_mode():
        pb.append("--test-mode without PERIMETER_TEST_MODE=1")
    if not a.test_mode and in_test_mode():
        pb.append("PERIMETER_TEST_MODE=1 in the environment: the real launch wants the variable absent (or use --test-mode)")
    if not a.test_mode:
        for v in ("BOOT_PERIMETER", "LAUNCH_REGISTRY", "BENCH_ASSIGNMENT", "BENCH_ROOT",
                  "PERIMETER_ALLOW_TO_EXTRACT"):
            if os.environ.get(v):
                pb.append(f"{v} set: in the real launch the real files apply, remove the variable")
    if mlflow_on() and not a.test_mode and uri() != REAL_URI:
        pb.append(f"MLFLOW_TRACKING_URI {uri()} differs from the real store {REAL_URI}")
    if not a.test_mode:                  # About 15 million files, 4 KiB each on the local disk
        v = os.statvfs(Path(local_store()).parent)
        if v.f_bavail * v.f_frsize / 2**30 < MLFLOW_MIN_GB_LAUNCH or v.f_favail < MLFLOW_MIN_INODES_LAUNCH:
            pb.append(f"local disk of MLflow: {MLFLOW_MIN_GB_LAUNCH} GB and {MLFLOW_MIN_INODES_LAUNCH} free inodes are needed")
    if a.test_mode:
        if "mlruns_launch" in uri() or uri() == REAL_URI or not os.environ.get("LAUNCH_MLFLOW_DIR"):
            pb.append(f"in a trial the MLflow store cannot be the real one ({uri()}); another port and "
                      "LAUNCH_MLFLOW_DIR are needed")
        reg_env = os.environ.get("LAUNCH_REGISTRY", "")
        if not reg_env or Path(reg_env).resolve() == REAL_REGISTRY:
            pb.append("in a trial LAUNCH_REGISTRY must point to a copy")
        if assignment_file().resolve() == REAL_ASSIGNMENT:
            pb.append("in a trial BENCH_ASSIGNMENT must point to a copy")
        root = os.environ.get("BENCH_ROOT", "")
        if not root or Path(root).resolve() == REAL_BENCH_CACHE:
            pb.append("in a trial BENCH_ROOT must point to a trial folder")
        if Path(a.output).resolve() == REAL_OUTPUT:
            pb.append("in a trial the output cannot be the real one")
    _passed(ok, pb, 0, f"consistent environment ({'trial on the copies' if a.test_mode else 'real launch'}), "
                       + (f"MLflow on, store {uri()}" if mlflow_on() else "MLflow off"))
    try:
        from ros2_anomaly.orchestration.launch import perimeter as P   # noqa: PLC0415
    except SystemExit as e:
        return pb + [f"the perimeter refuses: {e}"]
    try:
        reg = P.read_registry()
    except (SystemExit, Exception) as e:
        return pb + [f"launch registry unreadable: {e}"]
    if not isinstance(reg, dict):
        return pb + ["launch registry missing"]
    n0 = len(pb)
    # The fingerprint frozen in the registry belongs to the code it was written with: for the code of this package it is
    # the fingerprint of its files (perimeter.code_fingerprint), written with the perimeter command fingerprint --write
    # once the code is frozen.
    fingerprint = reg.get("code_fingerprint") or {}
    if fingerprint.get("state") != "frozen" or not fingerprint.get("sha256"):
        pb.append("code fingerprint NOT frozen in the registry (perimeter fingerprint --write with the code frozen)")
    else:
        current = P.code_fingerprint()["sha256"]
        if current != fingerprint["sha256"]:
            pb.append(f"code fingerprint changed: registry {fingerprint['sha256'][:12]}, code {current[:12]}")
    _passed(ok, pb, n0, f"code fingerprint frozen and equal to the code ({str(fingerprint.get('sha256'))[:12]})")
    n0 = len(pb)
    try:
        sp = P.sha256()
        if (reg.get("perimeter") or {}).get("sha256") != sp:
            pb.append(f"perimeter not anchored: registry {(reg.get('perimeter') or {}).get('sha256')}, file {sp}")
    except (SystemExit, Exception) as e:
        pb.append(f"perimeter: {e}")
    _passed(ok, pb, n0, f"perimeter anchored to the registry ({(reg.get('perimeter') or {}).get('sha256', '')[:12]})")
    n0 = len(pb)
    try:
        P.require_complete(False, "launch_all")
    except SystemExit as e:
        pb.append(f"sealed stratum to extract: {e}")
    _passed(ok, pb, n0, "no sealed stratum to extract")
    n0 = len(pb)
    af = assignment_file()
    if not af.exists():
        pb.append(f"fold assignment missing: {af}")
    else:
        try:
            P.check_assignment(json.loads(af.read_text()), reg)
        except (SystemExit, Exception) as e:
            pb.append(f"assignment not anchored: {e}")
    _passed(ok, pb, n0, f"fold assignment anchored ({af})")
    n0 = len(pb)
    try:
        root = Path(P.launch_root(reg))
    except (SystemExit, Exception) as e:
        root = None
        pb.append(f"active root of the datasets: {e}")
    if root is not None:
        if os.environ.get("BENCH_DATASETS") and Path(os.environ["BENCH_DATASETS"]).resolve() != root.resolve():
            pb.append(f"BENCH_DATASETS {os.environ['BENCH_DATASETS']} differs from the active root {root}")
        entries = reg.get("dataset") or {}
        for ds in a.datasets:
            v = entries.get(ds)
            if not v:
                pb.append(f"{ds} not registered")
                continue
            c = P.location(v.get("folder", ""))
            if v.get("state") == "superseded" or c.parent.resolve() != root.resolve():
                pb.append(f"{ds}: entry superseded or outside the active root {root}")
                continue
            rebuilt = P.deposit_dataset(c, ds)           # the launch dataset rebuilt from the deposit, its fingerprint
            if rebuilt and rebuilt[0]:
                continue
            for name, key in (("manifest.json", "md5_manifest"), ("folds.json", "md5_folds")):
                f = c / name
                if not v.get(key):
                    pb.append(f"{ds}: {key} missing in the registry")
                elif not f.exists() or md5_file(f) != v[key]:
                    pb.append(f"{ds}: {name} missing or with an md5 different from the registry"
                              + (f" ({rebuilt[1]})" if rebuilt else ""))
        _passed(ok, pb, n0, f"active root {root}; {', '.join(a.datasets)} registered with manifest and folds of the md5 "
                            f"of the registry")
        n0 = len(pb)
        p2, rows = check_perimeter_per_run(reg, [d for d in a.datasets if d in entries], P)
        pb += p2
        summary += rows
        _passed(ok, pb, n0, "run-by-run perimeter: no run or session on forbidden pairs, no session without a block read by the launch")
    n0 = len(pb)
    if any(f in PRETRAINED_A for f in a.families):       # Family A, weights only from the cache (offline)
        hub = Path(os.environ.get("HF_HUB_CACHE") or Path(os.environ.get("HF_HOME") or
                                                          Path.home() / ".cache/huggingface") / "hub")
        weights = {"amazon--chronos-2": ("a1", "a2", "a3", "a4", "a5"), "Datadog--Toto-Open-Base-1.0": ("a6",),
                   "AutonLab--MOMENT-1-large": ("a7z",)}
        for m, ff in weights.items():
            if any(f in a.families for f in ff) and not any((hub / f"models--{m}" / "snapshots").glob("*/*")):
                pb.append(f"family A: weights {m} missing from {hub} (HF_HUB_OFFLINE=1, no network)")
        toto = Path(os.environ.get("TOTO_PY", str(config.TOTO_PYTHON)))
        if "a6" in a.families and not toto.exists():
            pb.append(f"family A: venv of Toto {toto} missing")
        _passed(ok, pb, n0, f"family A: pretrained weights in the cache {hub}")
        n0 = len(pb)
    if any(f in ("network_a", "network_b", "c") or f in PRETRAINED_A or ORCHESTRATOR_GPU.get(f) for f in a.families):
        try:
            n = len(subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=30).stdout.split("\n")[:-1])
        except Exception:
            n = 0
        if n < 2:
            pb.append(f"{n} GPUs visible, 2 are needed")
        _passed(ok, pb, n0, f"{n} GPUs visible")
    n0 = len(pb)
    Path(a.output).mkdir(parents=True, exist_ok=True) if a.test_mode else None
    base = Path(a.output) if Path(a.output).exists() else Path(a.output).parent
    free = shutil.disk_usage(base).free / 2**30
    minimum = float(os.environ.get("LAUNCH_DISK_MIN_GB", 20 if a.test_mode else 300))
    if free < minimum:
        pb.append(f"disk: {free:.0f} GB free under {a.output}, {minimum:.0f} are needed")
    _passed(ok, pb, n0, f"disk: {free:.0f} GB free (minimum {minimum:.0f})")
    return pb


# ------------------------------------------------------------------ plan
# The module of this file: the cells of the downstream steps and of the gate, and the thinning, run it.
PLAN_MODULE = "ros2_anomaly.orchestration.launch.plan"


def cell(fam, ds, phase, command, resource, repeat=0, seed=None, fold=None, depends=(), weight=1, cwd=None, output=True,
         protocol="P0"):
    parts = [fam, ds, phase, f"r{repeat}"] + ([f"s{seed}"] if seed is not None else []) + ([fold_tag(fold)] if fold else [])
    parts += [protocol] if protocol != "P0" else []          # point 43: P0 without a suffix
    return dict(id="|".join(parts), family=fam, dataset=ds, phase=phase, repetition=repeat, seed=seed,
                fold=fold, resource=resource, peso=weight, command=command, depends=list(depends),
                cwd=str(cwd or BENCH), output_npz=output, protocol=protocol)


def in_protocol(c, proto, U):
    """Point 43: the P1 copy of a P0 cell of the bench or of the orchestrator. Id and dependencies with «|P1»,
    the protocol in the command (--protocol for the bench; LAUNCH_PROTOCOL and the wave _P1 for the scheduler), the
    folders of the dependencies of E11 the P1 ones. The P0 cell does not change."""
    d = json.loads(json.dumps(c))
    d.update(id=f"{c['id']}|{proto}", protocol=proto, depends=[f"{x}|{proto}" for x in c["depends"]])
    if c["family"] in ORCHESTRATOR:
        wave = f"single_launch_{c['family']}_{c['dataset']}"
        sh = c["command"][1]
        if sh.count(f"--wave {wave} ") + sh.endswith(f"--wave {wave}") != 3 or "LAUNCH_PROTOCOL" in sh:
            raise SystemExit(f"in_protocol: unexpected scheduler command for {c['id']}")
        sh = re.sub(rf"--wave {re.escape(wave)}(?= |$)", f"--wave {wave}_{proto}", sh)
        d["command"] = ["-c", sh.replace("export WAVES_ROOT=", f"export LAUNCH_PROTOCOL={proto} WAVES_ROOT=", 1)]
        return d
    cmd = list(c["command"])
    for x in c["depends"]:                    # E11: --c1, --ra, --e9 are the folders of the cells it depends on
        old = str(cell_dir(Path(U).resolve(), dict(family=x.split("|")[0], dataset=c["dataset"], id=x)))
        new = str(cell_dir(Path(U).resolve(), dict(family=x.split("|")[0], dataset=c["dataset"], id=f"{x}|{proto}")))
        cmd = [new if y == old else y for y in cmd]
    d["command"] = cmd + ["--protocol", proto]
    if c["family"] in ("network_a", "network_b") and c["phase"] == "train":
        # On P1 the networks are not trained: weights of P0, scoring only. The P1 cell waits for the
        # P0 training of the same seed and fold set and scores the pool; «write» the judged runs
        d["phase"] = "weights_p0"
        d["command"] = ["weights_p0" if x == "train" else x for x in d["command"]]
        d["depends"] = [c["id"]]
    return d


def build_cells(a) -> list:
    if not getattr(a, "protocols", None) or any(p not in LAUNCH_PROTOCOLS for p in a.protocols):
        raise SystemExit(f"plan: protocols {getattr(a, 'protocols', None)!r} missing or not allowed "
                         f"({LAUNCH_PROTOCOLS}); point 43")
    cells = []
    for ds in a.datasets:
        families_ds = [f for f in a.families if ds in a.dataset_of.get(f, a.datasets)]
        for f in families_ds:
            if f == "gate":               # One cell per dataset and protocol
                cells.append(cell(f, ds, "leak_gate", ["-m", PLAN_MODULE, "gate", "--ds", ds],
                                  "cpu", cwd=ORCHESTRATOR_DIR, output=False))
            elif f in ADAPTED:
                cells.append(cell(f, ds, "one", ["-m"] + ADAPTED[f] + ["--dataset", ds], "cpu"))
            elif f == "b1":
                for r in a.repeats:
                    s1, s2 = REPEATS[r]
                    cells.append(cell("b1", ds, "nested", ["-m", "ros2_anomaly.bench.s_B_lgbm", ds, str(s1), str(s2),
                                      "--dataset", ds, "--fold", "nested", "--seed", str(s1), "--repetition", str(r)],
                                      "cpu", repeat=r, seed=s1))
            elif f in ("network_a", "network_b"):
                module = "ros2_anomaly.bench.s_R_network_a" if f == "network_a" else "ros2_anomaly.bench.s_RB_network_b"
                res = "gpu0" if f == "network_a" else "gpu"
                for r in a.repeats:
                    s1, s2 = REPEATS[r]
                    for fo in ring_fold_sets():
                        deps = []
                        for s in (s1, s2):
                            c = cell(f, ds, "train", ["-m", module, "train", str(s), "--dataset", ds, "--fold",
                                     ",".join(map(str, fo)), "--seed", str(s), "--repetition", str(r)],
                                     res, repeat=r, seed=s, fold=fo, output=False)
                            cells.append(c)
                            deps.append(c["id"])
                        cells.append(cell(f, ds, "write", ["-m", module, "write", str(s1), str(s2), "--dataset", ds,
                                          "--fold", ",".join(map(str, fo)), "--seed", str(s1), "--repetition",
                                          str(r)], res, repeat=r, fold=fo, depends=deps))
            elif f == "c":
                for phase, module in FAMILY_C.items():
                    for r in a.repeats:
                        s1, s2 = REPEATS[r]
                        for fo in ring_fold_sets():
                            c = cell("c", ds, phase, ["-m", module, str(s1), str(s2), "--dataset", ds, "--fold",
                                     ",".join(map(str, fo)), "--seed", str(s1), "--repetition", str(r)],
                                     "gpu", repeat=r, fold=fo)
                            cells.append(c)
            elif f in P37:                      # P37, untrained weights, adapted on the run, one per repeat
                for r in a.repeats:
                    s1, s2 = REPEATS[r]
                    for module, phase, extra in P37[f]:
                        cells.append(cell(f, ds, phase, ["-m", module] + extra[:1] + [str(s1), str(s2)] + extra[1:]
                                          + ["--dataset", ds, "--seed", str(s1), "--repetition", str(r)],
                                          "gpu0" if f == "p37_network_a" else "gpu", repeat=r, seed=s1))
                        cells[-1]["seeds"] = [s1, s2]
            elif f in P37_FOLD:                 # P37 of C4_svdd, per repeat and fold set
                for r in a.repeats:
                    s1, s2 = REPEATS[r]
                    for module, phase, extra in P37_FOLD[f]:
                        for fo in ring_fold_sets():
                            cells.append(cell(f, ds, phase, ["-m", module] + extra + [str(s1), str(s2), "--dataset", ds,
                                              "--fold", ",".join(map(str, fo)), "--seed", str(s1), "--repetition",
                                              str(r)], "gpu", repeat=r, seed=s1, fold=fo))
                            cells[-1]["seeds"] = [s1, s2]
            elif f in PRETRAINED_A:          # Family A, adapted on the run
                res = "cpu" if f in CPU_A else "gpu"
                deps = [f"{g}|{ds}|one|r0" for g in DEPENDS_A.get(f, ()) if g in families_ds]
                for r in (a.repeats if f in STOCHASTIC_A else [0]):
                    s1 = REPEATS[r][0] if f in STOCHASTIC_A else None
                    extra = ["--seed", str(s1), "--repetition", str(r)] if s1 is not None else []
                    cells.append(cell(f, ds, "one", ["-m", "ros2_anomaly.bench.s_A_launch", PRETRAINED_A[f], "--dataset", ds]
                                      + extra, res, repeat=r, seed=s1, depends=deps))
            elif f in BENCH_RINGS:           # Deterministic trained models, one fold set per cell
                for fo in ring_fold_sets():
                    cells.append(cell(f, ds, "rings", ["-m"] + BENCH_RINGS[f] + ["--dataset", ds, "--fold",
                                      ",".join(map(str, fo))], "cpu", fold=fo))
            elif f == "e11":                  # After C1 masked, Network A and E9 of the same dataset
                if not {"c", "network_a", "e9_e10"} <= set(families_ds):
                    print(f"e11 {ds}: c, network_a or e9_e10 missing among the families: no cell")
                    continue
                for r in a.repeats:
                    for fo in ring_fold_sets():
                        ids = [f"c|{ds}|C_masked|r{r}|{fold_tag(fo)}", f"network_a|{ds}|write|r{r}|{fold_tag(fo)}",
                               f"e9_e10|{ds}|one|r0"]
                        dirs = [str(cell_dir(Path(a.output).resolve(), dict(family=i.split("|")[0], dataset=ds,
                                                                             id=i))) for i in ids]
                        cells.append(cell("e11", ds, "one", ["-m", "ros2_anomaly.bench.s_E11_heterogeneous", "--c1", dirs[0],
                                          "--ra", dirs[1], "--e9", dirs[2], "--dataset", ds, "--fold",
                                          ",".join(map(str, fo)), "--repetition", str(r)], "cpu", repeat=r, fold=fo,
                                          depends=ids))
            elif f in ORCHESTRATOR:
                wave = f"single_launch_{f}_{ds}"
                scheduler = "-m ros2_anomaly.orchestration.scheduler"
                pw, pg, pp = orchestrator_parallelism(f, ds)        # few shot with workers of their own; the others 8, 2
                cards = ("SCHEDULER_CARDS=2" if f in TWO_CARDS_ORCHESTRATOR          # Deep SD on two cards
                         else f"SCHEDULER_CARDS=1 SCHEDULER_FIXED_CARD={ORCHESTRATOR_CARD}")
                sh = (f"export WAVES_ROOT={orchestrator_waves(a.output).resolve()} {cards}; {PY} {scheduler} plan --wave {wave} --stage "
                      f"{ORCHESTRATOR_STAGE} --mode oat --dataset {ds} --models {' '.join(ORCHESTRATOR[f])} && {PY} {scheduler} "
                      f"resume --wave {wave} --cpu {pw} --gpu {pg} --rss-max-gb {orchestrator_rss(ds)} && {PY} -m "
                      f"{PLAN_MODULE} wave "
                      f"--wave {wave}")      # Rc other than zero if a cell of the wave is not ok
                c = cell(f, ds, "scheduler", ["-c", sh], "cpu", weight=pp, cwd=ORCHESTRATOR_DIR)
                c["gpu_orc"] = pg                        # For the memory budget of card 0
                cells.append(c)
        for proto in [p for p in a.protocols if p != "P0"]:      # point 43: the P1 cells of the dataset
            cells += [in_protocol(c, proto, a.output) for c in cells if c["dataset"] == ds
                      and c["protocol"] == "P0" and c["family"] not in ORCHESTRATOR_WITHOUT_PROTOCOL
                      and (c["family"], ds) not in EXCLUDED_P1]
        if "P0" not in a.protocols:
            cells = [c for c in cells if c["dataset"] != ds or c["protocol"] != "P0"]
        if a.max_cells:
            kept, count = [], {}
            for c in [c for c in cells if c["dataset"] == ds]:
                k = (c["family"], c["phase"], c["protocol"])
                count[k] = count.get(k, 0) + 1
                if count[k] <= a.max_cells:
                    kept.append(c)
            while True:              # In a chain (e11 depends on write, write on train)
                ids = {c["id"] for c in kept}
                rest = [c for c in kept if all(d in ids for d in c["depends"])]
                if len(rest) == len(kept):
                    break
                kept = rest
            cells = [c for c in cells if c["dataset"] != ds] + kept
        for proto in a.protocols:           # point 43: meter and metrics per protocol
            proto_ids = [c["id"] for c in cells if c["dataset"] == ds and c["protocol"] == proto]
            pp = ["--protocol", proto] if proto != "P0" else []
            if proto_ids and not a.no_downstream:
                m = cell("downstream", ds, "meter", ["-m", PLAN_MODULE, "downstream", "meter", "--ds", ds] + pp,
                         "cpu", depends=proto_ids, cwd=ORCHESTRATOR_DIR, output=False, protocol=proto)
                m["depends_terminal"] = list(proto_ids)    # A failed cell does not block the downstream steps of the dataset
                cells.append(m)
                cells.append(cell("downstream", ds, "metrics", ["-m", PLAN_MODULE, "downstream", "metrics",
                                  "--ds", ds] + pp, "cpu", depends=[m["id"]], cwd=ORCHESTRATOR_DIR, output=False, protocol=proto))
    cells += TL.plan_cells(a, cell, REPEATS, downstream=PLAN_MODULE)   # After
    errors_a2 = TL.check_specialists(a, ORCHESTRATOR)     # point 43.2: the specialist of the same
    if errors_a2:                                           # configuration must be in the plan
        raise SystemExit("STOP: transfer lane without an A2 specialist:\n  " + "\n  ".join(errors_a2))
    # The selection on a machine waits ONLY for the meters per dataset. The transfer lane has
    # dependencies of its own and never blocks it: its downstream step starts when all its cells are finished, failed
    # ones too (depends_terminal; a missing repeat is an error written in its outputs), and the comparison with the
    # specialists (transfer_trace) waits for the meters per dataset and the downstream step of the lane
    meters = [c["id"] for c in cells if c["family"] == "downstream" and c["phase"] == "meter" and c["protocol"] == "P0"]
    if meters:
        cells.append(cell("downstream", "all", "selection", ["-m", PLAN_MODULE, "downstream", "selection"],
                          "cpu", depends=meters, cwd=ORCHESTRATOR_DIR, output=False))
    for proto in [p for p in a.protocols if p != "P0"]:     # point 43: P1 alongside, it does not choose
        mp = [c["id"] for c in cells if c["family"] == "downstream" and c["phase"] == "meter" and c["protocol"] == proto]
        if mp:
            cells.append(cell("downstream", "all", "selection", ["-m", PLAN_MODULE, "downstream",
                              "selection", "--protocol", proto], "cpu", depends=mp, cwd=ORCHESTRATOR_DIR, output=False,
                              protocol=proto))
    mt = [c["id"] for c in cells if c["family"] == "downstream" and c["phase"] == "transfer_meter"]
    if mt and meters:
        cells.append(cell("downstream", "all", "transfer_trace", ["-m", PLAN_MODULE, "downstream",
                          "transfer_trace"], "cpu", depends=meters + mt, cwd=ORCHESTRATOR_DIR, output=False))
        cells[-1]["depends_terminal"] = list(mt)
    for c in cells:          # The real pair of seeds in the metadata
        if c["family"] in ("b1", "network_a", "network_b", "c") and c["repetition"] in REPEATS:
            c["seeds"] = ([c["seed"]] if c["phase"] in ("train", "weights_p0")
                         else list(REPEATS[c["repetition"]]))
            if c["seed"] is None:            # c and write of the networks: the input seed (--seed s1); the id does not change
                c["seed"] = REPEATS[c["repetition"]][0]
    return cells


def write_environment(f):
    """What is needed to redo a cell three months from now: Python, packages, cards, driver.
    Once per plan, out of the core: the sha of the plan does not depend on this file."""
    if Path(f).exists():
        return
    def run_out(cmd):
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
            return r.stdout.strip() if r.returncode == 0 else f"rc {r.returncode}: {r.stderr[-200:]}"
        except Exception as e:                                  # noqa: BLE001
            return f"{type(e).__name__}: {e}"
    doc = dict(created=now(), python=run_out([PY, "-c", "import sys; print(sys.version)"]),
               torch=run_out([PY, "-c", "import torch; print(torch.__version__, torch.version.cuda)"]),
               packages=run_out([PY, "-m", "pip", "freeze", "--all"]).splitlines(),
               venv_toto=run_out([os.environ.get("TOTO_PY", str(config.TOTO_PYTHON)), "-m", "pip", "freeze"]).splitlines(),
               nvidia=run_out(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"]),
               model_python=PY, variables={k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS",
                                                                            "CUDA_DEVICE_ORDER", "PYTHONHASHSEED")})
    Path(f).write_text(json.dumps(doc, indent=1))


def write_code_bundle(f):
    """The fingerprint says whether the code changed, it does not bring it back. A copy of the code
    of the launch next to the plan, with the three registries: three months from now regenerate_cell starts from here. Out
    of the core of the plan. The code of the launch is the checkout of this package: the Python modules of ros2_anomaly/
    and the files of configs/ (the model catalogue and the other configuration)."""
    if Path(f).exists():
        return
    import tarfile                                              # noqa: PLC0415
    repo = config.REPO_ROOT
    roots = [(repo / "ros2_anomaly", ("**/*.py",)), (config.CONFIGS_DIR, ("**/*",))]
    t = Path(str(f) + ".tmp")
    with tarfile.open(t, "w:gz") as h:
        for root, patterns in roots:
            for m in patterns:
                for q in sorted(root.glob(m)):
                    if q.is_file() and ".before_" not in q.name and "__pycache__" not in q.parts:
                        h.add(q, arcname=str(q).lstrip("/"))
        for n in ("launch_registry.json", "boot_perimeter.json", "launch_fold_registry.json"):
            q = {"launch_registry.json": os.environ.get("LAUNCH_REGISTRY") or config.LAUNCH_REGISTRY_FILE,
                 "boot_perimeter.json": os.environ.get("BOOT_PERIMETER") or config.BOOT_PERIMETER_FILE,
                 "launch_fold_registry.json": assignment_file()}[n]
            h.add(q, arcname=f"registries/{n}")
    t.rename(f)


def write_plan(a):
    from ros2_anomaly.orchestration.launch import perimeter as P   # noqa: PLC0415
    reg = P.read_registry()
    cells = build_cells(a)
    core = dict(cells=[dict({k: c[k] for k in ("id", "command", "depends", "resource", "cwd")},
                            **({"depends_terminal": c["depends_terminal"]} if c.get("depends_terminal") else {}))
                       for c in cells],
                code_fingerprint=(reg.get("code_fingerprint") or {}).get("sha256"),
                registry_sha256=sha256_file(P.registry_file()), assignment_sha256=sha256_file(assignment_file()),
                test_mode=a.test_mode, uri=uri())
    sha = hashlib.sha256(json.dumps(core, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    counts, per_protocol = {}, {}
    for c in cells:
        pr = c.get("protocol", "P0")
        k = f"{c['family']}/{c['phase']}" + (f"@{pr}" if pr != "P0" else "")    # point 43
        counts.setdefault(k, {}).setdefault(c["dataset"], 0)
        counts[k][c["dataset"]] += 1
        per_protocol.setdefault(c["family"], {}).setdefault(pr, 0)
        per_protocol[c["family"]][pr] += 1
    doc = dict(schema="launch_plan/1", created=now(), sha256=sha, n_cells=len(cells), counts=counts,
               datasets=a.datasets, families=a.families, repetitions=a.repeats,
               seeds={r: REPEATS[r] for r in a.repeats}, fold_sets=[fold_tag(f) for f in ring_fold_sets()],
               output=str(Path(a.output).resolve()), arguments=sys.argv[1:], cells=cells, **core_meta(core))
    doc.update(checks_not_run=CONTROLS_NOT_RUN,       # Out of the core, the sha does not change
               transfer_excluded=dict(getattr(TL, "EXCLUDED", {})), declarations=DECLARATIONS,
               adapted_on_run=declared_adapted(a.families),    # The plan declares it
               protocols=a.protocols, cells_per_protocol=per_protocol,    # point 43
               protocols_outside=dict(PROTOCOLS_OUT))
    U = Path(a.output)
    (U / "plans").mkdir(parents=True, exist_ok=True)
    f = U / "plans" / f"plan_{sha[:12]}.json"
    if f.exists():
        if json.loads(f.read_text())["sha256"] != sha:
            raise SystemExit(f"STOP: {f} exists with another sha256")
    else:
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(doc, indent=1))
        os.link(tmp, f)
        tmp.unlink()
    (U / "plans" / "active_plan.txt").write_text(str(f) + "\n")
    write_environment(U / "plans" / f"environment_{sha[:12]}.json")
    write_code_bundle(U / "plans" / f"code_{sha[:12]}.tar.gz")
    print_plan(doc)
    print(f"PLAN {f}\nSHA256 {sha}")
    return doc, f


# The lanes and choices that are out of P1 or change on P1, with the reason; written into the plan document
# (protocols_outside).
PROTOCOLS_OUT = {
    "Slow Drift of the orchestrator (orc_slow_drift, orc_sd_g2, orc_sd_deep_g2)": "ON P1 (point 43): training on "
        "the __pre and calibration of the e-process on the baselines of the pool as on P0 (same tensors, same key of "
        "the cache of the fits, worker._sd_train_and_score); the judged __test scaled (median and MAD per metric, "
        "Dataset3.scale_of) on the whole baseline of the meta of P1 instead of on its first 30 windows "
        "(worker._launch_slow_drift_bench, judged_scale of build_campaign_bench)",
    "transfer": "P0 only (point 43: the transfer lane stays P0)",
    "shared network on P1 in simulation (orc_mech_network_g2 on simulation and all_three)": "point 46: the guard of "
        "the shared network refuses the reference seen in training, and with decision 2c the reference of the "
        "simulation comes from those boots; no exception, no P1 on those datasets",
    "networks on P1": "decision 1a (point 44): Network A and Network B on P1 with the weights of P0, scoring only, "
                      "no retraining",
    "P1 reference per cell": "decision 2c (point 44): p1_reference.py: in simulation a baseline of the training "
                             "boots of the cell; rule 1 intact",
    "long clean runs": "P0 only by construction (build_launch_dataset.py point 4: P1 would contain the same "
        "baseline); on P1 measurement_bench.launch_runs and the worker leave them out with the reason",
}


def core_meta(n):
    return {k: n[k] for k in ("code_fingerprint", "registry_sha256", "assignment_sha256", "test_mode", "uri")}


def print_plan(doc):
    print(f"plan {doc['sha256'][:12]}: {doc['n_cells']} cells; datasets {doc['datasets']}; repeats "
          f"{doc['repetitions']} (seeds {doc['seeds']}); 15 fold sets for the networks: {' '.join(doc['fold_sets'])}")
    dss = doc["datasets"] + (["all"] if any("all" in v for v in doc["counts"].values()) else [])
    print(f"{'family/phase':26s}" + "".join(f"{d:>10s}" for d in dss) + f"{'total':>9s}")
    for k in sorted(doc["counts"]):
        v = doc["counts"][k]
        print(f"{k:26s}" + "".join(f"{v.get(d, 0):>10d}" for d in dss) + f"{sum(v.values()):>9d}")
    hours = sum(ESTIMATE_S.get(estimate_key(c), 300) for c in doc["cells"]) / 3600
    print(f"estimate of the computation in series: {hours:.0f} hours (GPU and CPU together; parallelism divides it)")
    lanes_table(doc)
    pp = doc.get("cells_per_protocol") or {}
    if pp:                                    # point 43: P0 and P1 cells per lane
        print(f"{'lane':26s}" + "".join(f"{p:>8s}" for p in doc.get("protocols", ["P0"])))
        for f in sorted(pp):
            print(f"{f:26s}" + "".join(f"{pp[f].get(p, 0):>8d}" for p in doc.get("protocols", ["P0"])))


def lanes_table(doc):
    """Per few shot lane and dataset, cells of the scheduler, estimated CPU and GPU hours, workers, wall-clock hours."""
    rows = [c for c in doc["cells"] if c["family"] in ORCHESTRATOR_CPU_S_L238]
    if not rows:
        return
    print(f"{'few shot lane':24s}{'dataset':>10s}{'cells':>7s}{'CPU h':>9s}{'GPU h':>9s}{'wrk':>7s}"
          f"{'tokens':>8s}{'wgt':>5s}{'wall h':>9s}")
    tot = [0, 0.0, 0.0]
    for c in rows:
        w, g, p = orchestrator_parallelism(c["family"], c["dataset"])
        n = ORCHESTRATOR_CELLS_PER_DATASET[c["family"]]
        cpu = orchestrator_cpu_s(c["family"], c["dataset"]) / 3600
        gpu = cpu if g else 0.0                  # M13: the cell holds the card for its whole duration
        tot = [tot[0] + n, tot[1] + cpu, tot[2] + gpu]
        print(f"{c['family']:24s}{c['dataset']:>10s}{n:>7d}{cpu:>9.0f}{gpu:>9.0f}{w:>7d}{g:>8d}{p:>5d}"
              f"{ESTIMATE_S[estimate_key(c)] / 3600:>9.1f}")
    print(f"{'total':34s}{tot[0]:>7d}{tot[1]:>9.0f}{tot[2]:>9.0f}  (M12 siamese and contrastive estimated, not measured)")


def estimate_key(c):
    if c["family"] in TL.TRANSFER_FAMILIES:      # Source and A3 train, A0 and A1 score
        return "transfer/" + TL.PLAN_FAMILY[c["family"]] + ("/train" if ("_source_" in c["phase"]
                                                                       or "_A3_" in c["phase"]) else "/write")
    if c["family"] in ADAPTED:
        return "adapted/one"
    if c["family"] in ORCHESTRATOR:
        if c["family"] in ORCHESTRATOR_CPU_S_L238:      # estimate per lane and dataset (the rest not measured)
            return f"orc/{c['family']}/{c['dataset']}"
        return "orc/scheduler"
    if c["family"] == "c":
        return "c/train"
    return f"{c['family']}/{c['phase']}"


# ------------------------------------------------------------------ MLflow (never blocking, never silent)
_EXPERIMENT_ID = {}


def mlflow_on() -> bool:
    """MLflow is off unless MLFLOW_LAUNCH=1: the plan, the executor, the cells and the downstream steps then log
    their runs to the store of uri(); off, nothing is written to MLflow and every output on disk is the same."""
    return os.environ.get("MLFLOW_LAUNCH") == "1"


def mlflow_run(experiment, name, params, tags, artifacts, status, curves=None, note=None):
    if not mlflow_on():
        return None, "MLflow off (MLFLOW_LAUNCH is not 1)"
    try:
        os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
        os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
        os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
        os.environ.setdefault("MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT", "true")
        from mlflow.tracking import MlflowClient
        if in_test_mode():                    # Like the runs of the score files (mlflow_tracking), tag trial=1
            tags = dict(tags, test_mode="1")
        cl = MlflowClient(tracking_uri=uri())
        if experiment not in _EXPERIMENT_ID:       # On the file store it reads all the experiments
            e = cl.get_experiment_by_name(experiment)
            _EXPERIMENT_ID[experiment] = e.experiment_id if e else cl.create_experiment(experiment)
            from ros2_anomaly.tracking import mlflow_tracking as TM            # noqa: PLC0415
            cl.set_experiment_tag(_EXPERIMENT_ID[experiment], "mlflow.note.content", TM.experiment_description(experiment))
        eid = _EXPERIMENT_ID[experiment]
        if note:
            tags = dict(tags, **{"mlflow.note.content": note})
        r = cl.create_run(eid, run_name=name[:250], tags={k: str(v)[:5000] for k, v in tags.items()})
        from mlflow.entities import Metric, Param                      # noqa: PLC0415
        cl.log_batch(r.info.run_id, params=[Param(k, str(v)[:6000]) for k, v in params.items()])
        stamp = int(time.time() * 1000)
        mm = [Metric("duration_min", float(tags.get("duration_s") or 0) / 60, stamp, 0)] if "duration_s" in tags else []
        mm += [Metric(k, v, stamp, p) for k, v, p in (curves or ())]
        for i in range(0, len(mm), 900):
            cl.log_batch(r.info.run_id, metrics=mm[i:i + 900])
        for x in artifacts:
            if x and Path(x).exists():
                cl.log_artifact(r.info.run_id, str(x))
        cl.set_terminated(r.info.run_id, status=status)
        return r.info.run_id, None
    except Exception as e:
        print(f"MLflow ERROR ({experiment}/{name}): {e!r}", file=sys.stderr, flush=True)
        return None, repr(e)


# ------------------------------------------------------------------ executor
def read_outcomes(U):
    f = U / "state" / "launch_outcomes.jsonl"
    return [json.loads(line) for line in open(f)] if f.exists() else []


def _retry_emfile(fn, tries=120, wait=5.0):
    """On the campaign disk (virtiofs) the host can run out of descriptors (errno 24 from open, with the guest at
    12,000 open files): the executor must not die, and leave the cells in progress orphaned, for a write of its state."""
    for i in range(tries):
        try:
            return fn()
        except OSError as e:
            if e.errno != 24 or i == tries - 1:
                raise
            print(f"{now()} WARNING errno 24 on the output, retrying in {wait:.0f} s", flush=True)
            time.sleep(wait)


def append_outcome(U, row):
    f = U / "state" / "launch_outcomes.jsonl"

    def write():
        with open(f, "a") as h:
            h.write(json.dumps(row) + "\n")
            h.flush()
            os.fsync(h.fileno())
    _retry_emfile(write)


def cell_dir(U, c):
    return U / "npz" / c["family"] / c["dataset"] / c["id"].replace("|", "__")


def environment(U, c, gpu, plan):
    env = dict(os.environ)
    env.update(BENCH_SET="v1_launch", MLFLOW_LAUNCH="1" if mlflow_on() else "0", MLFLOW_TRACKING_URI=uri(),
               MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT="true",
               MLFLOW_MODE_ATTRIBUTION="five_folds", MLFLOW_ALLOW_FILE_STORE="true", MLFLOW_DISABLE_AGENT_HINT="1",
               LAUNCH_PLAN=str(plan), LAUNCH_OUTPUT=str(U), BENCH_ASSIGNMENT=str(assignment_file()),
               OMP_NUM_THREADS="2" if gpu is not None else "4", GPU_0_GRANTED="1",
               CUDA_VISIBLE_DEVICES="" if gpu is None else str(gpu),
               PYTHONUNBUFFERED="1", PYTHONFAULTHANDLER="1")   # Order of stdout/stderr, and a trace on signals too
    from ros2_anomaly.orchestration.launch import perimeter as P   # noqa: PLC0415
    env["BENCH_DATASETS"] = str(P.launch_root(P.read_registry()))
    if c["output_npz"]:
        env["BENCH_OUTPUT"] = str(cell_dir(U, c))
    for v in ("BENCH_DATASET", "BENCH_FOLD", "BENCH_SEED", "BENCH_REPETITION", "MLFLOW_EXPERIMENT",
              "BENCH_PROTOCOL", "LAUNCH_PROTOCOL"):
        env.pop(v, None)
    if c.get("protocol", "P0") != "P0":         # point 43: the protocol in the environment too
        env["BENCH_PROTOCOL"] = env["LAUNCH_PROTOCOL"] = c["protocol"]
    return env


def error_from_log(logf, rc, gpu):
    """The error of a failed cell. The traceback already goes into the log (stderr=STDOUT); here the state of the
    card is written at the end of the log and, if a traceback is missing, the fact that the exit happened without a Python
    exception. Returns the last exception line in full (a torch OOM exceeds 1,500 characters: the bare tail would lose
    its name) plus the tail of the log. The lines added to the log also go into the MLflow run of the cell (tag error
    and note)."""
    text = logf.read_text(errors="replace")
    rows = [r for r in text.splitlines() if re.match(r"^[A-Za-z_][\w.]*(Error|Exception|Interrupt|Exit)\b", r)]
    extra = [f"# {now()} rc={rc}" + (f" (signal {-rc})" if rc < 0 else "")]
    if "Traceback (most recent call last)" not in text and "Fatal Python error" not in text:
        extra.append("# no traceback in the log: exit without a Python exception (signal, sys.exit or os._exit)")
    if gpu is not None:
        m = used_gpu_memory_gib()
        extra.append(f"# memory of card {gpu} at the close: {m.get(gpu, float('nan')):.2f} GiB used")
    with open(logf, "a") as h:
        h.write("\n".join(extra) + "\n")
    return ((rows[-1][:1200] + "\n") if rows else "") + "\n".join(extra) + "\n" + text[-1500:]


def move_attempt(p):
    if p.exists() and (p.is_file() or any(p.iterdir())):
        dest = p.with_name(p.name + f".attempt_{datetime.now():%Y%m%d_%H%M%S}")
        p.rename(dest)
        return dest
    return None


def execute(a):
    U = Path(a.output)
    pf = Path((U / "plans" / "active_plan.txt").read_text().strip())
    plan = json.loads(pf.read_text())
    sha = plan["sha256"]
    (U / "state").mkdir(parents=True, exist_ok=True)
    (U / "log").mkdir(parents=True, exist_ok=True)
    lock = open(U / "state" / "lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        raise SystemExit("STOP: another executor holds the launch (state/lock)")
    lock.write(str(os.getpid()))
    lock.flush()
    cells = {c["id"]: c for c in plan["cells"]}
    outcomes = read_outcomes(U)
    done = {r["id"] for r in outcomes if r.get("plan_sha256") == sha and r.get("outcome") == "FINISHED"}
    print(f"{now()} plan {sha[:12]}: {len(cells)} cells, {len(done & set(cells))} already FINISHED skipped", flush=True)
    state = {i: ("FINISHED" if i in done else "expected") for i in cells}
    live = {}
    stop = {"hour": False}
    signal.signal(signal.SIGTERM, lambda *_: stop.update(hour=True))
    signal.signal(signal.SIGINT, lambda *_: stop.update(hour=True))
    ncpu = os.cpu_count() or 32
    cap_gpu = {0: a.gpu0_max, 1: a.gpu1_max}
    cap_nb = {0: a.network_b_gpu0, 1: a.network_b_gpu1}
    print(f"{now()} GPU memory: budget {gpu_budget_gib():.1f} GiB per card (85% of {GPU_MEM_GIB}), peaks "
          f"{PEAK_GIB}; Network B at most {cap_nb} per card", flush=True)

    def declared_memory(g):
        return sum(peak_gib(v[1]) / (len(orchestrator_cards(v[1])) if v[3] is None else 1) for v in live.values()
                   if v[3] == g or (v[3] is None and v[1].get("gpu_orc") and g in orchestrator_cards(v[1])))

    def fits(g, c, used):
        p = peak_gib(c) / (len(orchestrator_cards(c)) if c.get("gpu_orc") else 1)     # Lanes on two cards
        return (declared_memory(g) + p <= gpu_budget_gib()) and (g not in used or used[g] + p <= gpu_budget_gib())

    def close(i, rc, reason=""):
        p, c, t0, gpu, logf = live.pop(i) if i in live else (None, cells[i], time.time(), None, None)
        outcome = "FINISHED" if rc == 0 else ("INTERRUPTED" if reason == "interrupted" else "FAILED")
        state[i] = outcome
        dur = time.time() - t0
        tail = ""
        if logf and Path(logf).exists() and rc != 0:
            tail = _retry_emfile(lambda: error_from_log(Path(logf), rc, gpu))
        rid, err = mlflow_run("launch/cells", cell_name(c), dict(id=i, family=c["family"], dataset=c["dataset"],
                              phase=c["phase"], fold=c["fold"], seed=c["seed"], repetition=c["repetition"],
                              command=" ".join(c["command"]), plan_sha256=sha, protocol=c.get("protocol", "P0")),
                              dict(outcome=outcome, rc=rc, reason=reason, gpu=gpu, duration_s=round(dur, 1),
                                   protocol=c.get("protocol", "P0"),
                                   plan_sha256=sha, error=tail[-1500:]), [logf],
                              "FINISHED" if outcome == "FINISHED" else ("KILLED" if outcome == "INTERRUPTED" else "FAILED"),
                              curves=curves_from_log(logf) if logf else None, note=cell_note(c, outcome, rc, reason, dur, tail))
        append_outcome(U, dict(id=i, plan_sha256=sha, outcome=outcome, rc=rc, reason=reason, start=datetime.fromtimestamp(t0)
                               .isoformat(timespec="seconds"), end=now(), duration_s=round(dur, 1), gpu=gpu, log=logf,
                               family=c["family"], dataset=c["dataset"], phase=c["phase"], mlflow_run=rid, mlflow_error=err,
                               protocol=c.get("protocol", "P0")))
        print(f"{now()} {outcome:10s} {i} rc={rc} {dur:.0f}s {reason}", flush=True)

    def write_in_progress():
        doc = dict(updated=now(), pid=os.getpid(), plan=str(pf), plan_sha256=sha,
                   in_progress=[dict(id=i, pid=v[0].pid, gpu=v[3], da_s=round(time.time() - v[2])) for i, v in live.items()])
        t = U / "state" / "in_progress.json.tmp"
        _retry_emfile(lambda: t.write_text(json.dumps(doc, indent=1)))
        t.rename(U / "state" / "in_progress.json")

    def start(i, gpu):
        c = cells[i]
        if c["output_npz"]:
            d = move_attempt(cell_dir(U, c))
            if d:
                print(f"{now()} outputs of the previous attempt moved to {d}", flush=True)
            cell_dir(U, c).mkdir(parents=True, exist_ok=True)
        logf = U / "log" / (i.replace("|", "__") + ".log")
        d = move_attempt(logf)
        if d:
            print(f"{now()} log of the previous attempt moved to {d}", flush=True)
        cmd = (["bash"] + c["command"]) if c["command"][0] == "-c" else [PY] + c["command"]
        h = _retry_emfile(lambda: open(logf, "w"))
        h.write(f"# {now()} {' '.join(cmd)}\n# cwd {c['cwd']} gpu {gpu}\n")
        h.flush()
        p = subprocess.Popen(cmd, cwd=c["cwd"], env=environment(U, c, gpu, pf), stdout=h, stderr=subprocess.STDOUT,
                             start_new_session=True)
        live[i] = (p, c, time.time(), gpu, str(logf))
        started["gib"] += ram_gib(c)
        state[i] = "in_progress"
        print(f"{now()} STARTED    {i} gpu={gpu} pid={p.pid}", flush=True)

    # The campaign disk is shared. Under LAUNCH_DISK_GUARD_GB (150) free no new cells, the scheduler lanes close
    # the cells in progress (state/STOP, as the scheduler command stop does), the executor writes it into
    # state/STOP_DISK.txt and, once those in progress are finished, exits: the launch is resumed with the same
    # plan.
    guard_gb = float(os.environ.get("LAUNCH_DISK_GUARD_GB", 150))
    ram_max = float(os.environ.get("LAUNCH_RAM_MAX_GIB", 230))
    started = {"gib": 0.0}             # declared peak of the cells started in this round, not yet in MemAvailable
    thin_proc, thin_after, thin_threshold = None, 0.0, float(os.environ.get("LAUNCH_THIN_BELOW_GB", 400))
    disk_stop = U / "state" / "STOP_DISK.txt"
    disk_stop.unlink(missing_ok=True)
    disk_full = False

    # A cell dead of errno 24 (on the side of the network disk, not of the processes) is redone, up to 3 times, 10 minutes later
    tries24, restart_at = {}, {}
    copy_hours = float(os.environ.get("LAUNCH_COPY_MLFLOW_HOURS", 2))
    copy_proc, copy_after = None, time.time() + copy_hours * 3600
    server_after = 0.0                     # The MLflow server is checked every minute and restarted if it is dead
    # Server, machine sampler and copies only with a real server; the tests switch them off
    services = mlflow_on() and uri().startswith("http") and os.environ.get("LAUNCH_WITHOUT_MLFLOW_SERVICES") != "1"
    from ros2_anomaly.tracking import mlflow_server as SM               # noqa: PLC0415
    if services:
        with _retry_emfile(lambda: open(U / "log" / "machine_mlflow.log", "a")) as hm:
            subprocess.Popen([PY, "-m", "ros2_anomaly.tracking.mlflow_machine", "--pid", str(os.getpid())], stdout=hm,
                             stderr=subprocess.STDOUT, start_new_session=True,
                             env=dict(os.environ, MLFLOW_TRACKING_URI=uri(), MLFLOW_LAUNCH="1"))

    def start_copy():
        with _retry_emfile(lambda: open(U / "log" / "copy_mlflow.log", "a")) as hl:
            return subprocess.Popen([PY, "-m", "ros2_anomaly.tracking.mlflow_copy", "--archive", local_store(), "--dest",
                                     str(U / "mlflow_copies")], stdout=hl, stderr=subprocess.STDOUT, start_new_session=True)

    def redo_errno24(i, rc):
        if rc == 0 or stop["hour"] or tries24.get(i, 0) >= 3:
            return False
        if b"Too many open files" not in _retry_emfile(lambda: Path(live[i][4]).read_bytes()):
            return False
        live.pop(i)
        tries24[i] = tries24.get(i, 0) + 1
        restart_at[i] = time.time() + float(os.environ.get("LAUNCH_EXPECTED_ERRNO24_S", 600))
        state[i] = "expected"
        print(f"{now()} REDO       {i} rc={rc}: errno 24, attempt {tries24[i]} of 3", flush=True)
        return True

    def stop_for_disk(free, where=None):
        disk_stop.write_text(f"{now()} {free:.1f} GB free on {where or U}, guard {guard_gb:.0f} GB: no new cells; "
                             "after freeing space: launch_all.sh --resume\n")
        print(f"{now()} DISK STOP: {free:.1f} GB free on {where or U}, guard {guard_gb:.0f} GB", flush=True)
        for v in live.values():
            if v[1]["family"] in ORCHESTRATOR:
                pr = v[1].get("protocol", "P0")
                d = orchestrator_waves(U) / (f"single_launch_{v[1]['family']}_{v[1]['dataset']}" + (f"_{pr}" if pr != "P0" else ""))
                if (d / "state").is_dir():
                    (d / "state" / "STOP").write_text(f"disco {now()}\n")

    # Per dataset and protocol, from the smallest; on a tie as before (networks, family C, CPU). It is not a
    # gate: a cell of a later dataset starts if the earlier ones wait for a resource, the guards stay
    rank = {d: n for n, d in enumerate(DATASET_ORDER)}
    order = sorted(cells, key=lambda i: (rank.get(cells[i]["dataset"], len(rank)), cells[i].get("protocol", "P0"),
                                         0 if cells[i]["resource"] == "gpu0" else 1 if cells[i]["resource"] == "gpu"
                                         else 2, cells[i]["family"] == "downstream",
                                         -(ESTIMATE_S.get(estimate_key(cells[i]), 0) if cells[i]["family"]
                                           in ORCHESTRATOR_CPU_S_L238 else 0)))   # few shot, the longest first
    while True:
        for i, v in list(live.items()):
            rc = v[0].poll()
            if rc is not None and not redo_errno24(i, rc):
                close(i, rc)
        if stop["hour"]:
            for i, v in list(live.items()):
                try:
                    os.killpg(v[0].pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
            time.sleep(10)
            for i, v in list(live.items()):
                try:
                    os.killpg(v[0].pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                v[0].wait()
                close(i, -15, "interrupted")
            write_in_progress()
            print(f"{now()} stopped on request; resume with launch_all.sh --resume", flush=True)
            return 3
        if thin_proc is not None and thin_proc.poll() is not None:
            print(f"{now()} thinning finished rc={thin_proc.returncode}", flush=True)
            thin_proc = None
        if (thin_proc is None and time.time() >= thin_after and not stop["hour"]
                and shutil.disk_usage(U).free / 2**30 < thin_threshold):
            # Lazy, one process at a time, safe under a kill (launch thinning module)
            thin_after = time.time() + 600
            with _retry_emfile(lambda: open(U / "log" / "thin.log", "a")) as hlog:
                thin_proc = subprocess.Popen([PY, "-m", PLAN_MODULE, "--output", str(U), "thin"],
                                             cwd=ORCHESTRATOR_DIR, env=dict(os.environ, BENCH_ASSIGNMENT=str(assignment_file())),
                                             stdout=hlog, stderr=subprocess.STDOUT, start_new_session=True)
            print(f"{now()} thinning started, pid {thin_proc.pid}", flush=True)
        if services and time.time() >= server_after:
            server_after = time.time() + 60
            if not SM.is_alive(20.0):
                print(f"{now()} WARNING MLflow server down, restarting it: {SM.ensure(240)}", flush=True)
        if copy_proc is not None and copy_proc.poll() is not None:
            print(f"{now()} MLflow copy finished rc={copy_proc.returncode}", flush=True)
            copy_proc = None
        if services and copy_proc is None and time.time() >= copy_after and not stop["hour"]:
            copy_after = time.time() + copy_hours * 3600
            copy_proc = start_copy()
        if not disk_full:
            free_gb = shutil.disk_usage(U).free / 2**30
            if free_gb < guard_gb:
                disk_full = True
                stop_for_disk(free_gb)
            v_loc = os.statvfs(Path(local_store()).parent)
            if (v_loc.f_bavail * v_loc.f_frsize / 2**30 < MLFLOW_GUARD_GB or v_loc.f_favail < MLFLOW_GUARD_INODES) \
                    and not disk_full:
                disk_full = True
                stop_for_disk(v_loc.f_bavail * v_loc.f_frsize / 2**30, f"{local_store()} (inode {v_loc.f_favail})")
        if disk_full:
            write_in_progress()
            if not live and thin_proc is None:                  # the thinning is awaited: it is what frees space
                print(f"{now()} stopped for the disk; resume with launch_all.sh --resume", flush=True)
                return 4
            time.sleep(a.poll_interval_s)
            continue
        used = used_gpu_memory_gib() if any(state[i] == "expected" and (cells[i]["resource"] != "cpu" or
                                                                     cells[i].get("gpu_orc")) for i in order) else {}
        ram_now, started["gib"] = used_ram_gib(), 0.0
        for i in order:
            if state[i] != "expected" or restart_at.get(i, 0) > time.time():
                continue
            c = cells[i]
            # A dependency in depends_terminal only needs to be finished, FAILED or SKIPPED too (the
            # downstream step of the transfer lane); INTERRUPTED always stops
            term = set(c.get("depends_terminal") or ())
            deps = [state[d] if d not in term or state[d] not in ("FAILED", "SKIPPED") else "FINISHED"
                    for d in c["depends"]]
            if any(s in ("FAILED", "INTERRUPTED", "SKIPPED") for s in deps):
                state[i] = "SKIPPED"
                close(i, -1, "dependency not FINISHED: " + ",".join(d for d in c["depends"]
                                                                    if state[d] != "FINISHED")[:500])
                state[i] = "FAILED"
                continue
            if not all(s == "FINISHED" for s in deps):
                continue
            if live and max(sum(ram_gib(v[1]) for v in live.values()), ram_now + started["gib"]) + ram_gib(c) > ram_max:
                continue                # Guard of the RAM; with nothing in progress a cell always starts
            g_use = {g: sum(1 for v in live.values() if v[3] == g) for g in (0, 1)}
            gpu_live = sum(g_use.values())
            cpu_use = sum(v[1]["peso"] for v in live.values() if v[3] is None)
            cap_cpu = max(1, (ncpu - a.reserve - (gpu_live + 1) // 2) // 4)
            # the few shot lanes (the longest ones) always leave at least one unit to the other CPU cells
            fs_use = sum(v[1]["peso"] for v in live.values() if v[3] is None and v[1]["family"] in ORCHESTRATOR_CPU_S_L238)
            fs_ok = c["family"] not in ORCHESTRATOR_CPU_S_L238 or fs_use + c["peso"] <= max(1, cap_cpu - 1)
            if c["resource"] == "cpu":
                if fs_ok and cpu_use + c["peso"] <= cap_cpu and (not c.get("gpu_orc") or
                                                                 all(fits(g, c, used) for g in orchestrator_cards(c))):
                    start(i, None)
                    for g in (orchestrator_cards(c) if c.get("gpu_orc") else ()):
                        if g in used:
                            used[g] += peak_gib(c) / len(orchestrator_cards(c))
            elif c["resource"] == "gpu0":
                n_na = sum(1 for v in live.values() if v[1]["family"] == "network_a")
                if n_na < a.network_a_max and g_use[0] < cap_gpu[0] and fits(0, c, used):
                    start(i, 0)
                    if 0 in used:
                        used[0] += peak_gib(c)
            else:
                if c["family"] == "network_b":
                    free_cards = [g for g in (1, 0) if g_use[g] < cap_gpu[g] and
                                  sum(1 for v in live.values() if v[1]["family"] == "network_b" and v[3] == g) < cap_nb[g]]
                else:
                    free_cards = sorted((g for g in (0, 1) if g_use[g] < cap_gpu[g]), key=lambda g: g_use[g] - cap_gpu[g])
                free_cards = [g for g in free_cards if fits(g, c, used)]
                if free_cards:
                    start(i, free_cards[0])
                    if free_cards[0] in used:
                        used[free_cards[0]] += peak_gib(c)
        write_in_progress()
        if not live and all(s != "expected" for s in state.values()):
            break
        time.sleep(a.poll_interval_s)
    if copy_proc is not None:
        copy_proc.wait()
    if services:
        start_copy().wait()                   # The last copy of MLflow, with the plan finished
    n = {s: sum(1 for x in state.values() if x == s) for s in set(state.values())}
    print(f"{now()} END of plan {sha[:12]}: {n}", flush=True)
    return 0 if set(n) <= {"FINISHED"} else 1


# ------------------------------------------------------------------ downstream steps
def listing(U, plan, ds, proto="P0"):
    el, missing = [], []
    pool = ds in POOL
    rows = []
    for c in plan["cells"]:
        if c["dataset"] != ds or not c["output_npz"] or c.get("protocol", "P0") != proto:
            continue
        if c["family"] in ORCHESTRATOR:
            # One row per launch cell in outcomes/launch_outcomes.jsonl (worker.run_launch); the
            # configuration is model + fingerprint of the hyperparameters, without folds or seeds
            f = orchestrator_waves(U) / (f"single_launch_{c['family']}_{ds}" + (f"_{proto}" if proto != "P0" else "")) \
                / "outcomes" / "launch_outcomes.jsonl"
            if not f.exists():
                missing.append(c["id"])
                continue
            for line in open(f):
                r = json.loads(line)
                if r.get("outcome") == "ok" and r.get("score_file") and r.get("dataset") == ds:
                    r["_conf"], r["_fam"] = r["configuration"], c["family"]
                    rows.append(r)
            continue
        f = cell_dir(U, c) / "bench_outcomes.jsonl"
        if not f.exists():
            missing.append(c["id"])
            continue
        for line in open(f):
            r = json.loads(line)
            if r.get("dataset") == ds and r.get("outcome") == "ok" and r.get("score_file"):
                r["_conf"], r["_fam"] = r["model"], c["family"]
                rows.append(r)
    leak = gate_verdict(U, ds, proto)             # The leak column comes from the gate
    if leak is None:
        if any(c["family"] == "gate" and c["dataset"] == ds and c.get("protocol", "P0") == proto
               for c in plan["cells"]):
            missing.append(f"gate {ds} {proto}")
        leak = False
    test_nulls = set()
    if in_test_mode():                    # trial: the substitute nulls declared to the launch selection are nulls here too
        t = os.environ.get("LAUNCH_SELECTION_TEST_MODE", "").split()
        if "--substitute-nulls" in t:
            for x in t[t.index("--substitute-nulls") + 1:]:
                if x.startswith("--"):
                    break
                test_nulls.add(x)
    ensemble_nets = {r["_fam"] for r in rows if str(r.get("seed", "")).startswith("ins")
                     and r["_fam"] not in ORCHESTRATOR}      # orchestrator: one file per cell, already the ensemble
    groups = {}
    for r in rows:
        if r["_fam"] in ensemble_nets and not str(r.get("seed", "")).startswith("ins"):
            continue                       # networks: the ensemble of the two seeds enters, not the single seed
        groups.setdefault((r["_conf"], int(r.get("repetition") or 0)), []).append(r)
    from ros2_anomaly.orchestration.launch.perimeter import configuration_key   # noqa: PLC0415
    # The entries in the order of the names of the launch code (the order of the rows of the meter)
    for (conf, rep), rr in sorted(groups.items(), key=lambda kv: (configuration_key(kv[0][0]), kv[0][1])):
        files = sorted({x for r in rr for x in ([r["score_file"]] if isinstance(r["score_file"], str)
                                                 else r["score_file"])})
        cpu = sorted(float(r.get("cpu_s") or 0) for r in rr)
        mod = rr[0]["model"]
        el.append(dict(configuration=conf + (f"@{ds}" if pool else ""), repetition=rep, model=mod,
                       cost_s=cpu[len(cpu) // 2] if cpu else None,
                       role="null" if mod in test_nulls else ROLES.get(mod, "candidate"),
                       expected_catalogue_role=ROLES.get(mod, "candidate"), leak=leak,
                       adapted_on_run=adapted_of_entry(plan, rr, conf, mod), file=files))
        if proto != "P0":                          # point 43: the protocol in the entry of the meter
            el[-1]["protocol"] = proto
    return el, missing


def declared_adapted(families) -> dict:
    """Adapted on the run is declared by the plan, per family, not by the script. Bench: the families
    with one cell per dataset without --fold (ADAPTED except position_checks, P37 of the networks, family A) yes,
    the others (b1, networks, c, rings, e11, p37_svdd, position_checks) no. Orchestrator lanes: per model, the mode
    of orchestration.plan.launch_lane on the entry of the catalogue (models.yaml), the same the cell uses."""
    out = {}
    entries = None
    for f in families:
        if f in ORCHESTRATOR:
            if entries is None:
                import yaml                                     # noqa: PLC0415
                from ros2_anomaly.orchestration import plan as orchestration_plan   # noqa: PLC0415
                entries = {v["id"]: v for v in yaml.safe_load(orchestration_plan.MODELS_YAML.read_text())["models"]}
            out[f] = {m: orchestration_plan.launch_lane(entries[m])[1] == "adapted_on_run" for m in ORCHESTRATOR[f]}
        elif f in TL.TRANSFER_FAMILIES:
            continue
        else:
            out[f] = ((f in ADAPTED and "--fold" not in ADAPTED[f]) or f in P37 or f in PRETRAINED_A)
    return out


def adapted_of_entry(plan, rr, conf, mod) -> bool:
    """The declaration of the plan for the family (or the model of the lane); the row of the script is only compared
    with it: if the row carries the field and does not agree, it is an error (point 42)."""
    fam = rr[0]["_fam"]
    decl = (plan.get("adapted_on_run") or {}).get(fam)
    if isinstance(decl, dict):
        decl = decl.get(mod)
    if decl is None:
        raise SystemExit(f"{conf}: the plan does not declare adapted_on_run for {fam}/{mod} (point 42: the plan "
                         "declares it; redo the plan)")
    said = {bool(r["adapted_on_run"]) for r in rr if r.get("adapted_on_run") is not None}
    if said and said != {bool(decl)}:
        raise SystemExit(f"{conf}: the plan declares adapted_on_run={bool(decl)} for {fam}, the row of the script "
                         f"says {sorted(said)}: they do not agree (point 42)")
    return bool(decl)


def wave_outcome(a) -> int:
    """The executor cell that launches a wave of the orchestrator (scheduler plan + resume) ends FINISHED
    only if ALL the cells of the plan of the wave have an outcome row "ok" in the ledgers of the workers and the wave
    has no cells in progress, queued, rejected by the downstream check or blocked. Scheduler resume exits 0 even with
    failed cells: without this check 11 configurations out of 12 made a FINISHED cell. Exits 3 with the list of the
    cells that are not ok."""
    if not a.wave:
        print("wave: --wave is missing")
        return 2
    d = Path(os.environ.get("WAVES_ROOT") or orchestrator_waves(a.output)) / a.wave
    fp, fs = d / "plan.jsonl", d / "state" / "campaign.json"
    if not fp.is_file() or not fs.is_file():
        print(f"WAVE {a.wave}: {fp if not fp.is_file() else fs} missing")
        return 3
    plan = {}
    for row in fp.read_text().splitlines():
        if row.strip():
            c = json.loads(row)
            plan[c["signature"]] = c.get("label") or c["signature"][:12]
    outcomes = {}
    for f in sorted((d / "outcomes").glob("worker_*.jsonl")):
        for row in f.read_text().splitlines():
            if row.strip():
                r = json.loads(row)
                if r.get("signature") in plan:
                    outcomes.setdefault(r["signature"], []).append(str(r.get("outcome")))
    st = json.loads(fs.read_text())
    # A configuration that judges nothing (internal condition) is a result: excluded, never chosen, listed in
    # excluded.json of the wave; it does not make the lane fail
    ALLOWED = {"internal_condition_not_satisfied"}
    excluded = [k for k in sorted(plan) if "ok" not in outcomes.get(k, []) and outcomes.get(k)
                and set(outcomes[k]) <= ALLOWED]
    if excluded:
        (d / "excluded.json").write_text(json.dumps({k: plan[k] for k in excluded}, indent=1))
        print(f"WAVE {a.wave}: {len(excluded)} configurations excluded for an internal condition (escluse.json)")
    bad = [f"{plan[k]} ({k[:12]}): {', '.join(outcomes.get(k, [])) or 'no row'}"
           for k in sorted(plan) if "ok" not in outcomes.get(k, []) and k not in excluded]
    term = {x: n for x, n in (st.get("terminals") or {}).items() if x not in ALLOWED}
    status = {k: (term if k == "terminals" else st.get(k))
              for k in ("in_progress", "queued", "rejected", "blocked", "terminals", "rejected_gates")
              if (term if k == "terminals" else st.get(k))}
    ok = sum(1 for k in plan if "ok" in outcomes.get(k, []))
    if bad or status:
        print(f"WAVE {a.wave} FAILED: {ok} cells ok out of {len(plan)}; state {status}")
        for m in bad:
            print(f"  NOT OK  {m}")
        return 3
    print(f"WAVE {a.wave} OK: {ok} cells ok out of {len(plan)}")
    return 0


def gate(a) -> int:
    """Leak_gate on the development boots of the dataset only, a view of links outside the dataset
    (worker._admitted_view). The verdict goes into <output>/gate/<ds>__<protocol>.json, which listing() carries
    into the leak column. LEAK is not an error of the cell: rc 0; rc other than 0 only if the gate does not run."""
    import dataclasses, tempfile, types                         # noqa: E401,PLC0415
    from ros2_anomaly.orchestration import worker                       # noqa: PLC0415
    from ros2_anomaly.orchestration import protocol as core             # noqa: PLC0415
    from ros2_anomaly.orchestration.launch import perimeter as P        # noqa: PLC0415
    from ros2_anomaly.pipeline import train_all                         # noqa: PLC0415
    U = Path(os.environ.get("LAUNCH_OUTPUT") or a.output)
    ds = P.location(P.read_registry()["dataset"][a.ds]["folder"])
    dev = core.launch_development(ds, assignment_file())
    full = core.load_boots(ds)
    boots = tuple(dataclasses.replace(x, run=tuple(r for r in x.run if r in dev["run"]))
                  for x in full.boots if x.name in dev["boots"])
    ctx = types.SimpleNamespace(bench=dataclasses.replace(full, boots=boots),
                                where=lambda r, run=True: (None, "outside the development"), set_of=lambda boot: "-")
    with tempfile.TemporaryDirectory(prefix="view_gate_") as tmp:
        view = worker._admitted_view(ds, a.protocol, set(dev["boots"]), ctx, Path(tmp))
        # A run without a declared target (long clean runs, shadow saturations) would make the gate «not
        # assessable» on every dataset of the launch: it names no node, so it leaves the view and is counted in the verdict
        fm = view["root"] / "manifest.json"
        man = json.loads(fm.read_text())
        no_target = sorted(n for n, x in man["runs"].items() if not (str(x.get("target_name") or "").strip()
                                                                     or str(x.get("target") or "").strip()))
        man["runs"] = {n: x for n, x in man["runs"].items() if n not in no_target}
        fm.write_text(json.dumps(man))
        for n in no_target:
            (view["root"] / a.protocol / n).unlink(missing_ok=True)
        r = dict(train_all.leak_gate(view["root"], a.protocol))
    if view["runs_removed_for_reference"] and r.get("verdict") == "ok":
        r.update(verdict="not evaluable", reason=f"{len(view['runs_removed_for_reference'])} runs outside the view")
    r.update(dataset=a.ds, protocol=a.protocol, n_runs_in_view=len(view["read_runs"]), run_without_removed_target=no_target,
             runs_removed_for_reference=view["runs_removed_for_reference"], when=now())
    (U / "gate").mkdir(parents=True, exist_ok=True)
    f = U / "gate" / f"{a.ds}__{a.protocol}.json"
    t = f.with_suffix(f".tmp{os.getpid()}")
    t.write_text(json.dumps(r, indent=1, default=str))
    t.rename(f)
    print(f"gate {a.ds} {a.protocol}: {r.get('verdict')} {r.get('reason', '')}", flush=True)
    return 0


def gate_verdict(U, ds, proto):
    """True if the gate of the dataset and protocol gave LEAK, None if the plan has no such cell."""
    f = Path(U) / "gate" / f"{ds}__{proto}.json"
    return (json.loads(f.read_text()).get("verdict") == "LEAK") if f.is_file() else None


def downstream(a):
    U = Path(os.environ.get("LAUNCH_OUTPUT") or a.output)
    pf = Path(os.environ.get("LAUNCH_PLAN") or (U / "plans" / "active_plan.txt").read_text().strip())
    plan = json.loads(pf.read_text())
    V = U / "downstream" / plan["sha256"][:12]
    V.mkdir(parents=True, exist_ok=True)
    assignment = str(assignment_file())
    pr = a.protocol                         # point 43: P0 in the plain folders, P1 in <ds>__P1
    sfx = f"__{pr}" if pr != "P0" else ""
    if a.downstream_step == "meter":
        last = {}
        for r in read_outcomes(U):
            if r.get("plan_sha256") == plan["sha256"]:
                last[r["id"]] = r.get("outcome")
        proto_of = {c["id"]: c.get("protocol", "P0") for c in plan["cells"]}
        failed = sorted(i for i, e in last.items() if e != "FINISHED" and i.split("|")[1] == a.ds
                        and proto_of.get(i) == pr and not i.startswith("downstream|"))
        V.mkdir(parents=True, exist_ok=True)
        (V / f"cells_not_finite_{a.ds}{sfx}.json").write_text(json.dumps(failed, indent=1))
        if failed:                              # The downstream step starts anyway, but says so
            print(f"WARNING: {len(failed)} cells of {a.ds} {pr} not finished, out of the meter: {failed[:5]}", flush=True)
        el, missing = listing(U, plan, a.ds, pr)
        missing = [m for m in missing if m not in failed]      # the failed ones are already in the list above
        if missing:
            raise SystemExit(f"STOP: cells without bench_outcomes.jsonl: {missing}")
        if not el:
            raise SystemExit(f"STOP: empty listing for {a.ds} {pr}")
        fe = V / f"list_{a.ds}{sfx}.json"
        move_attempt(fe)
        fe.write_text(json.dumps(el, indent=1))
        out = V / "meter" / f"{a.ds}{sfx}"
        move_attempt(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        print(f"listing {a.ds}: {[(e['configuration'], e['repetition'], len(e['file'])) for e in el]}", flush=True)
        rc = subprocess.call([PY, "-m", "ros2_anomaly.orchestration.launch.meter", "--assignment", assignment, "--list",
                              str(fe), "--out", str(out), "--dataset", a.ds, "--attribution"], cwd=ORCHESTRATOR_DIR)
        mlflow_run("launch/downstream", f"meter_{a.ds}{sfx}", dict(dataset=a.ds, plan_sha256=plan["sha256"], list=str(fe),
                   protocol=pr), dict(rc=rc, protocol=pr), [fe] + sorted(out.glob("*.json")),
                   "FINISHED" if rc == 0 else "FAILED")
        return rc
    if a.downstream_step == "metrics":
        out = V / "metrics" / f"{a.ds}{sfx}"
        move_attempt(out)
        out.mkdir(parents=True, exist_ok=True)
        rc = subprocess.call([PY, "-m", "ros2_anomaly.tracking.mlflow_metrics", "--mode", "launch", "--meter",
                              str(V / "meter" / f"{a.ds}{sfx}"), "--out", str(out)], cwd=ORCHESTRATOR_DIR)
        mlflow_run("launch/downstream", f"metrics_{a.ds}{sfx}", dict(dataset=a.ds, plan_sha256=plan["sha256"],
                   protocol=pr), dict(rc=rc, protocol=pr), [], "FINISHED" if rc == 0 else "FAILED")
        return rc
    if a.downstream_step == "transfer":          # The meter of the transfer lane
        out = V / "transfer"
        move_attempt(out)
        cmd = [PY, "-m", "ros2_anomaly.orchestration.launch.transfer", "meter", "--root", str(U / "transfer"),
               "--assignment", assignment, "--out", str(out)] + (["--test-mode"] if in_test_mode() else [])
        rc = subprocess.call(cmd, cwd=ORCHESTRATOR_DIR)
        mlflow_run("launch/downstream", "transfer", dict(plan_sha256=plan["sha256"], command=" ".join(cmd)),
                   dict(rc=rc), sorted(out.glob("*.json")) if out.exists() else [], "FINISHED" if rc == 0 else "FAILED")
        return rc
    if a.downstream_step == "transfer_trace":   # Out of the selection, after the two downstream steps
        dm = sorted(p for p in (V / "meter").iterdir() if p.is_dir() and ".attempt_" not in p.name
                    and "__P" not in p.name)              # point 43: the transfer stays P0
        ft = V / "transfer" / "transfer_per_run.csv"
        if not ft.exists():
            print(f"transfer_trace: {ft} missing (the downstream step of the lane failed before writing)")
            return 3
        out = V / "selection" / "trace.json"
        move_attempt(out.with_name("transfer_trace.json"))
        out.parent.mkdir(parents=True, exist_ok=True)
        cmd = [PY, "-m", "ros2_anomaly.orchestration.launch.selection", "--only-transfer",
               "--per-run"] + [str(d / "launch_meter_per_run.csv") for d in dm] + \
              ["--per-judgement"] + [str(d / "launch_meter_per_judgement.csv") for d in dm] + \
              ["--meter-inputs"] + [str(d / "input_launch_meter.json") for d in dm] + \
              ["--assignment", assignment, "--out", str(out), "--transfer-per-run", str(ft)] + \
              (["--test-mode"] if in_test_mode() else [])
        rc = subprocess.call(cmd, cwd=ORCHESTRATOR_DIR)
        mlflow_run("launch/downstream", "transfer_trace", dict(plan_sha256=plan["sha256"], command=" ".join(cmd)),
                   dict(rc=rc), [p for p in [out.with_name("transfer_trace.json")] if p.exists()],
                   "FINISHED" if rc == 0 else "FAILED")
        return rc
    if a.downstream_step == "selection":
        # The selection of the specialist on the P0 meters only (point 43); with --protocol P1 the table alongside
        # (proposed_selection_P1_alongside.json), reported and never used to choose
        dm = sorted(p for p in (V / "meter").iterdir() if p.is_dir() and ".attempt_" not in p.name
                    and (p.name.endswith(sfx) if sfx else "__P" not in p.name))
        out = V / "selection" / ("proposed_selection.json" if pr == "P0" else f"proposed_selection_{pr}_alongside.json")
        move_attempt(out)
        move_attempt(out.with_name(out.name + ".sha256"))     # Redoing the selection must not stop here
        out.parent.mkdir(parents=True, exist_ok=True)
        cmd = [PY, "-m", "ros2_anomaly.orchestration.launch.selection",
               "--per-run"] + [str(d / "launch_meter_per_run.csv") for d in dm] + \
              ["--per-judgement"] + [str(d / "launch_meter_per_judgement.csv") for d in dm] + \
              ["--meter-inputs"] + [str(d / "input_launch_meter.json") for d in dm] + \
              ["--assignment", assignment, "--out", str(out)] + (["--protocol", pr] if pr != "P0" else [])
        if in_test_mode():
            cmd += ["--test-mode"] + (os.environ.get("LAUNCH_SELECTION_TEST_MODE", "").split() or [])
        print(" ".join(cmd), flush=True)
        rc = subprocess.call(cmd, cwd=ORCHESTRATOR_DIR)
        mlflow_run("launch/downstream", f"selection{sfx}", dict(plan_sha256=plan["sha256"], dataset=[d.name for d in dm],
                   command=" ".join(cmd), protocol=pr), dict(rc=rc, protocol=pr,
                   fixed="no: the selection is fixed by hand (perimeter registry --fix-selection)" if pr == "P0" else "no: P1 alongside, it does not choose"),
                   [out], "FINISHED" if rc == 0 else "FAILED")
        return rc


# ------------------------------------------------------------------ state
def show_status(a):
    U = Path(a.output)
    pa = U / "plans" / "active_plan.txt"
    if not pa.exists():
        print(f"no plan in {U}")
        return 1
    plan = json.loads(Path(pa.read_text().strip()).read_text())
    sha = plan["sha256"]
    es = {}
    for r in read_outcomes(U):
        if r.get("plan_sha256") == sha:
            es[r["id"]] = r
    ic = U / "state" / "in_progress.json"
    live, alive = {}, False
    if ic.exists():
        d = json.loads(ic.read_text())
        try:
            os.kill(d["pid"], 0)
            alive = True
        except (ProcessLookupError, PermissionError):
            alive = False
        if alive:
            live = {x["id"]: x for x in d["in_progress"]}
    print(f"plan {sha[:12]} ({plan['n_cells']} cells), executor {'ALIVE' if alive else 'stopped'}, output {U}")
    if (U / "state" / "STOP_DISK.txt").exists():
        print("DISK STOP: " + (U / "state" / "STOP_DISK.txt").read_text().strip())
    tab, rest, dur = {}, {}, {}
    for c in plan["cells"]:
        k = (f"{c['family']}/{c['phase']}", c["dataset"])
        t = tab.setdefault(k, {"FINISHED": 0, "in_progress": 0, "FAILED": 0, "expected": 0})
        r = es.get(c["id"])
        s = "in_progress" if c["id"] in live else (r["outcome"] if r and r["outcome"] in ("FINISHED", "FAILED") else
                                                "FAILED" if r and r["outcome"] == "INTERRUPTED" else "expected")
        t[s] += 1
        if r and r["outcome"] == "FINISHED":
            dur.setdefault(estimate_key(c), []).append(r["duration_s"])
        if s in ("expected", "in_progress"):
            rest.setdefault(c["resource"], []).append(c)
    print(f"{'family/phase':24s}{'dataset':>11s}{'done':>7s}{'running':>9s}{'failed':>8s}{'waiting':>8s}")
    for (k, ds), t in sorted(tab.items()):
        print(f"{k:24s}{ds:>11s}{t['FINISHED']:>7d}{t['in_progress']:>9d}{t['FAILED']:>8d}{t['expected']:>8d}")
    mean = {k: sum(v) / len(v) for k, v in dur.items()}
    par = {"gpu0": a.network_a_max, "gpu": a.gpu1_max + max(0, a.gpu0_max - a.network_a_max),
           "cpu": max(1, ((os.cpu_count() or 32) - a.reserve) // 4)}
    eta = max([sum(mean.get(estimate_key(c), ESTIMATE_S.get(estimate_key(c), 300)) for c in v) / par[r]
               for r, v in rest.items()] or [0])
    print(f"rough ETA: {eta / 3600:.1f} hours (measured durations where there are some, estimates of the trial otherwise)")
    try:
        print(subprocess.run(["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used,memory.total",
                              "--format=csv,noheader"], capture_output=True, text=True, timeout=20).stdout.strip())
    except Exception as e:
        print(f"nvidia-smi: {e}")
    for i, x in sorted(live.items()):
        print(f"  running {x['da_s']:>6d}s gpu={x['gpu']} {i}")
    failed = [r for r in es.values() if r["outcome"] in ("FAILED", "INTERRUPTED")]
    for r in failed[:20]:
        print(f"  {r['outcome']} {r['id']} rc={r['rc']} {r.get('reason', '')[:80]} log {r.get('log')}")
    v = Path(config.MLFLOW_VENV_DIR, "bin/mlflow")
    freg = U / "state" / "THINNED.jsonl"
    if freg.is_file():                  # The refusals are seen here, not only in the registry
        from ros2_anomaly.orchestration.launch import thinning      # noqa: PLC0415
        rr = thinning.read_registry(freg)
        refusals = [r for r in rr if r.get("type") == "refusal"]
        print(f"thinned: {sum(r.get('type') == 'done' for r in rr)} files, {len(refusals)} refusals, "
              f"{sum(r.get('type') == 'vanished' for r in rr)} vanished")
        for r in refusals[-5:]:
            print(f"  refusal {r.get('dataset') or r.get('file')} {r.get('protocol', '')}: {str(r.get('reasons'))[:120]}")
    print(f"MLflow: {uri()} (from the laptop: ssh -N -L 5000:127.0.0.1:{uri().rsplit(':', 1)[-1]} <user>@<analysis server>)")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description="The single launch: preliminary checks, plan, executor, downstream steps "
                                             "and state.")
    ap.add_argument("--output", dest="output", default=os.environ.get("LAUNCH_OUTPUT") or str(REAL_OUTPUT),
                    help="output folder of the launch")
    ap.add_argument("--test-mode", dest="test_mode", action="store_true",
                    help="trial on copies (with PERIMETER_TEST_MODE=1 and the copies of the registries)")
    ap.add_argument("--only", dest="only", default="", help="families, also family:tiago+simulation")
    ap.add_argument("--dataset", default=",".join(DATASETS))
    ap.add_argument("--repetitions", dest="repeats", default="0,1,2,3")
    ap.add_argument("--max-cells", type=int, default=0, dest="max_cells", help="at most this many cells per family, "
                    "phase and protocol (trials)")
    ap.add_argument("--without-downstream", action="store_true", dest="no_downstream", help="no downstream cells")
    ap.add_argument("--gpu0-max", type=int, default=12, dest="gpu0_max")
    ap.add_argument("--gpu1-max", type=int, default=8, dest="gpu1_max")
    ap.add_argument("--network-a-max", type=int, default=10, dest="network_a_max")
    ap.add_argument("--network-b-gpu0", type=int, default=2, dest="network_b_gpu0")
    ap.add_argument("--network-b-gpu1", type=int, default=6, dest="network_b_gpu1")
    ap.add_argument("--reserve", type=int, default=6, dest="reserve", help="cores left free")
    ap.add_argument("--poll-interval-s", type=float, default=5.0, dest="poll_interval_s", help="seconds between two rounds of the executor")
    ap.add_argument("--dry", action="store_true", dest="dry", help="run: prints the active plan and the table of the "
                    "few shot lanes, starts nothing")
    ap.add_argument("cmd", choices=("check", "plan", "run", "downstream", "state", "wave", "gate", "thin"))
    ap.add_argument("--wave", dest="wave", help="cmd wave: the wave of the orchestrator to verify (under WAVES_ROOT)")
    ap.add_argument("downstream_step", nargs="?", choices=("meter", "metrics", "selection", "transfer",
                                                             "transfer_trace"))
    ap.add_argument("--ds")
    ap.add_argument("--protocols", dest="protocols", default=",".join(LAUNCH_PROTOCOLS),
                    help="plan: the protocols of the cells (point 43: P0 and P1)")
    ap.add_argument("--protocol", dest="protocol", default="P0", choices=LAUNCH_PROTOCOLS,
                    help="downstream: the protocol of the step")
    a = ap.parse_args(argv)
    a.protocols = [p for p in a.protocols.split(",") if p]
    if not a.protocols or any(p not in LAUNCH_PROTOCOLS for p in a.protocols):
        raise SystemExit(f"--protocols {a.protocols}: allowed {LAUNCH_PROTOCOLS}")
    a.datasets = [d for d in a.dataset.split(",") if d]
    a.repeats = [int(x) for x in a.repeats.split(",") if x != ""]
    a.families, a.dataset_of = [], {}
    for x in (a.only.split(",") if a.only else ALL_FAMILIES):
        f, _, dd = x.partition(":")
        if f not in ALL_FAMILIES:
            raise SystemExit(f"unknown family {f}; known: {ALL_FAMILIES}")
        a.families.append(f)
        if dd:
            a.dataset_of[f] = dd.split("+")
    if a.cmd == "check":
        ok, summ = [], []
        pb = check(a, ok, summ)
        for p in ok:
            print(f"PASSED: {p}")
        for p in summ:
            print(f"PERIMETER: {p}")
        for p in pb:
            print(f"REFUSED: {p}")
        print("PRELIMINARY CHECKS: " + ("all passed" if not pb else f"{len(pb)} problems, the launch does not start"))
        return 0 if not pb else 2
    if a.cmd == "plan":
        doc, f = write_plan(a)
        rid, err = mlflow_run("launch/plan", f"plan_{doc['sha256'][:12]}", dict(plan_sha256=doc["sha256"],
                              n_cells=doc["n_cells"], datasets=doc["datasets"], families=doc["families"],
                              repetitions=doc["repetitions"], code_fingerprint=doc["code_fingerprint"],
                              registry_sha256=doc["registry_sha256"], assignment_sha256=doc["assignment_sha256"],
                              test_mode=doc["test_mode"]), dict(plan_sha256=doc["sha256"], file=str(f)), [f], "FINISHED")
        if not mlflow_on():
            print("MLFLOW plan: off")
            return 0
        print(f"MLFLOW plan: run {rid}" if rid else f"MLFLOW plan: ERROR {err}")
        return 0 if rid else 2
    if a.cmd == "run":
        if a.dry:
            U = Path(a.output)
            print_plan(json.loads(Path((U / "plans" / "active_plan.txt").read_text().strip()).read_text()))
            return 0
        return execute(a)
    if a.cmd == "downstream":
        return downstream(a)
    if a.cmd == "wave":
        return wave_outcome(a)
    if a.cmd == "gate":
        return gate(a)
    if a.cmd == "thin":                # Started by the executor, under the threshold
        from ros2_anomaly.orchestration.launch import thinning      # noqa: PLC0415
        U = Path(a.output)
        print(now(), json.dumps(thinning.thinning_pass(U, Path((U / "plans" / "active_plan.txt").read_text().strip()),
                                                       LP=sys.modules[__name__]), default=str), flush=True)
        return 0
    return show_status(a)


if __name__ == "__main__":
    sys.exit(main())
