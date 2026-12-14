"""The names of the detectors in the tables of the paper, keyed by the model name of the code.

Model is the published method the detector builds on, Config what sets it apart (our variant or its configuration); the
model name of the code stays in the data files of the tables (column model_id) to find the detector in this package.
Group orders the table of all the detectors; role is candidate, check, floor or null; name_free marks the lane that
reads no node names; judged_on_slow_drift marks the detectors judged on the Slow Drift; fit says what the detector is
fitted on (run: the reference of the run; boots: the development boots; labels: the labelled training runs; none).
"""

GROUPS = {"A": "Statistics on series", "B": "Statistics on a node or on the window", "C": "Peer comparison",
          "D": "Slow change and machine totals", "E": "Segment models", "F": "Networks fitted across runs", "G": "Supervised",
          "H": "Name-free lane", "Z": "Rows that read no measurement or learn nothing"}

# model name of the code: (Model, Config, group, role, name_free, judged_on_slow_drift, fit)
DETECTORS = {
    'learned_column_pairs': ('Learned column pairs', 'recent-past residual, tail evidence', None, 'candidate', False, False, 'boots'),
    'topic_graph_relations': ('Topic-graph relations', 'flow and in-node pairs, moving level', None, 'candidate', False, False, 'boots'),
    'adaptive_window': ('Adaptive window', 'mean-shift test over cuts; departs from ADWIN', 'A', 'candidate', False, True, 'run'),
    'autoregressive_segment_residual': ('Autoregressive model', 'residual of the last row of the segment', 'E', 'floor', False, True, 'boots'),
    'blind_decider': ('Blind decider', 'positional oracle at one threshold', 'Z', 'control', False, True, 'labels'),
    'causal_cnn_learned_cusum_max': ('Causal CNN', 'learned CUSUM, synthetic faults; max node', 'F', 'candidate', False, True, 'boots'),
    'causal_cnn_learned_cusum_top5': ('Causal CNN', 'learned CUSUM, synthetic faults; top-5 nodes', 'F', 'candidate', False, True, 'boots'),
    'causal_cnn_learned_cusum_untrained_max': ('Causal CNN', 'learned CUSUM, synthetic faults; untrained; max node', 'F', 'control', False, True, 'boots'),
    'causal_cnn_learned_cusum_untrained_top5': ('Causal CNN', 'learned CUSUM, synthetic faults; untrained; top-5 nodes', 'F', 'control', False, True, 'boots'),
    'chan_mixture_max_p0_005': ('Chan mixture', 'max node, p0 = 0.05', 'A', 'candidate', False, True, 'run'),
    'chan_mixture_max_p0_005_memory_scale1': ('Chan mixture', 'max node, p0 = 0.05, memory at scale 1', 'A', 'candidate', False, True, 'run'),
    'chan_mixture_max_p0_inv_sqrt_d': ('Chan mixture', 'max node, p0 = 1/sqrt(d)', 'A', 'candidate', False, True, 'run'),
    'chan_mixture_max_p0_inv_sqrt_d_memory_scale1': ('Chan mixture', 'max node, p0 = 1/sqrt(d), memory at scale 1', 'A', 'candidate', False, True, 'run'),
    'chan_mixture_top3_p0_005': ('Chan mixture', 'top-3 nodes, p0 = 0.05', 'A', 'candidate', False, True, 'run'),
    'chan_mixture_top3_p0_005_memory_scale1': ('Chan mixture', 'top-3 nodes, p0 = 0.05, memory at scale 1', 'A', 'candidate', False, True, 'run'),
    'chan_mixture_top3_p0_inv_sqrt_d': ('Chan mixture', 'top-3 nodes, p0 = 1/sqrt(d)', 'A', 'candidate', False, True, 'run'),
    'chan_mixture_top3_p0_inv_sqrt_d_memory_scale1': ('Chan mixture', 'top-3 nodes, p0 = 1/sqrt(d), memory at scale 1', 'A', 'candidate', False, True, 'run'),
    'clock': ('Clock', 'index of the window', 'Z', 'control', False, True, '--'),
    'cusum_excess_slope_cpu': ('CUSUM', 'excess slope, CPU', 'D', 'candidate', False, True, 'boots'),
    'cusum_excess_slope_cpu_grid': ('CUSUM', 'excess slope, CPU, grid rule', 'D', 'candidate', False, True, 'boots'),
    'cusum_excess_slope_cpu_memory': ('CUSUM', 'excess slope, CPU and memory', 'D', 'candidate', False, True, 'boots'),
    'cusum_excess_slope_cpu_memory_grid': ('CUSUM', 'excess slope, CPU and memory, grid rule', 'D', 'candidate', False, True, 'boots'),
    'cusum_strong_pair_residual': ('CUSUM', 'variance of the residual of strong pairs', 'B', 'candidate', False, True, 'run'),
    'deep_svdd_node_max': ('Deep SVDD', 'per node; max node', 'F', 'candidate', False, True, 'boots'),
    'deep_svdd_node_top5': ('Deep SVDD', 'per node; top-5 nodes', 'F', 'candidate', False, True, 'boots'),
    'deep_svdd_node_untrained_max': ('Deep SVDD', 'per node; untrained; max node', 'F', 'control', False, True, 'boots'),
    'deep_svdd_node_untrained_top5': ('Deep SVDD', 'per node; untrained; top-5 nodes', 'F', 'control', False, True, 'boots'),
    'deep_svdd_segments': ('Deep SVDD', 'on segments', 'E', 'candidate', False, True, 'boots'),
    'dense_autoencoder': ('Autoencoder', 'dense, fitted on the reference of the run', 'B', 'candidate', False, True, 'run'),
    'ecod_simplified': ('ECOD', 'simplified, per column', 'B', 'control', False, True, 'run'),
    'ewma_excess_slope_cpu': ('EWMA', 'excess slope, CPU', 'D', 'candidate', False, True, 'boots'),
    'ewma_excess_slope_cpu_grid': ('EWMA', 'excess slope, CPU, grid rule', 'D', 'candidate', False, True, 'boots'),
    'ewma_excess_slope_cpu_memory': ('EWMA', 'excess slope, CPU and memory', 'D', 'candidate', False, True, 'boots'),
    'ewma_excess_slope_cpu_memory_grid': ('EWMA', 'excess slope, CPU and memory, grid rule', 'D', 'candidate', False, True, 'boots'),
    'glr_ramp_cpu': ('GLR, ramp', 'excess slope, CPU', 'D', 'candidate', False, True, 'boots'),
    'glr_ramp_cpu_grid': ('GLR, ramp', 'excess slope, CPU, grid rule', 'D', 'candidate', False, True, 'boots'),
    'glr_ramp_cpu_memory': ('GLR, ramp', 'excess slope, CPU and memory', 'D', 'candidate', False, True, 'boots'),
    'glr_ramp_cpu_memory_grid': ('GLR, ramp', 'excess slope, CPU and memory, grid rule', 'D', 'candidate', False, True, 'boots'),
    'gradient_boosted_trees': ('Gradient-boosted trees', 'supervised, rows of (node, window)', 'G', 'candidate', False, True, 'labels'),
    'gru_forecaster': ('GRU forecaster', 'tail of the segment', 'E', 'candidate', False, True, 'boots'),
    'isolation_forest_segment_mean_sd': ('Isolation Forest', 'segment mean and s.d.', 'E', 'candidate', False, True, 'boots'),
    'isolation_forest_segment_mean_sd_slopes': ('Isolation Forest', 'segment mean, s.d. and slopes', 'E', 'candidate', False, True, 'boots'),
    'ks_test_last_18': ('KS test', 'last 18 windows against the reference', 'A', 'candidate', False, True, 'run'),
    'ks_test_last_60': ('KS test', 'last 60 windows against the reference', 'A', 'candidate', False, True, 'run'),
    'loda': ('LODA', '', 'B', 'candidate', False, True, 'run'),
    'lstm_autoencoder': ('LSTM autoencoder', 'predicts the tail of the segment', 'E', 'candidate', False, True, 'boots'),
    'mahalanobis_flattened_segment': ('Mahalanobis distance', 'flattened segment, Ledoit-Wolf', 'E', 'candidate', False, True, 'boots'),
    'mahalanobis_node_ledoit_wolf': ('Mahalanobis distance', 'per node, Ledoit-Wolf', 'B', 'candidate', False, True, 'run'),
    'mahalanobis_node_plain': ('Mahalanobis distance', 'per node, plain', 'B', 'floor', False, True, 'run'),
    'mahalanobis_node_pooled_shape': ('Mahalanobis distance', 'per node, shape pooled over training runs', 'B', 'candidate', False, True, 'boots'),
    'masked_net_hidden_family_max': ('Masked reconstruction net', 'one metric family hidden, recent history; max node', 'F', 'candidate', False, True, 'boots'),
    'masked_net_hidden_family_top5': ('Masked reconstruction net', 'one metric family hidden, recent history; top-5 nodes', 'F', 'candidate', False, True, 'boots'),
    'masked_net_hidden_family_untrained_max': ('Masked reconstruction net', 'one metric family hidden, recent history; untrained; max node', 'F', 'control', False, True, 'boots'),
    'masked_net_hidden_family_untrained_top5': ('Masked reconstruction net', 'one metric family hidden, recent history; untrained; top-5 nodes', 'F', 'control', False, True, 'boots'),
    'masked_net_reference_conditioned_max': ('Masked reconstruction net', 'conditioned on a summary of the reference; max node', 'F', 'candidate', False, True, 'boots'),
    'masked_net_reference_conditioned_top5': ('Masked reconstruction net', 'conditioned on a summary of the reference; top-5 nodes', 'F', 'candidate', False, True, 'boots'),
    'masked_net_reference_conditioned_untrained_max': ('Masked reconstruction net', 'conditioned on a summary of the reference; untrained; max node', 'F', 'control', False, True, 'boots'),
    'masked_net_reference_conditioned_untrained_top5': ('Masked reconstruction net', 'conditioned on a summary of the reference; untrained; top-5 nodes', 'F', 'control', False, True, 'boots'),
    'masked_net_relational_max': ('Masked reconstruction net', 'instantaneous, from the other families; max node', 'F', 'candidate', False, True, 'boots'),
    'masked_net_relational_top5': ('Masked reconstruction net', 'instantaneous, from the other families; top-5 nodes', 'F', 'candidate', False, True, 'boots'),
    'masked_net_relational_untrained_max': ('Masked reconstruction net', 'instantaneous, from the other families; untrained; max node', 'F', 'control', False, True, 'boots'),
    'masked_net_relational_untrained_top5': ('Masked reconstruction net', 'instantaneous, from the other families; untrained; top-5 nodes', 'F', 'control', False, True, 'boots'),
    'median_mad_band': ('Median/MAD band', 'per series', 'A', 'candidate', False, True, 'run'),
    'median_mad_band_k_series': ('Median/MAD band', 'k series out of band', 'A', 'candidate', False, True, 'run'),
    'name_free_contrastive_network': ('Contrastive network', '', 'H', 'candidate', True, True, 'labels'),
    'name_free_isolation_forest': ('Isolation Forest', 'name-free rows', 'H', 'candidate', True, True, 'run'),
    'name_free_lof': ('LOF', 'name-free rows', 'H', 'candidate', True, True, 'run'),
    'name_free_mahalanobis': ('Mahalanobis distance', 'name-free rows, all nodes together', 'H', 'candidate', True, True, 'run'),
    'name_free_masked_autoencoder_affine_map': ('Masked autoencoder', 'frozen, affine input map per node and column', 'H', 'candidate', True, True, 'boots'),
    'name_free_masked_autoencoder_rescaled': ('Masked autoencoder', 'frozen, scale per node from the reference', 'H', 'candidate', True, True, 'boots'),
    'name_free_masked_autoencoder_shared': ('Masked autoencoder', 'one network shared by all nodes', 'H', 'candidate', True, True, 'boots'),
    'name_free_masked_autoencoder_two_phase': ('Masked autoencoder', 'two-phase scheme in its latent space', 'H', 'candidate', True, True, 'labels'),
    'name_free_null': ('Null score', 'name-free lane', 'Z', 'null', True, True, '--'),
    'name_free_one_class_svm': ('One-class SVM', 'name-free rows', 'H', 'candidate', True, True, 'run'),
    'name_free_pca': ('PCA', 'name-free rows', 'H', 'candidate', True, True, 'run'),
    'name_free_prototype_distance': ('Prototype distance', 'normal prototype of the run only', 'H', 'floor', True, True, 'run'),
    'name_free_prototypical_network': ('Prototypical network', 'clean prototype from the reference of the run', 'H', 'candidate', True, True, 'labels'),
    'name_free_quantile_depth_max': ('Empirical quantile depth', 'per cell of a node, max', 'H', 'candidate', True, True, 'run'),
    'name_free_quantile_depth_share_outside': ('Empirical quantile depth', 'share of cells outside the reference range', 'H', 'candidate', True, True, 'run'),
    'name_free_random': ('Random score', 'name-free lane', 'Z', 'null', True, True, '--'),
    'name_free_robust_zscore': ('Robust z-score', 'name-free rows, largest deviation', 'H', 'control', True, True, 'run'),
    'name_free_siamese_network': ('Siamese network', 'triplet margin', 'H', 'candidate', True, True, 'labels'),
    'name_free_siamese_without_target_rows': ('Siamese, contrastive network', 'without target rows', 'H', 'control', True, True, 'labels'),
    'name_free_two_phase_prototypes': ('Two-phase prototypes', 'normal and anomalous prototype', 'H', 'candidate', True, True, 'labels'),
    'name_free_two_phase_prototypes_contrastive_weights': ('Two-phase prototypes', 'column weights, contrastive', 'H', 'candidate', True, True, 'labels'),
    'name_free_two_phase_prototypes_hard_negatives': ('Two-phase prototypes', 'with hard-negative mining', 'H', 'candidate', True, True, 'labels'),
    'name_free_two_phase_prototypes_triplet_weights': ('Two-phase prototypes', 'column weights learned on triplets', 'H', 'candidate', True, True, 'labels'),
    'name_free_two_phase_prototypes_without_target_rows': ('Two-phase prototypes', 'hard negatives, without target rows', 'H', 'control', True, True, 'labels'),
    'pca_flattened_segment': ('PCA', 'flattened segment', 'E', 'candidate', False, True, 'boots'),
    'pca_node_two_stage': ('PCA', 'per node, two-stage fusion', 'B', 'candidate', False, True, 'run'),
    'pca_whole_window': ('PCA', 'whole-window vector, SPE and Hotelling T2', 'B', 'candidate', False, True, 'run'),
    'peaks_over_threshold_interval_rule': ('Peaks over threshold', 'interval-rule fallback; departs from SPOT', 'A', 'candidate', False, True, 'run'),
    'peer_median_difference_narrow': ('Peer comparison', 'series minus peer median, narrow', 'C', 'candidate', False, True, 'run'),
    'peer_median_difference_wide': ('Peer comparison', 'series minus peer median, wide', 'C', 'candidate', False, True, 'run'),
    'peer_median_shrunk_regression_narrow': ('Peer comparison', 'shrunk regression on peer median, narrow', 'C', 'candidate', False, True, 'run'),
    'peer_rank_w180': ('Peer comparison', 'rank among peers, window 180', 'C', 'candidate', False, True, 'run'),
    'peer_rank_w30': ('Peer comparison', 'rank among peers, window 30', 'C', 'candidate', False, True, 'run'),
    'peer_rank_w90': ('Peer comparison', 'rank among peers, window 90', 'C', 'candidate', False, True, 'run'),
    'peer_rank_w90_wide': ('Peer comparison', 'rank among peers, window 90, wide', 'C', 'candidate', False, True, 'run'),
    'peer_residual_rank_w90': ('Peer comparison', 'rank of the peer residual, window 90', 'C', 'candidate', False, True, 'run'),
    'positional_oracle': ('Positional oracle', 'fault positions of the training runs', 'Z', 'control', False, True, 'labels'),
    'quantile_exceedance_share_of_nodes': ('Quantile exceedance', 'share of nodes with p95 above its quantile', 'D', 'candidate', False, True, 'run'),
    'ridge_cost_on_work_max': ('Ridge regression', 'cost given work; max node', 'B', 'candidate', False, True, 'run'),
    'ridge_cost_on_work_top5': ('Ridge regression', 'cost given work; top-5 nodes', 'B', 'candidate', False, True, 'run'),
    'robust_zscore_machine_callback_work': ('Robust z-score', 'total callback work of the machine', 'D', 'candidate', False, True, 'run'),
    'robust_zscore_machine_margin': ('Robust z-score', 'machine CPU and free memory (margin)', 'D', 'candidate', False, True, 'run'),
    'robust_zscore_no_peers_narrow': ('Robust z-score', 'no peers, narrow column filter', 'C', 'candidate', False, True, 'run'),
    'robust_zscore_no_peers_wide': ('Robust z-score', 'no peers, wide column filter', 'C', 'candidate', False, True, 'run'),
    'robust_zscore_segment_mean_sd': ('Robust z-score', 'segment mean and s.d.', 'E', 'floor', False, True, 'boots'),
    'robust_zscore_segment_publication_sd': ('Robust z-score', 's.d. of publications in the segment', 'E', 'candidate', False, True, 'boots'),
    'robust_zscore_segment_slopes': ('Robust z-score', 'segment slopes', 'E', 'floor', False, True, 'boots'),
    'scan_statistic': ('Scan statistic', 'multi-stream, threshold per scale', 'A', 'candidate', False, True, 'run'),
    'scan_statistic_memory_scale1': ('Scan statistic', 'memory at scale 1 only', 'A', 'candidate', False, True, 'run'),
    'scan_statistic_no_clipping': ('Scan statistic', 'without clipping', 'A', 'candidate', False, True, 'run'),
    'scan_statistic_no_median_uncertainty': ('Scan statistic', 'without the median-uncertainty term', 'A', 'candidate', False, True, 'run'),
    'scan_statistic_no_threshold': ('Scan statistic', 'no threshold', 'A', 'candidate', False, True, 'run'),
    'scan_statistic_threshold_per_family': ('Scan statistic', 'threshold per family and scale', 'A', 'candidate', False, True, 'run'),
    'score_ensemble_masked_net_learned_cusum': ('Score ensemble', 'masked network and learned CUSUM', 'B', 'candidate', False, True, 'boots'),
    'score_ensemble_masked_net_learned_cusum_cost': ('Score ensemble', 'masked network, learned CUSUM, cost given work', 'B', 'candidate', False, True, 'boots'),
    'score_ensemble_mean_of_five_max': ('Score ensemble', 'mean of five simple scores per node; max node', 'B', 'candidate', False, True, 'run'),
    'score_ensemble_mean_of_five_top5': ('Score ensemble', 'mean of five simple scores per node; top-5 nodes', 'B', 'candidate', False, True, 'run'),
    'segment_null': ('Null score', 'segment lane', 'Z', 'null', False, True, '--'),
    'steadiness': ('Steadiness', 'expanding against rolling s.d.', 'Z', 'control', False, True, 'run'),
    'tcn_autoencoder': ('TCN autoencoder', 'segments, ensemble of five', 'E', 'candidate', False, True, 'boots'),
    'tcn_forecaster_node_max': ('TCN', 'one-step forecaster per node; max node', 'F', 'candidate', False, True, 'boots'),
    'tcn_forecaster_node_top5': ('TCN', 'one-step forecaster per node; top-5 nodes', 'F', 'candidate', False, True, 'boots'),
    'tcn_forecaster_node_untrained_max': ('TCN', 'one-step forecaster per node; untrained; max node', 'F', 'control', False, True, 'boots'),
    'tcn_forecaster_node_untrained_top5': ('TCN', 'one-step forecaster per node; untrained; top-5 nodes', 'F', 'control', False, True, 'boots'),
    'theil_sen_pair_residual': ('Theil-Sen regression', 'residual of seven column pairs per node', 'B', 'candidate', False, True, 'run'),
    'theil_sen_slope_cpu': ('Theil-Sen slope', '30 windows, CPU', 'D', 'candidate', False, True, 'run'),
    'theil_sen_slope_cpu_memory': ('Theil-Sen slope', '30 windows, CPU and memory', 'D', 'candidate', False, True, 'run'),
    'theil_sen_strong_pairs': ('Theil-Sen regression', 'strongly correlated pairs only', 'B', 'floor', False, True, 'run'),
    'theil_sen_strong_pairs_pooled': ('Theil-Sen regression', 'strong pairs pooled over training runs', 'B', 'candidate', False, True, 'boots'),
    'time_to_exhaustion': ('Time to exhaustion', 'Theil-Sen extrapolation, machine CPU and memory', 'D', 'candidate', False, True, 'run'),
    'transformer_encoder_masked_tail': ('Transformer encoder', 'masked reconstruction of the segment tail', 'E', 'candidate', False, True, 'boots'),
    'transformer_reference_context_max': ('Transformer', 'reference as context, synthetic faults; max node', 'F', 'candidate', False, True, 'boots'),
    'transformer_reference_context_top5': ('Transformer', 'reference as context, synthetic faults; top-5 nodes', 'F', 'candidate', False, True, 'boots'),
    'transformer_reference_context_untrained_max': ('Transformer', 'reference as context, synthetic faults; untrained; max node', 'F', 'control', False, True, 'boots'),
    'transformer_reference_context_untrained_top5': ('Transformer', 'reference as context, synthetic faults; untrained; top-5 nodes', 'F', 'control', False, True, 'boots'),
    'transformer_small_forecaster_max': ('Transformer', 'small, univariate probabilistic forecaster; max node', 'F', 'candidate', False, False, 'boots'),
    'transformer_small_forecaster_top5': ('Transformer', 'small, univariate probabilistic forecaster; top-5 nodes', 'F', 'candidate', False, False, 'boots'),
    'two_sample_contrast_segment_halves': ('Two-sample contrast', 'second half of the segment against the first', 'E', 'candidate', False, True, 'boots'),
    'usad': ('USAD', '', 'B', 'candidate', False, True, 'run'),
    'voting_ensemble': ('Voting ensemble', 'band, z-score, POT, adaptive window', 'A', 'candidate', False, True, 'run'),
    'windowed_mean_test_all_scales': ('Windowed mean test', 'scales 1, 6, 30, 60', 'A', 'candidate', False, True, 'run'),
    'windowed_mean_test_long_scales': ('Windowed mean test', 'scales 30, 60', 'A', 'candidate', False, True, 'run'),
    'xie_siegmund_mixture_p0_0001': ('Xie-Siegmund mixture', 'p0 = 0.001', 'A', 'candidate', False, True, 'run'),
    'xie_siegmund_mixture_p0_001': ('Xie-Siegmund mixture', 'p0 = 0.01', 'A', 'candidate', False, True, 'run'),
    'zero': ('Null score', 'constant zero', 'Z', 'null', False, True, '--'),
    'zscore': ('z-score', 'per series, count beyond k', 'A', 'floor', False, True, 'run'),
    'zscore_largest_column': ('z-score', 'largest over all columns', 'A', 'floor', False, True, 'run'),
}


def paper_name(model_id: str) -> tuple[str, str]:
    """(Model, Config) of a detector."""
    return DETECTORS[model_id][:2]


def group(model_id: str) -> str:
    """The group of the table of all the detectors; empty for the two models of the broken correlation fitted on the boots."""
    g = DETECTORS[model_id][2]
    return GROUPS[g] if g else ""


def role(model_id: str) -> str:
    return DETECTORS[model_id][3]


def name_free(model_id: str) -> bool:
    return DETECTORS[model_id][4]


def judged_on_slow_drift(model_id: str) -> bool:
    return DETECTORS[model_id][5]


def fitted_on(model_id: str) -> str:
    return DETECTORS[model_id][6]
