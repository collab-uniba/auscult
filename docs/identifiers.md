# Identifiers kept from the recordings

The prose of the repository is in English. Some identifiers are Italian words: they are names that the recorded data, the published deposit, the catalogues of the faults and of the background scenarios, the output schema of the collector and the registries of the launch carry, so the code keeps them as they ran. Changing one would mean that the code no longer reads the data it was run on. This page lists every one of them outside `analysis/frozen/`, with its English meaning, word by word, and where it appears; `analysis/frozen/` is the original code of the held-out runs, published as it ran, and it is Italian throughout.

The data deposit translates the names it exports, and its README gives its own names; where a name of this page has an English name in the deposit, the documentation of the collector or the pages of the analysis say which.

## The collector (`collector/`)

Names of output schema 2 and keys of `config.yaml`, written to disk by the collector and read back by the recorded sessions, the postprocess and the robot scripts. [The collector documentation](collector/DOCUMENTATION.md), section 11, gives the meaning of each one.

| identifier | meaning, word by word | where |
|---|---|---|
| `assente` | absent | `analysis/robot/run_block.sh`, `collector/src/ros2_collector/system_metrics.py` and 1 more |
| `assente_ponte` | absent bridge (creation session) | `collector/src/ros2_collector/postprocess.py` |
| `attesa_discovery_s` | wait discovery s | `collector/src/ros2_collector/graph_snapshot.py` |
| `attesa_grafo_s` | wait graph s | `collector/src/ros2_collector/config.py`, `collector/src/ros2_collector/publication_observer.py` and 1 more |
| `attribuzione` | attribution | `analysis/ros2_anomaly/compat.py`, `collector/src/ros2_collector/postprocess.py` and 2 more |
| `attribuzione_pid` | attribution pid | `collector/src/ros2_collector/session_info.py`, `collector/tests/test_hosted_nodes.py` |
| `attribuzione_via` | attribution via | `collector/src/ros2_collector/postprocess.py`, `collector/src/ros2_collector/session_info.py` |
| `clock_sorgente` | clock source | `collector/src/ros2_collector/graph_snapshot.py`, `collector/src/ros2_collector/publication_observer.py` and 3 more |
| `ospiti` | hosts: in the `discovery` section of `config.yaml`, the processes that host several nodes and the patterns of their nodes | `collector/src/ros2_collector/config.py`, `collector/src/ros2_collector/discovery.py` |
| `ospitati_ignoti` | unknown guests: patterns of helper processes that belong to no node | `collector/src/ros2_collector/config.py`, `collector/src/ros2_collector/discovery.py` |
| `riepilogo_ogni_cicli` | summary every N cycles of the discovery | `collector/src/ros2_collector/config.py`, `collector/src/ros2_collector/discovery.py` |
| `psutil_tutti_i_tracciati` | sample with psutil every traced process, not only those bound to a node name | `collector/config.yaml`, `collector/src/ros2_collector/config.py` |
| `psutil_extra_cgroup_solo_strumentati` | of the extra cgroup, keep only the processes that load the tracer (those that can emit tracepoints) | `collector/config.yaml`, `collector/src/ros2_collector/config.py` |
| `collisioni_fra_processi` | collisions between processes | `collector/src/ros2_collector/postprocess.py` |
| `cpu_freq_diagnostica_avvio` | cpu freq diagnostic start | `collector/src/ros2_collector/session_info.py` |
| `cpu_freq_fonte` | cpu freq source | `collector/config.yaml`, `collector/src/ros2_collector/config.py` and 2 more |
| `da_quando_ns` | from when ns | `analysis/tests/injection/test_real_node_degradation.py`, `collector/src/ros2_collector/postprocess.py` and 2 more |
| `finestre` | windows | `analysis/robot/cohabitation_sentinel.py`, `analysis/robot/degrading_node_cpp/validate_corr.py` and 4 more |
| `fino_a_quando_ns` | until a when ns | `analysis/ros2_anomaly/injection/real_node_degradation.py`, `analysis/tests/injection/test_real_node_degradation.py` and 3 more |
| `fonte` | source | `analysis/robot/run_block.sh`, `analysis/ros2_anomaly/injection/io_probe.py` and 5 more |
| `lapidi` | tombstones | `collector/src/ros2_collector/state.py`, `collector/tests/test_honesty.py` |
| `motivo` | reason | `analysis/robot/archive_block.sh`, `analysis/robot/cohabitation_sentinel.py` and 11 more |
| `nodi` | nodes | `analysis/robot/admission_gate.py`, `analysis/robot/cohabitation_sentinel.py` and 7 more |
| `nodi_bersaglio` | nodes target | `collector/src/ros2_collector/config.py`, `collector/src/ros2_collector/publication_observer.py` and 1 more |
| `nodi_con_pid_proprio` | nodes with pid own | `collector/src/ros2_collector/cli.py`, `collector/src/ros2_collector/discovery.py` and 2 more |
| `nodi_corretti` | corrected nodes | `analysis/robot/admission_gate.py`, `analysis/tests/robot/test_admission_gate.py` and 2 more |
| `nodi_dal_ponte` | nodes from the bridge (creation session) | `collector/src/ros2_collector/postprocess.py` |
| `nodi_ospitati_attribuiti` | hosted nodes attributed | `collector/src/ros2_collector/cli.py`, `collector/src/ros2_collector/discovery.py` and 1 more |
| `nodi_ospitati_ignoti` | hosted unknown nodes | `collector/src/ros2_collector/cli.py`, `collector/src/ros2_collector/discovery.py` and 1 more |
| `nodi_rinati` | reborn nodes | `collector/src/ros2_collector/postprocess.py` |
| `nodi_senza_spiegazione` | nodes without explanation | `collector/src/ros2_collector/cli.py`, `collector/src/ros2_collector/discovery.py` and 1 more |
| `nodo` | node | `analysis/configs/faults/simulation.yaml`, `analysis/configs/faults/tiago.yaml` and 19 more |
| `nodo_osservatore` | node observer | `collector/src/ros2_collector/publication_observer.py`, `collector/tests/test_publication_observer.py` |
| `onesta` | honesty | `analysis/robot/run_block.sh`, `analysis/robot/sim_session.sh` and 10 more |
| `pid_segnaposto_senza_nodo` | pid placeholder without node | `collector/src/ros2_collector/postprocess.py`, `collector/tests/test_placeholders.py` |
| `--ponte` | bridge (creation session) | `analysis/robot/run_block.sh`, `collector/src/ros2_collector/postprocess.py` |
| `ponte` | bridge (creation session) | `analysis/robot/admission_gate.py`, `analysis/robot/run_block.sh` and 2 more |
| `processi_tracciati_senza_nome` | traced processes without name | `collector/src/ros2_collector/discovery.py`, `collector/tests/test_placeholders.py` |
| `psutil_condiviso` | psutil shared | `analysis/robot/run_block.sh`, `collector/src/ros2_collector/window_flusher.py` |
| `psutil_condiviso_ponte` | psutil shared bridge (creation session) | `collector/src/ros2_collector/postprocess.py` |
| `psutil_diretto` | psutil direct | `collector/src/ros2_collector/window_flusher.py` |
| `psutil_diretto_ponte` | psutil direct bridge (creation session) | `collector/src/ros2_collector/postprocess.py` |
| `quando_ns` | when ns | `collector/src/ros2_collector/graph_snapshot.py`, `collector/src/ros2_collector/state.py` and 1 more |
| `righe` | rows | `analysis/robot/admission_gate.py`, `analysis/robot/run_creep_battery.sh` and 2 more |
| `righe_aggiunte_riempite` | added filled rows | `collector/src/ros2_collector/postprocess.py`, `collector/tests/test_placeholders.py` |
| `righe_da_correggere_schema<n>` | rows from to correct schema | `collector/src/ros2_collector/postprocess.py` |
| `righe_nominate_create` | rows nominate create | `collector/src/ros2_collector/postprocess.py`, `collector/tests/test_placeholders.py` |
| `righe_nominate_gia_piene` | rows nominate already filled | `collector/src/ros2_collector/postprocess.py`, `collector/tests/test_placeholders.py` |
| `righe_nominate_ricorrette` | rows nominate corrected again | `collector/src/ros2_collector/postprocess.py`, `collector/tests/test_placeholders.py` |
| `righe_nominate_riempite` | rows nominate filled | `collector/src/ros2_collector/postprocess.py`, `collector/tests/test_placeholders.py` |
| `righe_pid_corrette` | rows pid corrected | `collector/src/ros2_collector/postprocess.py`, `collector/tests/test_placeholders.py` |
| `righe_pid_non_riconosciuto` | rows pid non recognised | `collector/src/ros2_collector/postprocess.py` |
| `righe_pid_storico_corretto` | rows pid historical corrected | `collector/src/ros2_collector/postprocess.py` |
| `righe_ponte_stantio` | rows stale bridge (creation session) | `collector/src/ros2_collector/postprocess.py`, `collector/tests/test_placeholders.py` |
| `righe_prima_della_nascita` | rows before della birth | `collector/src/ros2_collector/postprocess.py` |
| `righe_psutil_copiate` | rows psutil copied | `collector/src/ros2_collector/postprocess.py`, `collector/tests/test_placeholders.py` |
| `righe_psutil_svuotate` | rows psutil emptied | `analysis/robot/admission_gate.py`, `analysis/tests/robot/test_admission_gate.py` and 2 more |
| `righe_segnaposto_con_traccia_tenute` | rows placeholder with kept trace | `collector/src/ros2_collector/postprocess.py`, `collector/tests/test_placeholders.py` |
| `righe_segnaposto_senza_nodo_tolte` | rows placeholder without removed node | `collector/src/ros2_collector/postprocess.py`, `collector/tests/test_placeholders.py` |
| `righe_segnaposto_senza_nome_alla_finestra` | rows placeholder without name at the window | `collector/src/ros2_collector/postprocess.py`, `collector/tests/test_placeholders.py` |
| `righe_segnaposto_sparse` | rows placeholder sparse | `collector/src/ros2_collector/postprocess.py`, `collector/tests/test_placeholders.py` |
| `secondi_parete` | seconds wall-clock | `collector/src/ros2_collector/publication_observer.py` |
| `segnaposto_processi_tracciati` | placeholder traced processes | `collector/src/ros2_collector/discovery.py`, `collector/tests/test_placeholders.py` |
| `segnaposto_spiegati_dal_ponte` | explained placeholder from the bridge (creation session) | `collector/src/ros2_collector/postprocess.py` |
| `senza_spiegazione` | without explanation | `collector/src/ros2_collector/cli.py`, `collector/src/ros2_collector/discovery.py` and 1 more |
| `sessione` | session | `analysis/robot/archive_session.sh`, `analysis/robot/run_session.sh` and 1 more |
| `sostituito_da` | replaced from | `collector/src/ros2_collector/state.py`, `collector/tests/test_placeholders.py` |
| `sottostringa` | substring | `analysis/ros2_anomaly/injection/real_node_degradation.py`, `collector/src/ros2_collector/discovery.py` and 3 more |
| `tetto_msg_per_finestra` | ceiling msg per window | `collector/src/ros2_collector/publication_observer.py` |
| `tetto_superato` | ceiling exceeded | `collector/src/ros2_collector/postprocess.py`, `collector/src/ros2_collector/publication_observer.py` and 1 more |
| `tipo` | type | `analysis/configs/robot/limits_tiago.yaml`, `analysis/robot/degrading_node_cpp/src/satura_regolatore.hpp` and 12 more |
| `topic_scartati_tetto_numero` | topic discarded ceiling number | `collector/src/ros2_collector/publication_observer.py` |
| `topic_scartati_tipo_non_importabile` | topic discarded type non importable | `collector/src/ros2_collector/publication_observer.py` |
| `ultima_finestra_vista` | last window vista | `collector/src/ros2_collector/state.py`, `collector/tests/test_honesty.py` |

## The configuration of the analysis (`analysis/configs/`)

Keys and values of the fault catalogues that the injectors and `robot/run_block.sh` read ([the keys of the catalogues](analysis/tables.md#the-keys-of-the-catalogues)), and keys of the model catalogue that the plan of the launch reads.

| identifier | meaning, word by word | where |
|---|---|---|
| `addestramento` | training | `analysis/configs/splits/screening_20261021.json` |
| `attesa` | wait | `analysis/configs/schema/public_names.tsv`, `analysis/robot/degrading_node_cpp/src/satura_ombra.cpp` and 6 more |
| `attesa_s` | wait s | `analysis/configs/faults/simulation.yaml`, `analysis/configs/faults/tiago.yaml` and 11 more |
| `attivo` | active | `analysis/configs/faults/simulation.yaml`, `analysis/configs/faults/tiago.yaml` and 3 more |
| `braccio` | arm | `analysis/configs/faults/simulation.yaml`, `analysis/configs/faults/tiago.yaml` and 9 more |
| `ciclo_attesa_stato_s` | cycle wait state s | `analysis/configs/faults/simulation.yaml`, `analysis/configs/faults/tiago.yaml` and 3 more |
| `ciclo_attesa_testimone_s` | cycle wait witness s | `analysis/configs/faults/simulation.yaml`, `analysis/configs/faults/tiago.yaml` and 3 more |
| `ciclo_di_vita` | cycle of life | `analysis/configs/faults/simulation.yaml`, `analysis/configs/faults/tiago.yaml` and 2 more |
| `ciclo_di_vita_disattivato` | cycle of deactivated life | `analysis/configs/faults/simulation.yaml`, `analysis/configs/faults/tiago.yaml` and 3 more |
| `ciclo_finestra_topic_s` | cycle window topic s | `analysis/configs/faults/simulation.yaml`, `analysis/configs/faults/tiago.yaml` and 3 more |
| `ciclo_silenzio_frac` | cycle silence frac | `analysis/configs/faults/simulation.yaml`, `analysis/configs/faults/tiago.yaml` and 3 more |
| `ciclo_timeout_s` | cycle timeout s | `analysis/configs/faults/simulation.yaml`, `analysis/configs/faults/tiago.yaml` and 3 more |
| `ciclo_topic` | cycle topic | `analysis/configs/faults/simulation.yaml`, `analysis/configs/faults/tiago.yaml` and 3 more |
| `congelamenti` | freezes | `analysis/configs/faults/simulation.yaml`, `analysis/configs/faults/tiago.yaml` and 4 more |
| `congelamento_nodo_vero` | freeze real node | `analysis/configs/faults/simulation.yaml`, `analysis/configs/faults/tiago.yaml` and 9 more |
| `controller_attesi` | controller expected | `analysis/configs/faults/tiago.yaml`, `analysis/robot/run_block.sh` |
| `controller_vietati` | controller forbidden | `analysis/configs/faults/tiago.yaml`, `analysis/configs/robot/limits_tiago.yaml` and 1 more |
| `corr_link_nodo_vero` | corr link real node | `analysis/configs/faults/simulation.yaml`, `analysis/configs/faults/tiago.yaml` and 7 more |
| `cost_of_variant_raccomandata` | cost of variant recommended | `analysis/configs/models/catalogue.yaml` |
| `cpu_gradino_nodo_vero` | cpu step real node | `analysis/configs/faults/simulation.yaml`, `analysis/configs/faults/tiago.yaml` and 8 more |
| `cpu_impulso_nodo_vero` | cpu impulse real node | `analysis/configs/faults/simulation.yaml`, `analysis/configs/faults/tiago.yaml` and 11 more |
| `creep_nodo_vero` | creep real node | `analysis/configs/faults/simulation.yaml`, `analysis/configs/faults/tiago.yaml` and 8 more |
| `declassamento_nodo_vero` | demotion real node | `analysis/configs/faults/simulation.yaml`, `analysis/configs/faults/tiago.yaml` and 2 more |
| `declassamento_priorita` | demotion priority | `analysis/configs/faults/simulation.yaml`, `analysis/configs/faults/tiago.yaml` and 5 more |
| `durata` | duration | `analysis/configs/schema/public_names.tsv`, `analysis/robot/degrading_node_cpp/src/degrading_node.cpp` and 7 more |
| `durata_s` | duration s | `analysis/configs/faults/simulation.yaml`, `analysis/configs/faults/tiago.yaml` and 9 more |
| `famiglia` | family | `analysis/configs/faults/simulation.yaml`, `analysis/configs/faults/tiago.yaml` and 8 more |
| `file_richiesto` | file requested | `analysis/configs/models/catalogue.yaml` |
| `finta` | fault-free (sham) | `analysis/configs/faults/simulation.yaml`, `analysis/configs/faults/tiago.yaml` and 9 more |
| `finta_nodo_vero` | fault-free (sham) real node | `analysis/configs/faults/simulation.yaml`, `analysis/configs/faults/tiago.yaml` and 7 more |
| `finta_pressione_memoria_nodo_vero` | fault-free (sham) pressure memory real node | `analysis/configs/faults/simulation.yaml`, `analysis/configs/faults/tiago.yaml` and 2 more |
| `folder_of_lavoro` | folder of work | `analysis/configs/models/catalogue.yaml` |
| `franco_nodo_vero` | franco real node | `analysis/configs/faults/simulation.yaml`, `analysis/configs/faults/tiago.yaml` and 8 more |
| `frazione_misura` | fraction measure | `analysis/configs/faults/simulation.yaml`, `analysis/configs/faults/tiago.yaml` and 6 more |
| `gemella_di` | twin of | `analysis/configs/faults/simulation.yaml`, `analysis/configs/faults/tiago.yaml` and 7 more |
| `intensita_fissa` | fixed intensity | `analysis/configs/faults/simulation.yaml`, `analysis/configs/faults/tiago.yaml` and 3 more |
| `intensita_iniziale` | initial intensity | `analysis/configs/faults/simulation.yaml`, `analysis/configs/faults/tiago.yaml` and 3 more |
| `intensita_massima` | maximum intensity | `analysis/configs/faults/simulation.yaml`, `analysis/configs/faults/tiago.yaml` and 3 more |
| `meccanismo` | mechanism | `analysis/configs/faults/simulation.yaml`, `analysis/configs/faults/tiago.yaml` and 13 more |
| `media_tetto_cpu_s` | mean ceiling cpu s | `analysis/configs/faults/simulation.yaml`, `analysis/configs/faults/tiago.yaml` and 4 more |
| `modo_predefinito` | mode default | `analysis/configs/faults/simulation.yaml`, `analysis/configs/faults/tiago.yaml` and 5 more |
| `nodi_del_pro_assenti` | nodes of the pro absent | `analysis/configs/faults/tiago.yaml` |
| `nodo_riserva` | node fallback | `analysis/configs/faults/simulation.yaml`, `analysis/configs/faults/tiago.yaml` and 2 more |
| `nodo_vero` | real node | `analysis/configs/faults/simulation.yaml`, `analysis/configs/faults/tiago.yaml` and 6 more |
| `passo_rampa_s` | step ramp s | `analysis/configs/faults/simulation.yaml`, `analysis/configs/faults/tiago.yaml` and 3 more |
| `pavimento_mem_mb` | floor mem mb | `analysis/configs/faults/simulation.yaml`, `analysis/configs/faults/tiago.yaml` and 6 more |
| `per_tipo` | per type | `analysis/configs/faults/simulation.yaml`, `analysis/configs/faults/tiago.yaml` and 1 more |
| `perdita_pct` | loss pct | `analysis/configs/faults/simulation.yaml`, `analysis/configs/faults/tiago.yaml` and 4 more |
| `porta_il_protocollo_nel_log` | carries the protocol in the log | `analysis/configs/faults/simulation.yaml`, `analysis/configs/faults/tiago.yaml` and 5 more |
| `portabilita` | portability | `analysis/configs/models/catalogue.yaml` |
| `pressione_memoria` | pressure memory | `analysis/configs/faults/simulation.yaml`, `analysis/configs/faults/tiago.yaml` and 4 more |
| `pressione_memoria_nodo_vero` | pressure memory real node | `analysis/configs/faults/simulation.yaml`, `analysis/configs/faults/tiago.yaml` and 3 more |
| `protocollo_posizione` | protocol position | `analysis/configs/faults/simulation.yaml`, `analysis/configs/faults/tiago.yaml` and 10 more |
| `rampa_per_minuto` | ramp per minute | `analysis/configs/faults/simulation.yaml`, `analysis/configs/faults/tiago.yaml` and 3 more |
| `ritardo_jitter_ms` | delay jitter ms | `analysis/configs/faults/simulation.yaml`, `analysis/configs/faults/tiago.yaml` and 4 more |
| `ritardo_messaggi` | delay messages | `analysis/configs/faults/simulation.yaml`, `analysis/configs/faults/tiago.yaml` and 5 more |
| `ritardo_ms` | delay ms | `analysis/configs/faults/simulation.yaml`, `analysis/configs/faults/tiago.yaml` and 3 more |
| `secondi_riferimento` | seconds reference | `analysis/configs/faults/simulation.yaml`, `analysis/configs/faults/tiago.yaml` and 7 more |
| `strozzatura_rete_nodo_vero` | throttling network real node | `analysis/configs/faults/simulation.yaml`, `analysis/configs/faults/tiago.yaml` and 4 more |
| `taxonomy_of_cosa_si_reload` | taxonomy of what si reload | `analysis/configs/models/catalogue.yaml` |
| `tenuta_s` | hold s | `analysis/configs/faults/simulation.yaml`, `analysis/configs/faults/tiago.yaml` and 5 more |
| `tetto_cpu` | ceiling cpu | `analysis/configs/faults/simulation.yaml`, `analysis/configs/faults/tiago.yaml` and 6 more |
| `tipo_anomalia_nel_log` | type anomaly in the log | `analysis/configs/faults/simulation.yaml`, `analysis/configs/faults/tiago.yaml` and 4 more |
| `vietati` | forbidden | `analysis/configs/robot/limits_tiago.yaml`, `analysis/tests/injection/test_real_node_degradation.py` |
| `vietato` | forbidden | `analysis/configs/robot/limits_tiago.yaml`, `analysis/robot/validate_scenario.py` |

## The recording harness (`analysis/robot/`, `analysis/ros2/`)

Environment variables and options of the session scripts, the names of the files and folders they write into every block, and the keys of their manifests. The variables of a recording are explained in [Recording a block](analysis/recording_a_block.md).

| identifier | meaning, word by word | where |
|---|---|---|
| `accensione` | power-on (session) | `analysis/robot/archive_block.sh`, `analysis/robot/run_block.sh` and 1 more |
| `accensioni` | power-ons (sessions) | `analysis/robot/archive_block.sh`, `analysis/ros2_anomaly/data/build_campaign_bench.py` |
| `allarmi` | alarms | `analysis/robot/archive_block.sh`, `analysis/robot/run_session.sh` |
| `alloca_blocco` | allocate block | `analysis/robot/degrading_node_cpp/src/satura_regolatore.hpp` |
| `anomalia` | anomaly | `analysis/robot/run_block.sh` |
| `arco` | edge | `analysis/robot/degrading_node_cpp/src/degrading_node.cpp` |
| `arresto_sicurezza` | stop safety | `analysis/robot/run_block.sh` |
| `--attesa-s` | wait s | `analysis/robot/degrading_node_cpp/src/satura_ombra.cpp`, `analysis/ros2_anomaly/injection/anomaly_injector.py` |
| `attesa_dentro_la_callback` | wait inside the callback | `analysis/robot/degrading_node_cpp/src/degrading_node.cpp` |
| `attesa_fonte` | wait source | `analysis/robot/run_block.sh`, `analysis/ros2_anomaly/injection/real_node_degradation.py` and 2 more |
| `atteso_ok` | expected ok | `analysis/robot/run_block.sh` |
| `auscult_ponte_blocco` | auscult bridge (creation session) block | `analysis/robot/run_block.sh` |
| `avvio` | start | `analysis/robot/archive_block.sh` |
| `bersaglio_nodo` | target node | `analysis/robot/run_block.sh`, `analysis/robot/verify_run.py` and 5 more |
| `blocchi` | blocks | `analysis/robot/archive_block.sh`, `analysis/robot/archive_session.sh` and 4 more |
| `blocchi_robot` | blocks robot | `analysis/robot/archive_block.sh` |
| `blocchi_sim` | blocks sim | `analysis/robot/sim_session.sh` |
| `BLOCCO` | block | `analysis/robot/block_sim.sh`, `analysis/robot/block_tiago.sh` and 3 more |
| `blocco` | block | `analysis/robot/archive_block.sh`, `analysis/robot/degrading_node_cpp/src/satura_ombra.cpp` and 2 more |
| `--blocco-mb` | block mb | `analysis/robot/degrading_node_cpp/src/satura_ombra.cpp` |
| `blocco<n>` | block | `analysis/robot/archive_block.sh`, `analysis/robot/block_tiago.sh` and 1 more |
| `BLOCCO_DIR` | block dir | `analysis/robot/archive_block.sh` |
| `blocco_mb` | block mb | `analysis/robot/degrading_node_cpp/src/degrading_node.cpp`, `analysis/robot/degrading_node_cpp/src/satura_ombra.cpp` and 1 more |
| `BLOCCO_TMP` | block tmp | `analysis/robot/prepare_container_tiago.sh` |
| `--braccio` | arm | `analysis/robot/run_block.sh`, `analysis/ros2_anomaly/injection/real_node_degradation.py` and 1 more |
| `BRIGLIA_MEMORIA` | bridle memory | `analysis/robot/run_block.sh` |
| `BRIGLIA_TETTO` | bridle ceiling | `analysis/robot/run_block.sh` |
| `campagna` | campaign | `analysis/robot/archive_block.sh`, `analysis/robot/block_tiago.sh` and 1 more |
| `campione` | sample | `analysis/robot/memory_bridle.py` |
| `--campione-ogni` | sample every | `analysis/robot/memory_bridle.py` |
| `campione_macchina` | sample machine | `analysis/robot/measure_machine_cost.sh`, `analysis/robot/paired_instrument_cost.sh` |
| `campione_ogni` | sample every | `analysis/robot/memory_bridle.py` |
| `campioni` | samples | `analysis/robot/cohabitation_sentinel.py`, `analysis/robot/motion_witness.py` |
| `canale` | channel | `analysis/robot/enable_tracing_in_container.sh`, `analysis/robot/run_block.sh` |
| `cartella` | folder | `analysis/robot/archive_block.sh`, `analysis/robot/archive_session.sh` |
| `--cb-slow-modo` | cb slow mode | `analysis/robot/degrading_node_cpp/src/degrading_node.cpp` |
| `cb_media_degrado_ms` | cb mean degradation ms | `analysis/robot/degrading_node_cpp/src/degrading_node.cpp` |
| `cb_slow_modo` | cb slow mode | `analysis/robot/degrading_node_cpp/src/degrading_node.cpp` |
| `CELLA_MIN` | cell min | `analysis/robot/instrument_cost.sh` |
| `CELLA_S` | cell s | `analysis/robot/instrument_cost.sh` |
| `CGROUP_ATTESI` | cgroup expected | `analysis/robot/admission_gate.py`, `analysis/tests/robot/test_admission_gate.py` |
| `ciclo` | cycle | `analysis/robot/degrading_node_cpp/src/degrading_node.cpp`, `analysis/robot/run_block.sh` |
| `--ciclo-attesa-stato-s` | cycle wait state s | `analysis/robot/run_block.sh`, `analysis/ros2_anomaly/injection/real_node_degradation.py` |
| `--ciclo-attesa-testimone-s` | cycle wait witness s | `analysis/robot/run_block.sh`, `analysis/ros2_anomaly/injection/real_node_degradation.py` |
| `--ciclo-finestra-topic-s` | cycle window topic s | `analysis/robot/run_block.sh`, `analysis/ros2_anomaly/injection/real_node_degradation.py` |
| `--ciclo-silenzio-frac` | cycle silence frac | `analysis/robot/run_block.sh`, `analysis/ros2_anomaly/injection/real_node_degradation.py` |
| `--ciclo-timeout-s` | cycle timeout s | `analysis/robot/run_block.sh`, `analysis/ros2_anomaly/injection/real_node_degradation.py` |
| `--ciclo-topic` | cycle topic | `analysis/robot/run_block.sh`, `analysis/ros2_anomaly/injection/real_node_degradation.py` |
| `coabitazione` | cohabitation | `analysis/robot/archive_block.sh`, `analysis/robot/run_block.sh` |
| `coda_rapporto_ricevuti_su_attesi` | coda ratio received over expected | `analysis/robot/degrading_node_cpp/src/degrading_node.cpp` |
| `collector_testimone_movimento` | collector witness motion | `analysis/robot/motion_witness.py`, `analysis/robot/run_block.sh` |
| `colonne_macchina_trovate` | columns found machine | `analysis/robot/cohabitation_sentinel.py`, `analysis/tests/robot/test_cohabitation_sentinel.py` |
| `CON_RIFERIMENTO` | with reference | `analysis/robot/sim_session.sh` |
| `conferma` | confirm | `analysis/robot/run_block.sh` |
| `--conferma-robot-fisico` | confirm robot physical | `analysis/robot/run_block.sh`, `analysis/ros2_anomaly/injection/real_node_degradation.py` and 1 more |
| `CONTAMINATA` | contaminated | `analysis/robot/admission_gate.py`, `analysis/robot/cohabitation_sentinel.py` and 3 more |
| `contaminata` | contaminated | `analysis/robot/cohabitation_sentinel.py`, `analysis/robot/run_block.sh` and 2 more |
| `contaminazione` | contamination | `analysis/robot/archive_block.sh`, `analysis/robot/cohabitation_sentinel.py` and 1 more |
| `controllo` | check | `analysis/robot/run_session.sh` |
| `cosa` | what | `analysis/robot/archive_session.sh` |
| `costo` | cost | `analysis/robot/degrading_node_cpp/src/degrading_node.cpp`, `analysis/robot/hri_inference_cpp/src/hri_inference_node.cpp` |
| `costo_strumento` | cost instrument | `analysis/robot/instrument_cost.sh` |
| `cpu_tetto` | cpu ceiling | `analysis/robot/degrading_node_cpp/src/satura_regolatore.hpp` |
| `criterio_solo_su_durata_del_degrado` | criterion solo over duration of the degradation | `analysis/robot/degrading_node_cpp/src/degrading_node.cpp` |
| `data_soglie` | date of the thresholds | `analysis/robot/cohabitation_sentinel.py`, `analysis/robot/motion_witness.py` |
| `--dati` | data | `analysis/robot/archive_session.sh` |
| `DATI` | data | `analysis/robot/archive_block.sh`, `analysis/robot/archive_session.sh` |
| `dati` | data | `analysis/robot/archive_block.sh`, `analysis/robot/archive_session.sh` |
| `degrado` | degradation | `analysis/robot/degrading_node_cpp/src/degrading_node.cpp`, `analysis/robot/degrading_node_cpp/validate_corr.py` and 7 more |
| `diario_fasi` | diary phases | `analysis/robot/archive_block.sh` |
| `dichiarato` | declared | `analysis/robot/degrading_node_cpp/src/degrading_node.cpp` |
| `DURATA` | duration | `analysis/robot/archive_session.sh` |
| `--durata-s` | duration s | `analysis/robot/motion_witness.py`, `analysis/robot/run_block.sh` and 5 more |
| `durata_degrado_s` | duration degradation s | `analysis/robot/run_block.sh`, `analysis/ros2_anomaly/injection/anomaly_injector.py` and 6 more |
| `durata_effettiva_s` | actual duration s | `analysis/robot/motion_witness.py` |
| `durata_rampa_s` | duration ramp s | `analysis/robot/degrading_node_cpp/src/degrading_node.cpp`, `analysis/robot/degrading_node_cpp/src/satura_ombra.cpp` and 1 more |
| `efficacia` | effectiveness | `analysis/robot/degrading_node_cpp/src/degrading_node.cpp`, `analysis/robot/degrading_node_cpp/src/satura_ombra.cpp` and 10 more |
| `errore` | error | `analysis/robot/memory_bridle.py`, `analysis/robot/motion_witness.py` and 2 more |
| `esito` | outcome | `analysis/robot/degrading_node_cpp/src/degrading_node.cpp`, `analysis/robot/degrading_node_cpp/src/satura_ombra.cpp` and 7 more |
| `esito_json` | outcome json | `analysis/robot/degrading_node_cpp/src/degrading_node.cpp`, `analysis/robot/degrading_node_cpp/src/satura_ombra.cpp` and 1 more |
| `fam_prima` | family before | `analysis/robot/run_block.sh` |
| `fase` | phase | `analysis/robot/measure_machine_cost.sh`, `analysis/robot/paired_instrument_cost.sh` |
| `fase_costo` | phase cost | `analysis/robot/measure_machine_cost.sh`, `analysis/robot/paired_instrument_cost.sh` |
| `fasi` | phases | `analysis/robot/run_session.sh`, `analysis/ros2_anomaly/injection/param_flood.py` |
| `fermo` | stopped | `analysis/robot/motion_witness.py`, `analysis/robot/run_block.sh` and 2 more |
| `finestra` | window | `analysis/robot/run_block.sh`, `analysis/robot/run_session.sh` |
| `finestra_ram_avail_min` | window ram avail min | `analysis/robot/cohabitation_sentinel.py` |
| `finestra_ram_pct_max` | window ram pct max | `analysis/robot/cohabitation_sentinel.py` |
| `finestra_rss_max` | window rss max | `analysis/robot/cohabitation_sentinel.py` |
| `finestra_s` | window s | `analysis/robot/run_block.sh`, `analysis/ros2_anomaly/injection/real_node_degradation.py` |
| `FINESTRE` | windows | `analysis/robot/archive_session.sh` |
| `finestre_anomale` | anomalous windows | `analysis/robot/run_creep_battery.sh` |
| `finestre_colpite` | hit windows | `analysis/robot/cohabitation_sentinel.py`, `analysis/tests/robot/test_cohabitation_sentinel.py` |
| `finestre_min_tratto` | windows min stretch | `analysis/robot/cohabitation_sentinel.py` |
| `--finta` | fault-free (sham) | `analysis/robot/run_block.sh`, `analysis/ros2_anomaly/injection/io_probe.py` and 4 more |
| `finta_ok` | fault-free (sham) ok | `analysis/robot/run_block.sh` |
| `fonte_attesa` | source wait | `analysis/robot/run_block.sh` |
| `--frazione-misura` | fraction measure | `analysis/robot/run_block.sh`, `analysis/ros2_anomaly/injection/harmless_prober.py` and 3 more |
| `GB_BLOCCO` | gb block | `analysis/robot/prepare_container_tiago.sh` |
| `gemella` | twin | `analysis/robot/run_block.sh` |
| `generato` | generated | `analysis/robot/run_block.sh` |
| `generato_il` | generated the | `analysis/robot/cohabitation_sentinel.py` |
| `GIUNTI_TESTIMONE` | joined witness | `analysis/robot/run_block.sh` |
| `gradino` | step | `analysis/robot/degrading_node_cpp/src/degrading_node.cpp`, `analysis/robot/instrument_cost.sh` and 3 more |
| `GT_MANCANTE` | gt missing | `analysis/robot/run_creep_battery.sh` |
| `GUARDIA_MEMORIA` | guard memory | `analysis/robot/run_block.sh` |
| `guardia_memoria` | guard memory | `analysis/robot/run_block.sh` |
| `GUARDIA_PILA` | guard stack | `analysis/robot/run_block.sh` |
| `GUARDIA_S` | guard s | `analysis/robot/instrument_cost.sh` |
| `guasto` | fault | `analysis/robot/run_block.sh`, `analysis/robot/run_session.sh` |
| `hostname_atteso` | hostname expected | `analysis/robot/run_block.sh` |
| `in_tenuta` | in hold | `analysis/robot/degrading_node_cpp/src/satura_regolatore.hpp` |
| `INDICE_BLOCCHI` | index blocks | `analysis/robot/archive_block.sh` |
| `iniezione` | injection | `analysis/robot/degrading_node_cpp/src/degrading_node.cpp` |
| `iniezione_fallita` | failed injection | `analysis/robot/run_block.sh` |
| `instradamento_parziale_a_rampa` | partial routing a ramp | `analysis/robot/degrading_node_cpp/src/degrading_node.cpp` |
| `intensita` | intensity | `analysis/robot/run_block.sh` |
| `--intensita-fissa` | fixed intensity | `analysis/robot/run_block.sh`, `analysis/ros2_anomaly/injection/real_node_degradation.py` and 1 more |
| `--intensita-iniziale` | initial intensity | `analysis/robot/run_block.sh`, `analysis/ros2_anomaly/injection/real_node_degradation.py` |
| `--intensita-massima` | maximum intensity | `analysis/robot/run_block.sh`, `analysis/ros2_anomaly/injection/real_node_degradation.py` |
| `--io-modo` | io mode | `analysis/robot/degrading_node_cpp/src/degrading_node.cpp` |
| `io_modo` | io mode | `analysis/robot/degrading_node_cpp/src/degrading_node.cpp` |
| `lavoro` | work | `analysis/robot/degrading_node_cpp/src/satura_regolatore.hpp` |
| `limite_dichiarato` | declared limit | `analysis/robot/verify_run.py`, `analysis/ros2_anomaly/injection/real_node_degradation.py` and 1 more |
| `--mappa-nodi` | map nodes | `analysis/robot/run_block.sh`, `analysis/ros2_anomaly/injection/param_flood.py` and 1 more |
| `--meccanismo` | mechanism | `analysis/robot/run_block.sh`, `analysis/ros2_anomaly/injection/real_node_degradation.py` and 3 more |
| `meccanismo_effettivo` | actual mechanism | `analysis/robot/degrading_node_cpp/src/degrading_node.cpp`, `analysis/robot/degrading_node_cpp/src/satura_ombra.cpp` and 8 more |
| `--media-tetto-cpu-s` | mean ceiling cpu s | `analysis/robot/degrading_node_cpp/src/satura_ombra.cpp` |
| `memoria` | memory | `analysis/robot/run_block.sh` |
| `messaggi` | messages | `analysis/robot/motion_witness.py`, `analysis/ros2_anomaly/injection/real_node_degradation.py` |
| `MINUTI_GIA_SPESI` | minutes already spent | `analysis/robot/block_tiago.sh`, `analysis/robot/run_block.sh` and 1 more |
| `MINUTI_SPESI_QUI` | minutes spent here | `analysis/robot/sim_session.sh` |
| `minuto` | minute | `analysis/robot/run_block.sh` |
| `misura` | measure | `analysis/robot/run_block.sh` |
| `modo` | mode | `analysis/robot/degrading_node_cpp/src/degrading_node.cpp`, `analysis/robot/run_block.sh` and 5 more |
| `--modo-posizione` | mode position | `analysis/robot/run_block.sh`, `analysis/ros2_anomaly/injection/anomaly_injector.py` and 3 more |
| `MODO_POSIZIONE` | mode position | `analysis/robot/block_tiago.sh`, `analysis/robot/run_block.sh` and 1 more |
| `modo_posizione` | mode position | `analysis/robot/run_block.sh`, `analysis/ros2_anomaly/injection/anomaly_injector.py` and 4 more |
| `MODO_STIMA` | mode estimate | `analysis/robot/sim_session.sh` |
| `morde` | bites | `analysis/robot/degrading_node_cpp/src/degrading_node.cpp`, `analysis/robot/degrading_node_cpp/src/satura_ombra.cpp` and 7 more |
| `motivi` | reasons | `analysis/robot/cohabitation_sentinel.py`, `analysis/tests/robot/test_cohabitation_sentinel.py` |
| `motivo_non_morso` | reason non bitten | `analysis/robot/degrading_node_cpp/src/degrading_node.cpp`, `analysis/ros2_anomaly/injection/anomaly_injector.py` and 4 more |
| `n_attesi` | n expected | `analysis/robot/run_block.sh` |
| `n_celle` | n cells | `analysis/robot/instrument_cost.sh` |
| `n_finestre_colpite` | n hit windows | `analysis/robot/cohabitation_sentinel.py`, `analysis/tests/robot/test_cohabitation_sentinel.py` |
| `n_finestre_libera_sotto` | n free windows below | `analysis/robot/cohabitation_sentinel.py`, `analysis/tests/robot/test_cohabitation_sentinel.py` |
| `n_finestre_ram_oltre` | n windows ram beyond | `analysis/robot/cohabitation_sentinel.py`, `analysis/tests/robot/test_cohabitation_sentinel.py` |
| `n_finestre_rss_oltre` | n windows rss beyond | `analysis/robot/cohabitation_sentinel.py`, `analysis/tests/robot/test_cohabitation_sentinel.py` |
| `n_nodi_attesi` | n expected nodes | `analysis/robot/run_block.sh` |
| `n_nodi_dopo` | n nodes after | `analysis/robot/admission_gate.py`, `analysis/robot/run_block.sh` and 1 more |
| `n_nodi_prima` | n nodes before | `analysis/robot/admission_gate.py`, `analysis/robot/run_block.sh` and 1 more |
| `NODI` | nodes | `analysis/robot/archive_session.sh` |
| `NODI_ATTESI` | expected nodes | `analysis/robot/restart_sim_pro.sh`, `analysis/robot/restart_sim_tiago.sh` and 1 more |
| `nodi_dopo` | nodes after | `analysis/robot/run_block.sh` |
| `nodi_mancanti` | missing nodes | `analysis/robot/run_block.sh` |
| `nodi_mediani` | nodes median | `analysis/robot/cohabitation_sentinel.py`, `analysis/tests/robot/test_cohabitation_sentinel.py` |
| `NODI_MUTI_ATTESI` | silent expected nodes | `analysis/robot/admission_gate.py`, `analysis/tests/robot/test_admission_gate.py` |
| `nodi_prima` | nodes before | `analysis/robot/run_block.sh` |
| `NODI_RINATI_ATTESI` | reborn expected nodes | `analysis/robot/admission_gate.py`, `analysis/tests/robot/test_admission_gate.py` |
| `--nodo` | node | `analysis/robot/run_block.sh`, `analysis/ros2_anomaly/injection/real_node_degradation.py` and 3 more |
| `non_morde` | non bites | `analysis/robot/degrading_node_cpp/src/degrading_node.cpp`, `analysis/robot/degrading_node_cpp/src/satura_ombra.cpp` and 8 more |
| `--nota` | note | `analysis/robot/archive_block.sh`, `analysis/robot/archive_session.sh` |
| `NOTA` | note | `analysis/robot/archive_block.sh`, `analysis/robot/archive_session.sh` and 1 more |
| `nota` | note | `analysis/robot/archive_block.sh`, `analysis/robot/archive_session.sh` and 2 more |
| `nuovo_blocco` | new block | `analysis/robot/degrading_node_cpp/src/degrading_node.cpp` |
| `passo` | step | `analysis/robot/degrading_node_cpp/src/satura_regolatore.hpp`, `analysis/robot/run_block.sh` |
| `--passo-rampa-s` | step ramp s | `analysis/robot/run_block.sh`, `analysis/ros2_anomaly/injection/real_node_degradation.py` and 1 more |
| `passo_mem_max_mb` | step mem max mb | `analysis/robot/degrading_node_cpp/src/satura_regolatore.hpp` |
| `pausa` | pause | `analysis/robot/paired_instrument_cost.sh` |
| `PAUSA_S` | pause s | `analysis/robot/block_tiago.sh`, `analysis/robot/run_block.sh` |
| `pavimento` | floor | `analysis/robot/degrading_node_cpp/src/degrading_node.cpp`, `analysis/robot/degrading_node_cpp/src/satura_ombra.cpp` |
| `--pavimento-mem-mb` | floor mem mb | `analysis/robot/degrading_node_cpp/src/satura_ombra.cpp` |
| `perche` | why | `analysis/robot/degrading_node_cpp/src/degrading_node.cpp`, `analysis/ros2_anomaly/injection/param_flood.py` |
| `perdita` | loss | `analysis/robot/run_block.sh` |
| `--perdita-pct` | loss pct | `analysis/robot/run_block.sh`, `analysis/ros2_anomaly/injection/real_node_degradation.py` |
| `piano_gemella` | piano twin | `analysis/robot/run_block.sh` |
| `pila` | stack | `analysis/robot/run_block.sh` |
| `pila_cambiata` | stack changed | `analysis/robot/run_block.sh` |
| `PILA_NELLA_TRACCIA` | stack in the trace | `analysis/robot/run_block.sh`, `analysis/tests/robot/test_drawn_target.py` |
| `pila_nella_traccia` | stack in the trace | `analysis/robot/run_block.sh` |
| `PILA_T0` | stack t 0 | `analysis/robot/run_block.sh` |
| `PILA_T1` | stack t 1 | `analysis/robot/run_block.sh` |
| `PILA_TOLL` | stack toll | `analysis/robot/run_block.sh` |
| `ponte_conta` | bridge (creation session) count | `analysis/robot/run_block.sh` |
| `PONTE_EVENTI` | bridge (creation session) events | `analysis/robot/run_block.sh` |
| `PONTE_NUM_SUBBUF` | bridge (creation session) num subbuf | `analysis/robot/run_block.sh` |
| `PONTE_SUBBUF_SIZE` | bridge (creation session) subbuf size | `analysis/robot/run_block.sh` |
| `prima` | before | `analysis/robot/degrading_node_cpp/src/degrading_node.cpp`, `analysis/robot/run_block.sh` and 1 more |
| `prima_avail` | before avail | `analysis/robot/memory_monitor.sh` |
| `protocollo` | protocol | `analysis/robot/run_block.sh`, `analysis/robot/verify_run.py` and 7 more |
| `--protocollo-file` | protocol file | `analysis/robot/run_block.sh`, `analysis/ros2_anomaly/injection/io_probe.py` and 3 more |
| `prova_traccia` | trial trace | `analysis/robot/prepare_container_tiago.sh` |
| `PY_PILA` | py stack | `analysis/robot/run_block.sh` |
| `qos_sottoscrittori_prima` | qos subscribers before | `analysis/robot/degrading_node_cpp/src/degrading_node.cpp` |
| `quando` | when | `analysis/robot/archive_block.sh` |
| `quanto` | how much | `analysis/robot/degrading_node_cpp/src/degrading_node.cpp`, `analysis/robot/run_session.sh` |
| `quota_cpu_dei_nodi` | quota cpu of the nodes | `analysis/robot/cohabitation_sentinel.py`, `analysis/tests/robot/test_cohabitation_sentinel.py` |
| `QUOTA_NODI` | quota nodes | `analysis/robot/admission_gate.py` |
| `quota_ram_dei_nodi` | quota ram of the nodes | `analysis/robot/cohabitation_sentinel.py`, `analysis/tests/robot/test_cohabitation_sentinel.py` |
| `ram_libera` | ram free | `analysis/robot/cohabitation_sentinel.py` |
| `ram_libera_mb` | ram free mb | `analysis/robot/cohabitation_sentinel.py`, `analysis/tests/robot/test_cohabitation_sentinel.py` |
| `rampa` | ramp | `analysis/robot/degrading_node_cpp/src/degrading_node.cpp`, `analysis/robot/degrading_node_cpp/src/satura_ombra.cpp` and 2 more |
| `--rampa-per-minuto` | ramp per minute | `analysis/robot/run_block.sh`, `analysis/ros2_anomaly/injection/real_node_degradation.py` |
| `--rampa-s` | ramp s | `analysis/robot/degrading_node_cpp/src/satura_ombra.cpp` |
| `RC_ATTESO` | rc expected | `analysis/robot/run_block.sh` |
| `rc_atteso` | rc expected | `analysis/robot/run_block.sh` |
| `rclpy_tracing_chiuso_all_avvio` | rclpy tracing closed all start | `analysis/robot/motion_witness.py` |
| `registro` | registry | `analysis/robot/run_block.sh` |
| `REGISTRO_RACCOLTA` | registry collection | `analysis/robot/archive_block.sh`, `analysis/robot/run_block.sh` |
| `regolatore_cpu_di_macchina_dentro_la_sonda` | regulator cpu of machine inside the probe | `analysis/robot/degrading_node_cpp/src/degrading_node.cpp` |
| `regolatore_memoria_di_macchina_dentro_la_sonda` | regulator memory of machine inside the probe | `analysis/robot/degrading_node_cpp/src/degrading_node.cpp` |
| `RIAVVIO_PILA_CMD` | restart stack cmd | `analysis/robot/restart_sim_pro.sh`, `analysis/robot/restart_sim_tiago.sh` and 1 more |
| `RIAVVIO_TETTO_S` | restart ceiling s | `analysis/robot/run_block.sh` |
| `rifare` | redo | `analysis/robot/archive_session.sh` |
| `riferimento` | reference | `analysis/robot/run_block.sh` |
| `riferimento_mb_min` | reference mb min | `analysis/robot/run_block.sh` |
| `RIFERIMENTO_RSS` | reference rss | `analysis/robot/admission_gate.py`, `analysis/tests/robot/test_admission_gate.py` |
| `RIGHE` | rows | `analysis/robot/archive_session.sh` |
| `RIGHE_REALE` | real rows | `analysis/robot/archive_session.sh` |
| `ripieghi_tentati` | attempted fallbacks | `analysis/robot/verify_run.py`, `analysis/ros2_anomaly/injection/harmless_prober.py` and 4 more |
| `ripiego` | fallback | `analysis/robot/degrading_node_cpp/src/degrading_node.cpp`, `analysis/robot/degrading_node_cpp/src/satura_ombra.cpp` and 9 more |
| `risultati_prova` | results trial | `analysis/robot/block_tiago.sh`, `analysis/robot/prepare_container_tiago.sh` |
| `ritardo` | delay | `analysis/robot/degrading_node_cpp/src/degrading_node.cpp`, `analysis/robot/run_block.sh` |
| `--ritardo-jitter-ms` | delay jitter ms | `analysis/robot/run_block.sh`, `analysis/ros2_anomaly/injection/real_node_degradation.py` |
| `--ritardo-ms` | delay ms | `analysis/robot/run_block.sh`, `analysis/ros2_anomaly/injection/real_node_degradation.py` |
| `rss_nodi_mb_mediana` | rss nodes mb median | `analysis/robot/cohabitation_sentinel.py` |
| `rumore` | noise | `analysis/robot/archive_block.sh` |
| `SALTA_RIFERIMENTO` | skip reference | `analysis/robot/sim_session.sh` |
| `SALTA_SENTINELLA` | skip sentinel | `analysis/robot/run_block.sh`, `analysis/robot/sim_session.sh` |
| `--satura-media-tetto-cpu-s` | saturate mean ceiling cpu s | `analysis/robot/degrading_node_cpp/src/degrading_node.cpp` |
| `--satura-pavimento-mem-mb` | saturate floor mem mb | `analysis/robot/degrading_node_cpp/src/degrading_node.cpp` |
| `--satura-rampa-s` | saturate ramp s | `analysis/robot/degrading_node_cpp/src/degrading_node.cpp`, `analysis/robot/run_block.sh` |
| `--satura-tenuta-s` | saturate hold s | `analysis/robot/degrading_node_cpp/src/degrading_node.cpp` |
| `--satura-tetto-cpu` | saturate ceiling cpu | `analysis/robot/degrading_node_cpp/src/degrading_node.cpp` |
| `satura_media_tetto_cpu_s` | saturate mean ceiling cpu s | `analysis/robot/degrading_node_cpp/src/degrading_node.cpp` |
| `satura_pavimento_mem_mb` | saturate floor mem mb | `analysis/robot/degrading_node_cpp/src/degrading_node.cpp` |
| `satura_rampa_s` | saturate ramp s | `analysis/robot/degrading_node_cpp/src/degrading_node.cpp` |
| `satura_tenuta_s` | saturate hold s | `analysis/robot/degrading_node_cpp/src/degrading_node.cpp` |
| `satura_tetto_cpu` | saturate ceiling cpu | `analysis/robot/degrading_node_cpp/src/degrading_node.cpp` |
| `scarto_cpu_nodi_pp_macchina` | deviation cpu nodes pp machine | `analysis/robot/cohabitation_sentinel.py` |
| `scarto_rss_nodi_mb` | deviation rss nodes mb | `analysis/robot/cohabitation_sentinel.py`, `analysis/tests/robot/test_cohabitation_sentinel.py` |
| `scenario_generato` | scenario generated | `analysis/robot/run_session.sh` |
| `--secondi` | seconds | `analysis/robot/cohabitation_sentinel.py`, `analysis/robot/cost_sampler.py` and 4 more |
| `secondi` | seconds | `analysis/robot/cohabitation_sentinel.py`, `analysis/robot/cost_sampler.py` and 3 more |
| `--secondi-riferimento` | seconds reference | `analysis/robot/run_block.sh`, `analysis/ros2_anomaly/injection/harmless_prober.py` and 4 more |
| `secondi_effettivi` | actual seconds | `analysis/robot/cohabitation_sentinel.py` |
| `secondi_ponte_prima_della_baseline` | seconds bridge (creation session) before della baseline | `analysis/robot/admission_gate.py`, `analysis/robot/run_block.sh` and 1 more |
| `secondi_richiesti` | requested seconds | `analysis/robot/cohabitation_sentinel.py` |
| `seme` | seed | `analysis/robot/run_block.sh`, `analysis/ros2_anomaly/injection/anomaly_injector.py` and 3 more |
| `seme_master_blocco` | seed master block | `analysis/robot/run_block.sh` |
| `SEME_POSIZIONE` | seed position | `analysis/robot/block_tiago.sh`, `analysis/robot/run_block.sh` and 4 more |
| `SENTINELLA` | sentinel | `analysis/robot/sim_session.sh` |
| `sentinella` | sentinel | `analysis/robot/archive_block.sh` |
| `SENTINELLA_S` | sentinel s | `analysis/robot/sim_session.sh` |
| `senza` | without | `analysis/robot/archive_session.sh`, `analysis/robot/degrading_node_cpp/src/degrading_node.cpp` |
| `senza_auto_sub` | without auto sub | `analysis/robot/degrading_node_cpp/src/degrading_node.cpp` |
| `senza_cgroup_v<n>` | without cgroup v | `analysis/robot/memory_bridle.py` |
| `senza_riferimento` | without reference | `analysis/robot/run_block.sh` |
| `sessione_lttng` | session lttng | `analysis/robot/run_block.sh` |
| `sessioni` | sessions | `analysis/robot/archive_session.sh` |
| `SFORA_TETTO` | exceeds ceiling | `analysis/robot/run_block.sh`, `analysis/robot/sim_session.sh` |
| `SICUREZZA` | safety | `analysis/robot/run_block.sh` |
| `sicurezza` | safety | `analysis/robot/degrading_node_cpp/src/degrading_node.cpp`, `analysis/ros2_anomaly/injection/real_node_degradation.py` and 1 more |
| `SIM_ATTESA_SPEGNIMENTO_S` | sim wait shutdown s | `analysis/robot/restart_sim_pro.sh`, `analysis/robot/restart_sim_tiago.sh` |
| `SIM_STATO` | sim state | `analysis/robot/prepare_container_tiago.sh` |
| `soglia` | threshold | `analysis/robot/memory_bridle.py`, `analysis/robot/motion_witness.py` and 1 more |
| `--soglia-m` | threshold m | `analysis/robot/motion_witness.py` |
| `--soglia-rad` | threshold rad | `analysis/robot/motion_witness.py`, `analysis/robot/run_block.sh` |
| `soglia_m` | threshold m | `analysis/robot/motion_witness.py` |
| `SOGLIA_MB` | threshold mb | `analysis/robot/memory_monitor.sh` |
| `soglia_rad` | threshold rad | `analysis/robot/motion_witness.py` |
| `SOGLIA_TESTIMONE_RAD` | threshold witness rad | `analysis/robot/run_block.sh` |
| `soglie` | thresholds | `analysis/robot/archive_block.sh`, `analysis/robot/cohabitation_sentinel.py` and 4 more |
| `sonda` | probe | `analysis/robot/degrading_node_cpp/src/degrading_node.cpp`, `analysis/robot/run_block.sh` and 2 more |
| `sonda_pulita_nessun_degrado` | clean probe no degradation | `analysis/robot/degrading_node_cpp/src/degrading_node.cpp` |
| `sorgente_core_logici` | source core logical | `analysis/robot/cohabitation_sentinel.py` |
| `SPAZIO_MINIMO_GB` | minimum space gb | `analysis/robot/sim_session.sh` |
| `stato` | state | `analysis/robot/run_block.sh`, `analysis/ros2_anomaly/injection/real_node_degradation.py` and 1 more |
| `stato_figlio` | state child | `analysis/robot/degrading_node_cpp/src/degrading_node.cpp` |
| `stato_pila_baseline` | state stack baseline | `analysis/robot/archive_block.sh`, `analysis/robot/run_block.sh` |
| `strozzature` | throttlings | `analysis/robot/run_block.sh` |
| `--strozzature-al-s-minime` | throttlings at the s minimum | `analysis/robot/run_block.sh`, `analysis/ros2_anomaly/injection/real_node_degradation.py` |
| `strozzature_al_s_minime` | throttlings at the s minimum | `analysis/robot/run_block.sh`, `analysis/ros2_anomaly/injection/real_node_degradation.py` and 1 more |
| `t_nodi_tornati` | t nodes returned | `analysis/robot/run_block.sh` |
| `t_tenuta` | t hold | `analysis/robot/degrading_node_cpp/src/satura_regolatore.hpp` |
| `tdurata_degrado_s` | duration degradation s | `analysis/robot/run_block.sh` |
| `tenuta` | hold | `analysis/robot/degrading_node_cpp/src/degrading_node.cpp`, `analysis/robot/degrading_node_cpp/src/satura_ombra.cpp` |
| `--tenuta-s` | hold s | `analysis/robot/degrading_node_cpp/src/satura_ombra.cpp` |
| `TESTIMONE` | witness | `analysis/robot/run_block.sh` |
| `testimone` | witness | `analysis/robot/run_block.sh` |
| `TESTIMONE_SENZA_RILANCIO` | witness without relaunch | `analysis/robot/motion_witness.py` |
| `--tetto` | ceiling | `analysis/robot/memory_bridle.py`, `analysis/robot/run_block.sh` and 1 more |
| `tetto` | ceiling | `analysis/robot/degrading_node_cpp/src/degrading_node.cpp`, `analysis/robot/degrading_node_cpp/src/satura_ombra.cpp` and 4 more |
| `--tetto-cpu` | ceiling cpu | `analysis/robot/degrading_node_cpp/src/satura_ombra.cpp` |
| `TETTO_MIN` | ceiling min | `analysis/robot/run_block.sh` |
| `--tipo-anomalia` | type anomaly | `analysis/robot/run_block.sh`, `analysis/ros2_anomaly/injection/harmless_prober.py` and 4 more |
| `tipo_piano` | type piano | `analysis/robot/run_block.sh` |
| `uscita` | exit | `analysis/robot/archive_block.sh` |
| `valuta_efficacia` | evaluate effectiveness | `analysis/robot/degrading_node_cpp/src/degrading_node.cpp` |
| `verdetto` | verdict | `analysis/robot/admission_gate.py`, `analysis/robot/cohabitation_sentinel.py` and 4 more |
| `verdetto_coabitazione` | verdict cohabitation | `analysis/robot/cohabitation_sentinel.py`, `analysis/tests/robot/test_cohabitation_sentinel.py` |
| `versione_sentinella` | version sentinel | `analysis/robot/cohabitation_sentinel.py`, `analysis/tests/robot/test_cohabitation_sentinel.py` |
| `versione_testimone` | version witness | `analysis/robot/motion_witness.py` |
| `vita_s` | life s | `analysis/robot/degrading_node_cpp/src/degrading_node.cpp` |

## The fault injectors (`analysis/ros2_anomaly/injection/`)

Command-line options, mechanism names and the keys of the injection logs (`anomaly_log.json` and the outcome of the degrader of real nodes), as the recorded runs carry them. [Fault injection](analysis/injection.md) explains the injectors.

| identifier | meaning, word by word | where |
|---|---|---|
| `affinita_originale` | original affinity | `analysis/ros2_anomaly/injection/real_node_degradation.py` |
| `affinita_ristretta` | restricted affinity | `analysis/ros2_anomaly/injection/real_node_degradation.py` |
| `anticipo_incluso_nell_attesa` | lead included in the wait | `analysis/ros2_anomaly/injection/anomaly_injector.py` |
| `--attesa-servizio-s` | wait service s | `analysis/ros2_anomaly/injection/harmless_prober.py`, `analysis/ros2_anomaly/injection/param_flood.py` |
| `attesa_dormita_da` | wait slept from | `analysis/ros2_anomaly/injection/real_node_degradation.py`, `analysis/tests/injection/test_real_node_degradation.py` |
| `attesa_intervallo_s` | wait interval s | `analysis/ros2_anomaly/injection/real_node_degradation.py` |
| `attesa_oltre_il_limite` | wait beyond the limit | `analysis/ros2_anomaly/injection/real_node_degradation.py` |
| `attesa_seme` | wait seed | `analysis/ros2_anomaly/injection/real_node_degradation.py`, `analysis/tests/injection/test_real_node_degradation.py` and 2 more |
| `attesa_servizio_s` | wait service s | `analysis/ros2_anomaly/injection/harmless_prober.py`, `analysis/ros2_anomaly/injection/param_flood.py` |
| `attesa_stato_limite_s` | wait state limit s | `analysis/ros2_anomaly/injection/real_node_degradation.py` |
| `attesa_stato_s` | wait state s | `analysis/ros2_anomaly/injection/real_node_degradation.py` |
| `attesa_stato_T_limite_s` | wait state t limit s | `analysis/ros2_anomaly/injection/real_node_degradation.py` |
| `attesa_stato_T_max_s` | wait state t max s | `analysis/ros2_anomaly/injection/real_node_degradation.py` |
| `atteso_kbs` | expected kbs | `analysis/ros2_anomaly/injection/io_probe.py` |
| `--aumento-minimo-kbs` | minimum increase kbs | `analysis/ros2_anomaly/injection/io_probe.py` |
| `aumento_minimo_kbs` | minimum increase kbs | `analysis/ros2_anomaly/injection/io_probe.py` |
| `baseline_jitter_seme_origine` | baseline jitter seed origin | `analysis/ros2_anomaly/injection/anomaly_injector.py`, `analysis/tests/data/test_fault_position_protocol.py` |
| `bersaglio_seme` | target seed | `analysis/ros2_anomaly/injection/anomaly_injector.py`, `analysis/ros2_anomaly/injection/real_node_degradation.py` and 3 more |
| `--calo-minimo` | minimum drop | `analysis/ros2_anomaly/injection/harmless_prober.py`, `analysis/ros2_anomaly/injection/param_flood.py` |
| `calo_minimo` | minimum drop | `analysis/ros2_anomaly/injection/param_flood.py` |
| `calo_minimo_richiesto` | minimum requested drop | `analysis/ros2_anomaly/injection/param_flood.py` |
| `che_cosa` | what | `analysis/ros2_anomaly/injection/harmless_prober.py` |
| `chiavi_di_sonda_omesse` | keys of omitted probe | `analysis/ros2_anomaly/injection/real_node_degradation.py`, `analysis/tests/injection/test_real_node_degradation.py` |
| `CicloDiVita` | cycle of life | `analysis/ros2_anomaly/injection/real_node_degradation.py` |
| `coda_seme` | coda seed | `analysis/ros2_anomaly/injection/real_node_degradation.py`, `analysis/tests/injection/test_real_node_degradation.py` and 2 more |
| `conferma_robot_fisico` | confirm robot physical | `analysis/ros2_anomaly/injection/real_node_degradation.py`, `analysis/tests/injection/test_real_node_degradation.py` |
| `Congelamenti` | freezes | `analysis/ros2_anomaly/injection/real_node_degradation.py`, `analysis/tests/injection/test_real_node_degradation.py` |
| `congelamenti_sigstop` | freezes sigstop | `analysis/ros2_anomaly/injection/real_node_degradation.py`, `analysis/tests/injection/test_real_node_degradation.py` |
| `--consenti-bersaglio-vietato` | allow forbidden target | `analysis/ros2_anomaly/injection/real_node_degradation.py` |
| `--consenti-code-corte` | allow code short | `analysis/ros2_anomaly/injection/harmless_prober.py`, `analysis/ros2_anomaly/injection/param_flood.py` |
| `--consenti-dose-alta` | allow dose high | `analysis/ros2_anomaly/injection/io_probe.py` |
| `--consenti-pressione-globale` | allow global pressure | `analysis/ros2_anomaly/injection/real_node_degradation.py` |
| `--consenti-stesso-device` | allow same device | `analysis/ros2_anomaly/injection/io_probe.py` |
| `consenti_bersaglio_vietato` | allow forbidden target | `analysis/ros2_anomaly/injection/real_node_degradation.py` |
| `consenti_code_corte` | allow code short | `analysis/ros2_anomaly/injection/harmless_prober.py`, `analysis/ros2_anomaly/injection/param_flood.py` |
| `consenti_dose_alta` | allow dose high | `analysis/ros2_anomaly/injection/io_probe.py` |
| `consenti_pressione_globale` | allow global pressure | `analysis/ros2_anomaly/injection/real_node_degradation.py` |
| `consenti_stesso_device` | allow same device | `analysis/ros2_anomaly/injection/io_probe.py` |
| `consenti_vietato` | forbidden allow | `analysis/ros2_anomaly/injection/real_node_degradation.py`, `analysis/tests/injection/test_real_node_degradation.py` |
| `controllo_appaiato` | paired check | `analysis/ros2_anomaly/injection/harmless_prober.py`, `analysis/ros2_anomaly/injection/param_flood.py` |
| `controllo_appaiato_nessun_guasto` | paired check no fault | `analysis/ros2_anomaly/injection/harmless_prober.py` |
| `cpu_attesa_s` | cpu wait s | `analysis/ros2_anomaly/injection/node_cpu_runaway.py` |
| `Declassamento` | demotion | `analysis/ros2_anomaly/injection/real_node_degradation.py` |
| `declassamento_nice_e_sched_idle` | demotion nice e sched idle | `analysis/ros2_anomaly/injection/real_node_degradation.py` |
| `DEGRADATORE_STATO` | degrader state | `analysis/ros2_anomaly/injection/real_node_degradation.py` |
| `--degrado-s` | degradation s | `analysis/ros2_anomaly/injection/io_probe.py` |
| `degrado_s` | degradation s | `analysis/ros2_anomaly/injection/io_probe.py` |
| `deroga_vietato` | forbidden exemption | `analysis/ros2_anomaly/injection/real_node_degradation.py` |
| `--disco-minimo-mb` | minimum disk mb | `analysis/ros2_anomaly/injection/io_probe.py` |
| `disco_minimo_mb` | minimum disk mb | `analysis/ros2_anomaly/injection/io_probe.py` |
| `durata_comando_set_s` | duration command set s | `analysis/ros2_anomaly/injection/real_node_degradation.py` |
| `durata_intervallo_s` | duration interval s | `analysis/ros2_anomaly/injection/real_node_degradation.py` |
| `durata_registrazione_prevista_s` | duration expected recording s | `analysis/ros2_anomaly/injection/anomaly_injector.py`, `analysis/ros2_anomaly/injection/real_node_degradation.py` |
| `durata_seme` | duration seed | `analysis/ros2_anomaly/injection/real_node_degradation.py`, `analysis/tests/injection/test_real_node_degradation.py` and 2 more |
| `fine_degrado_ns` | end degradation ns | `analysis/ros2_anomaly/injection/python_probe.py` |
| `--finestra-file-mb` | window file mb | `analysis/ros2_anomaly/injection/io_probe.py` |
| `finestra_file_mb` | window file mb | `analysis/ros2_anomaly/injection/io_probe.py` |
| `finestra_misura_s` | window measure s | `analysis/ros2_anomaly/injection/param_flood.py` |
| `finestra_riferimento_s` | window reference s | `analysis/ros2_anomaly/injection/param_flood.py` |
| `finta_dichiarata` | declared fault-free (sham) | `analysis/ros2_anomaly/injection/io_probe.py`, `analysis/ros2_anomaly/injection/param_flood.py` and 1 more |
| `finta_nessun_meccanismo` | fault-free (sham) no mechanism | `analysis/ros2_anomaly/injection/param_flood.py`, `analysis/ros2_anomaly/injection/real_node_degradation.py` |
| `finta_nessuna_scrittura_aggiunta` | fault-free (sham) no added write | `analysis/ros2_anomaly/injection/io_probe.py` |
| `firma_attesa` | signature wait | `analysis/ros2_anomaly/injection/real_node_degradation.py` |
| `fonte_nomi` | source names | `analysis/ros2_anomaly/injection/harmless_prober.py`, `analysis/ros2_anomaly/injection/param_flood.py` |
| `--frazione-memoria` | fraction memory | `analysis/ros2_anomaly/injection/real_node_degradation.py` |
| `frazione_memoria` | fraction memory | `analysis/ros2_anomaly/injection/real_node_degradation.py` |
| `gemello` | twin | `analysis/ros2_anomaly/injection/harmless_prober.py` |
| `--gradino-kbs` | step kbs | `analysis/ros2_anomaly/injection/io_probe.py` |
| `gradino_kbs` | step kbs | `analysis/ros2_anomaly/injection/io_probe.py` |
| `hz_degrado_misurato` | hz measured degradation | `analysis/ros2_anomaly/injection/python_probe.py` |
| `hz_gradino` | hz step | `analysis/ros2_anomaly/injection/param_flood.py` |
| `hz_richiesto` | hz requested | `analysis/ros2_anomaly/injection/harmless_prober.py`, `analysis/ros2_anomaly/injection/param_flood.py` |
| `hz_riferimento` | hz reference | `analysis/ros2_anomaly/injection/param_flood.py` |
| `intensita_di_saturazione_pct` | intensity of saturation pct | `analysis/ros2_anomaly/injection/real_node_degradation.py`, `analysis/tests/injection/test_real_node_degradation.py` |
| `inviate_gradino` | sent step | `analysis/ros2_anomaly/injection/param_flood.py` |
| `--jitter-gradino` | jitter step | `analysis/ros2_anomaly/injection/harmless_prober.py`, `analysis/ros2_anomaly/injection/param_flood.py` |
| `jitter_gradino` | jitter step | `analysis/ros2_anomaly/injection/harmless_prober.py`, `analysis/ros2_anomaly/injection/param_flood.py` |
| `jitter_spento_perche` | jitter off why | `analysis/ros2_anomaly/injection/anomaly_injector.py` |
| `liberi_al_minimo_mb` | free at the minimum mb | `analysis/ros2_anomaly/injection/io_probe.py` |
| `lifecycle_nodo` | lifecycle node | `analysis/ros2_anomaly/injection/real_node_degradation.py` |
| `lifecycle_stato_originale` | lifecycle original state | `analysis/ros2_anomaly/injection/real_node_degradation.py` |
| `mappa_nodi` | map nodes | `analysis/ros2_anomaly/injection/param_flood.py`, `analysis/ros2_anomaly/injection/real_node_degradation.py` |
| `meccanismo_dichiarato` | declared mechanism | `analysis/ros2_anomaly/injection/real_node_degradation.py` |
| `media-tetto-cpu-s` | mean ceiling cpu s | `analysis/ros2_anomaly/injection/anomaly_injector.py` |
| `--memoria-globale-mb` | global memory mb | `analysis/ros2_anomaly/injection/real_node_degradation.py` |
| `memoria_globale_mb` | global memory mb | `analysis/ros2_anomaly/injection/real_node_degradation.py` |
| `--modo` | mode | `analysis/ros2_anomaly/injection/harmless_prober.py`, `analysis/ros2_anomaly/injection/io_probe.py` and 1 more |
| `motivo_spento` | off reason | `analysis/ros2_anomaly/injection/anomaly_injector.py` |
| `--niente-restrizione-affinita` | no restriction affinity | `analysis/ros2_anomaly/injection/real_node_degradation.py` |
| `--niente-testimone-transizioni` | no witness transitions | `analysis/ros2_anomaly/injection/real_node_degradation.py` |
| `niente_restrizione_affinita` | no restriction affinity | `analysis/ros2_anomaly/injection/real_node_degradation.py` |
| `niente_testimone_transizioni` | no witness transitions | `analysis/ros2_anomaly/injection/real_node_degradation.py` |
| `nodi_ausiliari` | auxiliary nodes | `analysis/ros2_anomaly/injection/real_node_degradation.py` |
| `nodi_gestiti_visti` | managed nodes seen | `analysis/ros2_anomaly/injection/real_node_degradation.py` |
| `nodo_gestito` | managed node | `analysis/ros2_anomaly/injection/real_node_degradation.py` |
| `nodo_ros` | node ros | `analysis/ros2_anomaly/injection/io_probe.py` |
| `--nome-nodo` | name node | `analysis/ros2_anomaly/injection/harmless_prober.py`, `analysis/ros2_anomaly/injection/io_probe.py` and 1 more |
| `nome_nodo` | name node | `analysis/ros2_anomaly/injection/harmless_prober.py`, `analysis/ros2_anomaly/injection/io_probe.py` and 1 more |
| `oracolo_dichiarato` | declared oracle | `analysis/ros2_anomaly/injection/real_node_degradation.py` |
| `--passo-s` | step s | `analysis/ros2_anomaly/injection/io_probe.py` |
| `passo_s` | step s | `analysis/ros2_anomaly/injection/io_probe.py`, `analysis/ros2_anomaly/injection/param_flood.py` and 1 more |
| `pavimento-mem-mb` | floor mem mb | `analysis/ros2_anomaly/injection/anomaly_injector.py` |
| `per_fase` | per phase | `analysis/ros2_anomaly/injection/harmless_prober.py`, `analysis/ros2_anomaly/injection/param_flood.py` |
| `per_minuto` | per minute | `analysis/ros2_anomaly/injection/real_node_degradation.py` |
| `percorso` | path | `analysis/ros2_anomaly/injection/real_node_degradation.py` |
| `piano_gemella_illeggibile` | piano twin unreadable | `analysis/ros2_anomaly/injection/real_node_degradation.py`, `analysis/tests/injection/test_real_node_degradation.py` |
| `picco_effettivo_col_tetto_kbs` | actual peak col ceiling kbs | `analysis/ros2_anomaly/injection/io_probe.py` |
| `posizione_spenta_perche` | off position why | `analysis/ros2_anomaly/injection/anomaly_injector.py`, `analysis/ros2_anomaly/injection/real_node_degradation.py` and 3 more |
| `pressione_memoria_cgroup` | pressure memory cgroup | `analysis/ros2_anomaly/injection/real_node_degradation.py` |
| `pressione_memoria_globale` | pressure global memory | `analysis/ros2_anomaly/injection/real_node_degradation.py` |
| `PressioneMemoria` | pressure memory | `analysis/ros2_anomaly/injection/real_node_degradation.py` |
| `PressioneMemoriaGlobale` | pressure global memory | `analysis/ros2_anomaly/injection/real_node_degradation.py` |
| `previste_gradino` | expected step | `analysis/ros2_anomaly/injection/param_flood.py` |
| `prima_kbs` | before kbs | `analysis/ros2_anomaly/injection/io_probe.py` |
| `protocollo_file` | protocol file | `analysis/ros2_anomaly/injection/io_probe.py`, `analysis/ros2_anomaly/injection/real_node_degradation.py` and 1 more |
| `quota_al_minimo_da_s` | quota at the minimum from s | `analysis/ros2_anomaly/injection/real_node_degradation.py`, `analysis/tests/injection/test_real_node_degradation.py` |
| `raffiche_con_stato_T` | bursts with state t | `analysis/ros2_anomaly/injection/real_node_degradation.py`, `analysis/tests/injection/test_real_node_degradation.py` |
| `rampa-s` | ramp s | `analysis/ros2_anomaly/injection/anomaly_injector.py` |
| `registro_gemello` | registry twin | `analysis/ros2_anomaly/injection/harmless_prober.py` |
| `ripieghi` | fallbacks | `analysis/ros2_anomaly/injection/io_probe.py` |
| `ripristino` | restore | `analysis/ros2_anomaly/injection/harmless_prober.py`, `analysis/ros2_anomaly/injection/io_probe.py` and 3 more |
| `ritardo_messaggi_micro_congelamenti` | delay messages micro freezes | `analysis/ros2_anomaly/injection/real_node_degradation.py` |
| `ritardo_messaggi_netem_per_porta` | delay messages netem per carries | `analysis/ros2_anomaly/injection/real_node_degradation.py` |
| `ritardo_pompa` | delay pump | `analysis/ros2_anomaly/injection/harmless_prober.py`, `analysis/ros2_anomaly/injection/param_flood.py` |
| `RitardoMessaggi` | delay messages | `analysis/ros2_anomaly/injection/real_node_degradation.py`, `analysis/tests/injection/test_real_node_degradation.py` |
| `RitardoMicroCongelamenti` | delay micro freezes | `analysis/ros2_anomaly/injection/real_node_degradation.py` |
| `rtt_per_fase` | rtt per phase | `analysis/ros2_anomaly/injection/harmless_prober.py`, `analysis/ros2_anomaly/injection/param_flood.py` |
| `saltate_dal_tetto` | skipped from the ceiling | `analysis/ros2_anomaly/injection/param_flood.py` |
| `secondi_di_quota` | seconds of quota | `analysis/ros2_anomaly/injection/real_node_degradation.py`, `analysis/tests/injection/test_real_node_degradation.py` |
| `--seme` | seed | `analysis/ros2_anomaly/injection/harmless_prober.py`, `analysis/ros2_anomaly/injection/param_flood.py` and 1 more |
| `seme_attesa` | seed wait | `analysis/ros2_anomaly/injection/anomaly_injector.py` |
| `seme_coda` | seed coda | `analysis/ros2_anomaly/injection/anomaly_injector.py` |
| `seme_condiviso` | shared seed | `analysis/ros2_anomaly/injection/harmless_prober.py` |
| `seme_durata` | seed duration | `analysis/ros2_anomaly/injection/anomaly_injector.py` |
| `seme_master` | seed master | `analysis/ros2_anomaly/data/check_fault_position.py`, `analysis/ros2_anomaly/injection/anomaly_injector.py` and 4 more |
| `seme_posizione` | seed position | `analysis/ros2_anomaly/injection/anomaly_injector.py` |
| `seme_posizione_master` | seed position master | `analysis/ros2_anomaly/injection/anomaly_injector.py`, `analysis/ros2_anomaly/injection/real_node_degradation.py` and 3 more |
| `--senza-ros` | without ros | `analysis/ros2_anomaly/injection/io_probe.py` |
| `senza_pid_ciclo_di_vita` | without pid cycle of life | `analysis/ros2_anomaly/injection/real_node_degradation.py` |
| `senza_ros` | without ros | `analysis/ros2_anomaly/injection/io_probe.py` |
| `sonda_meccanismo` | probe mechanism | `analysis/ros2_anomaly/injection/real_node_degradation.py`, `analysis/tests/injection/test_real_node_degradation.py` |
| `stato_alla_lettura` | state at the reading | `analysis/ros2_anomaly/injection/real_node_degradation.py` |
| `stato_dopo_il_comando` | state after the command | `analysis/ros2_anomaly/injection/real_node_degradation.py` |
| `stato_originale` | original state | `analysis/ros2_anomaly/injection/real_node_degradation.py` |
| `stato_prima` | state before | `analysis/ros2_anomaly/injection/real_node_degradation.py` |
| `strozzature_al_s` | throttlings at the s | `analysis/ros2_anomaly/injection/real_node_degradation.py`, `analysis/tests/injection/test_real_node_degradation.py` |
| `--tasso-minimo-riferimento` | minimum rate reference | `analysis/ros2_anomaly/injection/harmless_prober.py`, `analysis/ros2_anomaly/injection/param_flood.py` |
| `tasso_minimo_riferimento` | minimum rate reference | `analysis/ros2_anomaly/injection/param_flood.py` |
| `tempo_fermo_s` | tempo stopped s | `analysis/ros2_anomaly/injection/real_node_degradation.py` |
| `tenuta-s` | hold s | `analysis/ros2_anomaly/injection/anomaly_injector.py` |
| `testimone_transizioni` | witness transitions | `analysis/ros2_anomaly/injection/real_node_degradation.py` |
| `tetto-cpu` | ceiling cpu | `analysis/ros2_anomaly/injection/anomaly_injector.py` |
| `--tetto-kbs` | ceiling kbs | `analysis/ros2_anomaly/injection/io_probe.py` |
| `tetto_applicato` | applied ceiling | `analysis/ros2_anomaly/injection/harmless_prober.py`, `analysis/ros2_anomaly/injection/param_flood.py` |
| `tetto_hz` | ceiling hz | `analysis/ros2_anomaly/injection/harmless_prober.py`, `analysis/ros2_anomaly/injection/param_flood.py` |
| `tetto_kbs` | ceiling kbs | `analysis/ros2_anomaly/injection/io_probe.py` |
| `tipo_anomalia` | type anomaly | `analysis/ros2_anomaly/injection/harmless_prober.py`, `analysis/ros2_anomaly/injection/io_probe.py` and 3 more |
| `topic_finestra_s` | topic window s | `analysis/ros2_anomaly/injection/real_node_degradation.py` |
| `topic_hz_prima` | topic hz before | `analysis/ros2_anomaly/injection/real_node_degradation.py` |
| `topic_msg_prima` | topic msg before | `analysis/ros2_anomaly/injection/real_node_degradation.py` |
| `topic_scelto_da` | topic chosen from | `analysis/ros2_anomaly/injection/real_node_degradation.py` |
| `topic_testimone` | topic witness | `analysis/ros2_anomaly/injection/real_node_degradation.py` |
| `verifica_nodo_gestito` | check managed node | `analysis/ros2_anomaly/injection/real_node_degradation.py` |
| `VIETATI` | forbidden | `analysis/ros2_anomaly/injection/real_node_degradation.py` |
| `vietati_colpiti` | forbidden hit | `analysis/ros2_anomaly/injection/real_node_degradation.py` |
| `--vita-max-s` | life max s | `analysis/ros2_anomaly/injection/harmless_prober.py` |
| `vita_max_s` | life max s | `analysis/ros2_anomaly/injection/harmless_prober.py` |

## The analysis code (`analysis/ros2_anomaly/`)

Keys, fields and folder names of the launch and of the recorded data that the code reads and writes, the names of the modules of the launch that `compat.py` maps to their English modules, and a few method names that the worker of the launch calls.

| identifier | meaning, word by word | where |
|---|---|---|
| `banco_cache` | bench cache | `analysis/ros2_anomaly/config.py` |
| `banco_misure` | bench measures | `analysis/ros2_anomaly/compat.py` |
| `BLOCCHI_RISERVATI` | reserved blocks | `analysis/ros2_anomaly/data/build_campaign_bench.py` |
| `BLOCCHI_SIGILLATI` | sealed blocks | `analysis/ros2_anomaly/data/build_campaign_bench.py` |
| `braccio_pooled` | arm pooled | `analysis/ros2_anomaly/compat.py` |
| `cache_banco` | cache bench | `analysis/ros2_anomaly/config.py` |
| `controllo_traccia` | check trace | `analysis/ros2_anomaly/compat.py` |
| `costruisci_banco_campagna` | build bench campaign | `analysis/ros2_anomaly/compat.py` |
| `costruisci_banco_l<n>` | build bench l | `analysis/ros2_anomaly/compat.py` |
| `degrada_nodo_vero` | degrade real node | `analysis/ros2_anomaly/compat.py` |
| `e_per_famiglia` | e per family | `analysis/ros2_anomaly/compat.py` |
| `escluse` | excluded | `analysis/ros2_anomaly/data/build_campaign_bench.py` |
| `esegui_agnostica` | run node-agnostic | `analysis/ros2_anomaly/compat.py` |
| `esegui_meccanismi` | run mechanisms | `analysis/ros2_anomaly/compat.py` |
| `esegui_step` | run step | `analysis/ros2_anomaly/compat.py` |
| `i_varianti_ingresso` | i variants input | `analysis/ros2_anomaly/compat.py` |
| `l1_su_blocchi` | l 1 over blocks | `analysis/ros2_anomaly/compat.py` |
| `l_riferimento` | l reference | `analysis/ros2_anomaly/compat.py` |
| `lancio_unico` | single launch | `analysis/ros2_anomaly/config.py` |
| `M16_due_fasi` | m 16 due phases | `analysis/ros2_anomaly/compat.py` |
| `misura_fold` | measure fold | `analysis/ros2_anomaly/compat.py` |
| `mlruns_lancio` | mlruns launch | `analysis/ros2_anomaly/config.py` |
| `n_finestre` | n windows | `analysis/ros2_anomaly/data/check_fault_position.py` |
| `n_finestre_di_bordo` | n windows of edge | `analysis/ros2_anomaly/compat.py` |
| `orchestratore` | orchestrator | `analysis/ros2_anomaly/config.py` |
| `ponte_mlflow` | bridge (creation session) mlflow | `analysis/ros2_anomaly/compat.py` |
| `prova_invarianza` | trial invariance | `analysis/ros2_anomaly/compat.py` |
| `R6banco` | r 6 bench | `analysis/ros2_anomaly/bench/s_C_r6.py`, `analysis/ros2_anomaly/orchestration/launch/selection_checks.py` |
| `s_B_esclusi` | s b excluded | `analysis/ros2_anomaly/compat.py` |
| `s_E12b_rete_a_senza_io` | s e 12 b network a without io | `analysis/ros2_anomaly/compat.py` |
| `s_L_banco_sintetico` | s l bench synthetic | `analysis/ros2_anomaly/compat.py` |
| `s_RB_colonne_sonda` | s rb columns probe | `analysis/ros2_anomaly/compat.py` |
| `SenzaMaiVisti` | without Mai seen | `analysis/ros2_anomaly/orchestration/worker.py` |
| `SenzaUnseen` | without Unseen | `analysis/ros2_anomaly/detectors/name_free/mechanisms/M1_canonical_variation.py`, `analysis/ros2_anomaly/pipeline/remeasure_broken_correlation.py` and 1 more |
| `sonda_python` | probe python | `analysis/ros2_anomaly/compat.py` |
| `traccia_mlflow` | trace mlflow | `analysis/ros2_anomaly/compat.py` |
| `verifica_protocollo` | check protocol | `analysis/ros2_anomaly/compat.py` |

## The tests (`analysis/tests/`, `collector/tests/`)

Synthetic data and expected values that mirror the names of the recorded data.

| identifier | meaning, word by word | where |
|---|---|---|
| `blocco<n>` | block | `analysis/tests/robot/test_cohabitation_sentinel.py` |
| `conferma-robot-fisico` | confirm robot physical | `analysis/tests/injection/test_real_node_degradation.py` |
| `cpu_impulso_nodo_ver` | cpu impulse node real | `analysis/tests/data/test_real_node_overt_faults.py` |
| `nodo_vero_fame_cpu` | real node fame cpu | `analysis/tests/injection/test_real_node_degradation.py` |
| `R6banco_max_ins` | r 6 bench max ins | `analysis/tests/launch/test_selection_checks.py` |
| `S11_attesi` | s 11 expected | `analysis/tests/evaluation/test_core.py` |
| `seme_run` | seed run | `analysis/tests/robot/test_drawn_target.py` |

## Italian text kept as data

Besides the identifiers above, some Italian sentences stay, because they are values that the code reads or writes, not comments. Every comment and docstring of the code outside `analysis/frozen/` is in English. These sentences stay:

| where | what it is | why it stays |
|---|---|---|
| `analysis/configs/models/catalogue.yaml`: the free text of `source_cost`, `come`, `builder`, `executor`, `kwargs_inherited`, the notes inside `signature`, the strings of `cost_fit_s` and of the top-level sections (`campaign_axes`, `measured_shapes`, `model_of_cost`, `variant_without_names`, `name_free_measured_cost`) | where the cost of a candidate was measured, how a variant gets its form without names, how the constructor of a model is called | the plans of the launch and of the screening read them as values or copy them into their lines: they split `kwargs_inherited` on Italian words, copy `come` and `source_cost` into the lines of the plan, and write `model_of_cost` into the plan of the screening (`analysis/ros2_anomaly/orchestration/plan.py`, `plans/screening.py`). Translating them would change the plans. Since version 1.0.1 the notes of the entries (`note`, the notes and limits of `requirements`, the outcomes of the wave of 17 October and the other fields that no plan copies) are in English, with the references to unpublished documents and to people removed; the plan reads words in `note` and `builder` to classify a model, and every plan function that reads an entry gives the same result as with the Italian notes (`analysis/configs/models/catalogue.yaml`, checked entry by entry when they were translated) |
| `analysis/ros2/baseline_orchestrator/scenarios/*.yaml` | the names and the descriptions of the phases of the background scenarios | the scenarios are the files that ran during the recordings; the orchestrator reads them and writes the phases into `activity.json` of every run |
| `analysis/ros2_anomaly/injection/` and `analysis/robot/degrading_node_cpp/` | the verdicts and notes of the injectors: whether a fault took effect and why (for instance «la CPU del bersaglio e' scesa da … a …», the processor of the target fell from … to …), the reasons of a fallback, the safety refusals | they are written into the injection log of every run (`anomaly_log.json`, `degradation.activation`, `dummy_node.activation`), which the deposit holds; the tests and `robot/run_block.sh` match on several of them |
| `analysis/robot/cohabitation_sentinel.py`, `archive_block.sh`, `archive_session.sh` | the verdicts of the cohabitation sentinel (QUIETA quiet, SOSPETTA suspect, COABITATA cohabited, CONTAMINATA contaminated, INDECIDIBILE undecidable) and the text the archive scripts write into the notes of a block | they are written into `coabitazione.json` of every run and into the notes of the archived blocks; the tests match on the summary line |
| `analysis/robot/run_block.sh`, `run_session.sh` | values written into the manifests and the plan of a block (for instance the source of the wait, `attesa_fonte`) and the scenario that `run_session.sh` generates | they are part of the recorded block |
| `analysis/ros2_anomaly/orchestration/worker.py`, `analysis/ros2_anomaly/bench/s_B_lgbm.py` | the descriptions of the scores (`scalar`): «media dei punteggi di finestra dei due semi», the mean of the window scores of the two seeds, and «odds del massimo logit sui nodi», the odds of the largest logit over the nodes | it is written into the bench files of the launch, which the checks of the ported code compare byte for byte |
| `analysis/ros2_anomaly/evaluation/event_metrics.py` | `clean_from`: «test prima del guasto», the test before the fault | a value of the output of the event meter |
| the recorded sessions (`graph.json`, `node_pid_map.json`, `tombstones.json`) | the value of `clock_sorgente` (`clock_source` in the deposit): an Italian sentence on the local clock of the machine that ran the collector and on the clock of the robots of the study, two hours behind the analysis server | written into every recorded session by collector 2.1.2 and earlier; no reader parses it. From version 2.2.0 the collector writes a generic English statement instead |
| `analysis/frozen/` | the original code of the held-out runs | published as it ran, read-only ([frozen/README.md](https://github.com/collab-uniba/auscult/blob/v1.0.4/analysis/frozen/README.md)) |
