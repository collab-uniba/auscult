# Data

No data file is tracked by git. The data of the paper is the deposit on Zenodo, DOI [10.5281/zenodo.25203650](https://doi.org/10.5281/zenodo.25203650), version 2.0.0, released under CC BY 4.0. It holds the aggregated rows (one row per node per ten-second window), the ground truth of every run, the topic graph of every run, the block and run tables (`blocks.tsv`, `runs.tsv`) and `MANIFEST.sha256`. The raw CTF traces are not in the deposit; they are available from the authors on request. The files of the deposit are restricted until the paper is accepted, while the record and its metadata are public: reviewers obtain access through the access link provided with the submission, or on request to the corresponding author.

The folders follow the Cookiecutter Data Science levels and are all ignored by git:

| folder | what goes there |
|---|---|
| `raw/` | the deposit, its development blocks unpacked as [REPRODUCE.md](../../REPRODUCE.md#what-you-need) says (or a link to it) |
| `interim/` | intermediate files of the stages |
| `processed/` | the launch datasets built from the deposit by `python -m ros2_anomaly.data.build_launch_dataset` |

The commands of [REPRODUCE.md](../../REPRODUCE.md) take these folders as options (`--data`, `--datasets`, `--out`), and REPRODUCE.md says which command reads which part of the deposit. The locations of the launch are found through `ros2_anomaly/config.py`: an environment variable `AUSCULT_*` or a local paths file (see `configs/paths.example.toml`).
