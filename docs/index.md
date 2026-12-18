# Auscult

Auscult is a runtime monitor for gray failures in ROS 2-based robotic systems: a ROS 2 node that slows down while it keeps publishing, with nothing to say which node caused the delay. It has two components, and this site documents both:

- [**The collector**](collector/index.md) observes a running ROS 2 system and writes one row per node every ten seconds, joining the tracing events of each node with the resource counters of the process that hosts it.
- [**The analysis**](analysis/index.md) holds the detectors, which learn normal behavior from the rows and raise an alarm with a ranking of the nodes, the alarm methods, the evaluation of the paper, and the scripts and fault injectors with which the dataset was recorded.

The site is built from the folder `docs/` of the repository [collab-uniba/auscult](https://github.com/collab-uniba/auscult). The repository README gives the layout, the requirements and a quick start; `REPRODUCE.md`, at the root of the repository, maps every number, table and figure of the paper to its provenance and, where this release computes it, to its command, input and expected output.

## Words

The documentation uses the words of the paper. Where the code and the files of the deposit use another identifier, it is given here once:

| word of the paper | identifier in the code and in the deposit |
|---|---|
| session, from the startup of the operating system to its shutdown | `boot` |
| planted node, the C++ node of ours added to the application | `dummy node`, `degrading_node` |
| fault-free run, timed like a fault run with nothing injected | `sham`, `finta` |
| held-out sessions, whose telemetry was kept out of every fit and calibration | `test_boots`, sealed sessions and division test, `held_out` |
| randomly drawn targets, seven sessions of the TIAGo with targets drawn at random | `pilot` |
| startup trace, recorded while the ROS 2 stack restarts | creation session, `ponte` |
| calibrated thresholds | fixed thresholds, `fixed_thresholds` |
| gated thresholds | gate and scale, `gate_and_scale` |
| fixed reference window | first reference protocol, `P0` |
| sliding reference window | moving reference, `moving24` |
| the three classes: step, broken correlation, slow drift | `L1`, `L2`, `L3` in older modules, pages and command names (the Step detector was L1, the Broken Correlation detector L2, the Slow Drift evidence L3) |

The Italian identifiers that the code keeps from the recordings, such as the keys of the fault catalogues and the names of the output schema of the collector, are listed with their meaning in [Identifiers kept from the recordings](identifiers.md).

## Building the site

From the root of the repository, in the environment of the analysis with the packages of `analysis/requirements-docs.txt`:

```bash
analysis/.venv/bin/pip install --no-deps -r analysis/requirements-docs.txt
analysis/.venv/bin/python -m mkdocs build --strict
```

`mkdocs serve` serves the site locally instead of building it. Pages link to files outside this folder through the repository on GitHub, at the tag `v1.0.4`.
