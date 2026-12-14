# The collector

The collector records what every node of a running ROS 2 system does and writes one CSV row per node per ten-second window, with 43 columns, from the LTTng tracepoints of ROS 2 and the counters of the operating system. Its code is in `collector/` of the repository, and [its README](https://github.com/collab-uniba/auscult/blob/v1.0.0/collector/README.md) gives the requirements, how to record and decode a session, the cost of the instrument, its limits and the known issues. Paths written in code font on these pages are relative to `collector/`.

- [Documentation](DOCUMENTATION.md): the 43 columns, the formats of the output and how every column is computed.
- [The creation session](CREATION_SESSION.md): the startup trace of the paper, step by step.
- [Tracing on a TIAGo Pro](TRACING_SETUP_TIAGO.md): enabling the tracing of ROS 2 on a PAL robot, and how to undo it.
- [Simulation and robot](SIM_VS_REAL.md): what differs between the simulation and the physical robots.
