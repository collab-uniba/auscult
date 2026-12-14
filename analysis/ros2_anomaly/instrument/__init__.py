"""The instrument measured from outside: its cost on the machine it observes, and the length cap of a recording session.

`cost` reads the samples of a paired measurement (four cells with tracing off, on, on and off within one boot) and
computes the contrast that cancels a linear drift, per boot and across boots. `session_cap` reads the processor
clock of a long idle recording, the measurement behind the cap on the length of a block.
"""
