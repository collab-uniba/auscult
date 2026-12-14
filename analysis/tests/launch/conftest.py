"""The tests of the executor run in /tmp, which can be under the disk guard of the launch."""
import os

os.environ.setdefault("LAUNCH_DISK_GUARD_GB", "0")
os.environ.setdefault("LAUNCH_WITHOUT_MLFLOW_SERVICES", "1")   # The tests do not start the real server, sampler and copies
