"""The tests of the executor run in /tmp, which can be under the disk guard of the launch: the guard of the campaign disk
is set to zero here, and the helpers of the tests that run the executor set the guard of the local MLflow store to zero
(test_fixes_20261104b8.py, test_fixes_20261105a.py), so that no test depends on the free disk of the machine."""
import os

os.environ.setdefault("LAUNCH_DISK_GUARD_GB", "0")
os.environ.setdefault("LAUNCH_WITHOUT_MLFLOW_SERVICES", "1")   # The tests do not start the real server, sampler and copies
