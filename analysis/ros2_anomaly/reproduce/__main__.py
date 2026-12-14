"""python -m ros2_anomaly.reproduce STAGE [options]: run one stage of the reproduction; `list` prints the stages."""

import sys

from ros2_anomaly.reproduce.stages import STAGES, available, run


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("list", "-h", "--help"):
        for s in STAGES:
            print(f"{s.name:<11} {'' if available(s) else '(not in this checkout) '}{s.does}")
        return 0
    return run(argv[0], argv[1:])


if __name__ == "__main__":
    sys.exit(main())
