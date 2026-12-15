from pathlib import Path

from setuptools import find_packages, setup

package_name = "baseline_orchestrator"


def _data_files():
    files = [
        ("share/ament_index/resource_index/packages",
         [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
    ]
    # Include every launch file and scenario YAML in the package share.
    for sub in ("launch", "scenarios", "config"):
        folder = Path(sub)
        if folder.is_dir():
            files.append((
                f"share/{package_name}/{sub}",
                [str(p) for p in folder.iterdir() if p.is_file()],
            ))
    return files


setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=_data_files(),
    install_requires=["setuptools", "pyyaml"],
    tests_require=["pytest"],
    zip_safe=True,
    maintainer="Michele De Carolis",
    maintainer_email="michele.decarolis@uniba.it",
    description=(
        "Scripted scenario runner for collecting varied baseline traces "
        "for the Step detector of the ros2_anomaly framework."
    ),
    license="MIT",
    entry_points={
        "console_scripts": [
            f"baseline_orchestrator = {package_name}.orchestrator_node:main",
        ],
    },
)
