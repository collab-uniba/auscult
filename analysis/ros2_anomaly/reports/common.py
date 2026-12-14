"""Helpers shared by the generators: number formats, LaTeX escaping, intervals, the harmonic mean and the macro sheet."""

from __future__ import annotations

import hashlib
from pathlib import Path

from scipy.stats import beta as _beta, chi2 as _chi2


def sha256_of(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tex_escape(text: str) -> str:
    """Escape the three characters that occur in model names and configurations."""
    return text.replace("&", r"\&").replace("%", r"\%").replace("_", r"\_")


def number(x) -> str:
    """An integer without decimals, otherwise at most two decimals without trailing zeros."""
    x = float(x)
    return "%d" % round(x) if abs(x - round(x)) < 1e-9 else ("%.2f" % x).rstrip("0").rstrip(".")


def two_decimals_or_dash(x) -> str:
    return "--" if x is None or x != x else "%.2f" % float(x)


def clopper_pearson(x, n, alpha: float = 0.05) -> tuple[float, float]:
    """Exact interval of a share x out of n."""
    x, n = float(x), float(n)
    low = 0.0 if x <= 0 else float(_beta.ppf(alpha / 2, x, n - x + 1))
    high = 1.0 if x >= n else float(_beta.ppf(1 - alpha / 2, x + 1, n - x))
    return low, high


def garwood(events, hours, alpha: float = 0.05) -> tuple[float, float]:
    """Exact interval of a Poisson rate: events over hours."""
    events, hours = float(events), float(hours)
    low = 0.0 if events <= 0 else float(_chi2.ppf(alpha / 2, 2 * events)) / (2 * hours)
    high = float(_chi2.ppf(1 - alpha / 2, 2 * events + 2)) / (2 * hours)
    return low, high


def harmonic_mean_or_zero(values) -> float:
    """Harmonic mean of finite values; zero when one of them is zero or negative."""
    v = [float(x) for x in values]
    return 0.0 if min(v) <= 0 else len(v) / sum(1 / x for x in v)


class MacroSheet:
    """The macros of one file of numbers, each with the sentence that says where its value comes from."""

    def __init__(self) -> None:
        self.macros: list[str] = []
        self.sources: list[str] = []

    def put(self, name: str, value, source: str) -> None:
        assert name.isalpha() and not any(m.startswith(f"\\newcommand{{\\{name}}}") for m in self.macros), name
        self.macros.append(f"\\newcommand{{\\{name}}}{{{value}}}")
        self.sources.append(f"| `\\{name}` | {value} | {source} |")

    def tex(self) -> str:
        return "\n".join(self.macros) + "\n"

    def sources_markdown(self, title: str, introduction: str) -> str:
        return f"# {title}\n\n{introduction}\n\n| macro | value | source |\n|---|---|---|\n" + "\n".join(self.sources) + "\n"
