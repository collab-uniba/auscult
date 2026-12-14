"""Tests of the instrument cost on synthetic cells.

The cells are built here: four cells of 720 samples with a known cost on the on arm, a drift that grows linearly from
cell to cell, bursts in the processor of the instrument (100 every tenth sample, 6 otherwise) and the three columns
of system memory. The expected values were computed on the same cells with the analysis that produced the figure of
the paper, and are compared at full precision where that analysis writes them (the table of the cells) and at its
printed precision elsewhere.
"""

from __future__ import annotations

import json

import pytest

from ros2_anomaly.instrument import cost

HEADER = ["t_iso", "cpu_total_pct", "cpu_instrument_pct", "cpu_background_pct", "cpu_rest_pct", "rss_instrument_mb",
          "rss_rest_mb", "written_mb", "mem_used_mb", "mem_available_mb", "mem_shared_mb", "n_proc"]
LABELS = ["01_off", "02_on", "03_on", "04_off"]


def synthetic_cells(folder, cost_pct=5.0, drift=7.8, n=720, system_memory=True, labels=LABELS):
    """Write the four sample files of one boot into `folder`."""
    folder.mkdir(parents=True, exist_ok=True)
    cols = HEADER if system_memory else [c for c in HEADER if not c.startswith("mem_")]
    for i, label in enumerate(labels):
        is_on = label.endswith("on")
        lines = ["# label=%s start=2000-01-01T00:%02d:00+00:00 period_s=1.0 n_cpu=16" % (label, 13 * i)
                 + (" mem_total_mb=15368.8" if system_memory else "") + "\n", "\t".join(cols) + "\n"]
        written = 0.0
        for j in range(n):
            burst = 100.0 if j % 10 == 0 else 6.0
            row = {
                "t_iso": "2000-01-01T00:%02d:%02d+00:00" % (13 * i + j // 60, j % 60),
                cols[1]: "%.1f" % (40.0 + drift * i + (cost_pct if is_on else 0.0) + 0.1 * (j % 5)),
                cols[2]: "%.1f" % (burst if is_on else 0.0),
                cols[3]: "%.1f" % (0.4 + 0.1 * (j % 3)),
                cols[4]: "%.1f" % (660.0 + 4.0 * i + (48.0 if is_on else 0.0) + 0.5 * (j % 4)),
                cols[5]: "%.1f" % (628.9 if is_on else 9.2),
                cols[6]: "%.1f" % (76400.0 + 0.3 * j if is_on else 10100.0 + 0.3 * j),
                cols[7]: "%.1f" % written,
            }
            if system_memory:
                row[cols[8]] = "%.1f" % (6166.0 + 70.0 * i + (184.0 if is_on else 0.0))
                row[cols[9]] = "%.1f" % (8960.0 - 70.0 * i - (760.0 if is_on else 0.0) - 0.1 * (j % 7))
                row[cols[10]] = "%.1f" % (603.9 if is_on else 27.8)
            row[cols[-1]] = "693"
            written += 2.5 if is_on else 0.1
            lines.append("\t".join(row[c] for c in cols) + "\n")
        (folder / f"sample_{label}.tsv").write_text("".join(lines), encoding="utf-8")
    return folder


@pytest.fixture
def boot(tmp_path):
    return cost.boot_cost(synthetic_cells(tmp_path / "boot"))


def test_cells_match_the_reference_analysis(boot):
    cells = {c["cell"]: c for c in boot["cells"]}
    assert list(cells) == LABELS
    expected = {  # cpu_total_pct median, mean, interquartile range; write rate and total
        "01_off": (40.2, 40.2, 0.19999999999999574, 5.990909090909091, 65.9),
        "02_on": (53.0, 53.0, 0.20000000000000284, 149.77272727272728, 1647.5),
        "03_on": (60.8, 60.8, 0.19999999999999574, 149.77272727272728, 1647.5),
        "04_off": (63.6, 63.6, 0.20000000000000284, 5.990909090909091, 65.9),
    }
    for label, (med, mean, iqr, rate, total) in expected.items():
        c = cells[label]
        assert c["n_samples"] == 660 and c["n_cpu"] == 16 and c["has_system_memory"] is True
        assert (c["cpu_total_pct_median"], c["cpu_total_pct_mean"], c["cpu_total_pct_iqr"]) == (med, mean, iqr)
        assert (c["written_mb_per_min"], c["written_mb_total"]) == (rate, total)
        assert c["mem_total_mb"] == 15368.8
    assert cells["02_on"]["cpu_instrument_pct_median"] == 6.0 and cells["02_on"]["cpu_instrument_pct_mean"] == 15.4
    assert cells["01_off"]["arm"] == "disabled" and cells["02_on"]["arm"] == "enabled"


def test_paired_contrast_cancels_a_linear_drift(boot):
    c = boot["contrasts"]["cpu_total_pct"]
    # cost 5 and a drift of 7.8 per cell: the raw contrasts are +12.8 and -2.8, the paired contrast is the cost
    assert c["cost_mean"] == pytest.approx(5.0, abs=1e-9) and c["cost_median"] == pytest.approx(5.0, abs=1e-9)
    assert "%+.2f" % c["drift_between_disabled_cells"] == "+23.40"
    assert "%+.2f %+.2f" % (c["drift_third"], c["raw_half_difference"]) == "+7.80 +7.80"
    assert "%+.2f %+.2f %.2f" % (c["first_half"], c["second_half"], c["half_difference"]) == "+5.00 +5.00 0.00"
    assert "%+.1f" % c["cost_mean_relative_pct"] == "+9.6"


def test_contrasts_of_the_other_columns(boot):
    got = {k: "%+.2f" % v["cost_median"] for k, v in boot["contrasts"].items()}
    assert got == {"cpu_total_pct": "+5.00", "cpu_rest_pct": "+48.00", "cpu_background_pct": "+0.00",
                   "rss_rest_mb": "+66300.00", "mem_shared_mb": "+576.10", "mem_available_mb": "-760.00",
                   "mem_used_mb": "+184.00", "written_mb_per_min": "+143.78"}
    assert "%+.2f" % boot["contrasts"]["written_mb_per_min"]["first_half"] == "+143.56"


def test_balance_of_the_processor(boot):
    b = boot["balance"]
    got = ["%+.1f" % b[k] for k in ("machine_cpu_points", "instrument_cpu_points", "stack_cpu_points",
                                    "parts_cpu_points", "unattributed_cpu_points")]
    assert got == ["+80.0", "+15.4", "+48.0", "+63.4", "+16.6"]
    assert "%.0f" % b["unattributed_share_pct"] == "21"


def test_instrument_direct_consumption(boot):
    d = boot["instrument_direct"]
    assert ("%.2f" % d["cpu_instrument_pct_median"]["enabled"], "%.2f" % d["cpu_instrument_pct_mean"]["enabled"]) == ("6.00", "15.40")
    assert ("%.2f" % d["rss_instrument_mb_mean"]["enabled"], "%.2f" % d["rss_instrument_mb_mean"]["disabled"]) == ("628.90", "9.20")


def test_sampler_without_system_memory(tmp_path):
    b = cost.boot_cost(synthetic_cells(tmp_path / "boot", system_memory=False))
    assert b["has_system_memory"] is False
    assert "mem_available_mb" not in b["contrasts"] and "%+.2f" % b["contrasts"]["cpu_total_pct"]["cost_mean"] == "+5.00"
    assert "memory is not measured here" in cost.report(b)
    assert cost.summary([b])["memory"] == []


def test_no_contrast_without_two_cells_per_arm(tmp_path):
    folder = synthetic_cells(tmp_path / "boot")
    (folder / "sample_04_off.tsv").unlink()
    b = cost.boot_cost(folder)
    assert b["contrast_computed"] is False and (b["n_enabled"], b["n_disabled"]) == (2, 1)
    assert "no contrast" in cost.report(b)


def test_discarded_samples(tmp_path):
    b = cost.boot_cost(synthetic_cells(tmp_path / "boot", n=50))
    assert all(c["n_samples"] == 0 for c in b["cells"]) and b["contrast_computed"] is False
    b = cost.boot_cost(synthetic_cells(tmp_path / "boot2"), discard=0)
    assert all(c["n_samples"] == 720 for c in b["cells"])


def test_summary_across_boots(tmp_path):
    boots = [cost.boot_cost(synthetic_cells(tmp_path / name, cost_pct=c, drift=d))
             for name, c, d in (("a", 5.0, 7.8), ("b", 4.0, -3.2), ("c", 6.0, 0.0))]
    s = cost.summary(boots)
    assert ["%+.2f" % v for v in s["machine_cost_pct_per_boot"]] == ["+5.00", "+4.00", "+6.00"]
    assert s["machine_cost_pct_median"] == pytest.approx(5.0, abs=1e-9)
    assert s["machine_cost_pct_range"] == pytest.approx(2.0, abs=1e-9)
    assert s["logical_cpus_median"] == pytest.approx(0.8, abs=1e-9)
    m = s["memory"][0]
    assert m["memory_cost_mb_median"] == pytest.approx(760.0, abs=1e-6)
    assert m["memory_cost_share_of_machine_median"] == pytest.approx(760.0 / 15368.8)
    assert m["shared_share_of_cost_median"] == pytest.approx(576.1 / 760.0)


def test_command_line(tmp_path, capsys):
    a = synthetic_cells(tmp_path / "a")
    b = synthetic_cells(tmp_path / "b", cost_pct=4.0, drift=-3.2)
    out = tmp_path / "out"
    assert cost.main([str(a), str(b), "--json", str(tmp_path / "cost.json"), "--cells-csv", str(out)]) == 0
    text = capsys.readouterr().out
    assert "== instrument cost, a" in text and "== across boots" in text
    js = json.loads((tmp_path / "cost.json").read_text())
    assert [x["folder"] for x in js["boots"]] == ["a", "b"]
    assert sorted(p.name for p in out.iterdir()) == ["a.cells.csv", "b.cells.csv"]
