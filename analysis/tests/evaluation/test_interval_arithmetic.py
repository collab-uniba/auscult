"""The two arithmetics of the exact intervals: "from_alpha" (the default of the core) and "from_level" (the one of the
summary of the test boots). The expected values are hexadecimal floats: those of the default as the core computed them,
those of "from_level" as the code that produced the published summary computed them."""
import numpy as np
import pytest

from ros2_anomaly.evaluation import intervals as IV

# (successes, trials): ((low, high) from_alpha, (low, high) from_level)
CLOPPER_PEARSON = {
    (0, 10): (["0x0.0p+0", "0x1.3be6aa73f7f9ap-2"], ["0x0.0p+0", "0x1.3be6aa73f7f9ap-2"]),
    (3, 10): (["0x1.115d731dc0160p-4", "0x1.4e0e4cca611dcp-1"], ["0x1.115d731dc0162p-4", "0x1.4e0e4cca611dcp-1"]),
    (10, 10): (["0x1.620caac604032p-1", "0x1.0000000000000p+0"], ["0x1.620caac604032p-1", "0x1.0000000000000p+0"]),
    (7, 34): (["0x1.647073cff7535p-4", "0x1.8412be2f8f00dp-2"], ["0x1.647073cff7536p-4", "0x1.8412be2f8f00dp-2"]),
    (1, 2): (["0x1.9c314843b0372p-7", "0x1.f98f3adef13f2p-1"], ["0x1.9c314843b0378p-7", "0x1.f98f3adef13f2p-1"]),
    (33, 34): (["0x1.b186e667689a2p-1", "0x1.ff9e6f47e950ap-1"], ["0x1.b186e667689a2p-1", "0x1.ff9e6f47e950ap-1"]),
    (21, 21): (["0x1.ad849d065746bp-1", "0x1.0000000000000p+0"], ["0x1.ad849d065746bp-1", "0x1.0000000000000p+0"]),
    (12, 39): (["0x1.5c8fab692c240p-3", "0x1.e71ba4e6a41cbp-2"], ["0x1.5c8fab692c23ep-3", "0x1.e71ba4e6a41cbp-2"]),
    (5, 48): (["0x1.1c3f3c77c7e4bp-5", "0x1.d007f2e9be527p-3"], ["0x1.1c3f3c77c7e4cp-5", "0x1.d007f2e9be527p-3"]),
}
# (episodes, hours): ((low, high) from_alpha, (low, high) from_level)
GARWOOD = {
    (0, 3.5): (["0x0.0p+0", "0x1.0dd0afd4165bdp+0"], ["0x0.0p+0", "0x1.0dd0afd4165bdp+0"]),
    (1, 3.5): (["0x1.da10aaa826879p-8", "0x1.9786a2784d51fp+0"], ["0x1.da10aaa826880p-8", "0x1.9786a2784d51fp+0"]),
    (12, 41.7): (["0x1.3086ec7e612c4p-3", "0x1.015ebc51b8150p-1"], ["0x1.3086ec7e612c5p-3", "0x1.015ebc51b8150p-1"]),
    (250, 98.25): (["0x1.1e92f6f5f3af2p+1", "0x1.70ad1480c4844p+1"], ["0x1.1e92f6f5f3af2p+1", "0x1.70ad1480c4844p+1"]),
    (3, 0.37): (["0x1.ac0de1ba1e191p+0", "0x1.7b2015192b738p+4"], ["0x1.ac0de1ba1e192p+0", "0x1.7b2015192b738p+4"]),
    (7, 13.7): (["0x1.a4b76a0dde275p-3", "0x1.0d81069642164p+0"], ["0x1.a4b76a0dde27ap-3", "0x1.0d81069642164p+0"]),
    (59, 2.5): (["0x1.1f725560136bcp+4", "0x1.e71394c3c8feep+4"], ["0x1.1f725560136bdp+4", "0x1.e71394c3c8feep+4"]),
}


def hexes(pair):
    return [float(x).hex() for x in pair]


@pytest.mark.parametrize("case", sorted(CLOPPER_PEARSON))
def test_clopper_pearson_both_arithmetics(case):
    from_alpha, from_level = CLOPPER_PEARSON[case]
    assert hexes(IV.clopper_pearson(*case)) == list(from_alpha)
    assert hexes(IV.clopper_pearson(*case, arithmetic="from_alpha")) == list(from_alpha)
    assert hexes(IV.clopper_pearson(*case, arithmetic="from_level")) == list(from_level)


@pytest.mark.parametrize("case", sorted(GARWOOD))
def test_garwood_both_arithmetics(case):
    from_alpha, from_level = GARWOOD[case]
    assert hexes(IV.garwood(*case)) == list(from_alpha)
    assert hexes(IV.garwood(*case, arithmetic="from_alpha")) == list(from_alpha)
    assert hexes(IV.garwood(*case, arithmetic="from_level")) == list(from_level)


def test_the_two_arithmetics_differ_only_in_the_last_digits():
    cp = [np.subtract(IV.clopper_pearson(k, n), IV.clopper_pearson(k, n, arithmetic="from_level"))
          for n in range(1, 60) for k in range(n + 1)]
    gw = [np.subtract(IV.garwood(e, t), IV.garwood(e, t, arithmetic="from_level"))
          for e in range(60) for t in (0.37, 1.0, 2.5, 13.7, 41.3)]
    assert 0 < np.abs(cp).max() <= 2.3e-16
    assert 0 < np.abs(gw).max() <= 2.9e-14


def test_unknown_arithmetic():
    with pytest.raises(ValueError):
        IV.clopper_pearson(1, 2, arithmetic="other")
    with pytest.raises(ValueError):
        IV.garwood(1, 2.0, arithmetic="other")
