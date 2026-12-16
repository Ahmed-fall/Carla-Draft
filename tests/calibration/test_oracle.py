import math

import pytest

from drivesplit.calibration.oracle import d_feas, exit_offset, oracle_separation


def test_d_feas_hand_values():
    assert d_feas(10.0, 1.5, 6.0, 5.0) == pytest.approx(21.25)
    assert d_feas(4.0, 1.5, 6.0, 5.0) == pytest.approx(6.0)


def test_d_feas_negative_speed_raises():
    with pytest.raises(ValueError):
        d_feas(-1.0, 1.5, 6.0, 5.0)


def test_exit_offset():
    assert exit_offset(2, 10, 10, 20) == pytest.approx(4.597, abs=1e-3)
    assert exit_offset(1, 10, 10, 20) == pytest.approx(-4.597, abs=1e-3)
    assert exit_offset(3, 10, 10, 20) == 0.0
    assert exit_offset(2, 0, 10, 20) == pytest.approx(10 + 20 - 10 * math.pi / 2, abs=1e-3)
    assert exit_offset(2, 0, 10, 20) == pytest.approx(14.292, abs=1e-3)
    assert exit_offset(2, 25, 10, 20) == 0.0


def test_exit_offset_unknown_command_raises():
    for c in (0, 4, 5, 6):
        with pytest.raises(ValueError):
            exit_offset(c, 10, 10, 20)


def test_oracle_separation_left_right():
    assert oracle_separation(1, 2, 10, 10, 20) == pytest.approx(9.194, abs=1e-3)


def test_d_feas_bad_decel_or_reaction_raises():
    for a in (0.0, -6.0):
        with pytest.raises(ValueError):
            d_feas(10.0, 1.5, a, 5.0)
    with pytest.raises(ValueError):
        d_feas(10.0, -0.1, 6.0, 5.0)
