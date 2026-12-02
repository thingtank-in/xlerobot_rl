import xlerobot_rl
from xlerobot_rl.robot import xlerobot_constants as xc
from xlerobot_rl.tasks import list_envs


def test_version_and_registry():
    assert xlerobot_rl.__version__
    assert list_envs() == []


def test_arms_are_distinct_buses():
    left, right = xc.ARMS["left"], xc.ARMS["right"]
    assert left.port != right.port
    assert left.bus_marker_id != right.bus_marker_id
    assert left.camera != right.camera


def test_raw_to_deg_matches_rust():
    # Same case as xlerobot_bus::calib tests: mid of 1000..3000 reads 0 deg.
    assert xc.raw_to_deg(2000, 1000, 3000) == 0.0
    assert abs(xc.raw_to_deg(3000, 1000, 3000) - 1000 * 360 / 4095) < 1e-9
