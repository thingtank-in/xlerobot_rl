import mujoco

from xlerobot_rl.robot import SCENE_BALANCE_XML, SO101_PADDLE_XML


def test_mjcf_files_ship_and_load():
    assert SO101_PADDLE_XML.exists()
    assert SCENE_BALANCE_XML.exists()
    model = mujoco.MjModel.from_xml_path(str(SCENE_BALANCE_XML))
    assert model.nu >= 5, "the five arm actuators"
    names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_CAMERA, i) for i in range(model.ncam)]
    assert "wrist" in names
