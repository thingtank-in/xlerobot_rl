# MakerMods XLeRobot meshes

The base and head shells of the [MakerMods XLeRobot](https://github.com/MakerMods/XLeRobot) (IKEA RÅSKOG cart, omniwheel
base plate, neck, arm mounts, pan and tilt shells), from the URDF package MakerMods publishes with the project
(`makermods-xlerobot-20260930`, Apache-2.0, [`LICENCE.txt`](LICENCE.txt)). The eight STL files are decimated copies: 18 MB
became 5.6 MB with `scripts/decimate_makermods.py`, which keeps every connected part (wheels, brackets) at 150 triangles or
more. They are in the URDF's `base_link` frame (x forward, y left, z up, origin on the floor), in metres; the head meshes are
in the same frame and `xlerobot_scene.py` offsets them into their links.

The arms are not here: `xlerobot_scene.py` uses the SO-101 paddle model in `../so101/` for both.
