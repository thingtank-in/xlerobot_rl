# Rendered head-camera frames

`head_hNN.png`: the XLeRobot scene's `head` camera (640x360, fovy 55, tilt 0.45 rad) with both balls lifted NN cm
above their rest position on the blades, rendered by MuJoCo with the full visuals. Ball centres in pixels (x, y),
from `Pinhole.pixel`, depth 0.33 m, apparent radius about 21 px:

| frame | left | right |
|---|---|---|
| h00 | (197, 125) | (483, 125) |
| h05 | (188, 71) | (495, 71) |
| h12 | out of frame (above) | out of frame |

Blade centres: left (199, 155), right (481, 155).
