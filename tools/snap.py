"""Quick camera snapshots for layout checking: python tools/snap.py [outdir]"""
import os
import sys

import imageio.v2 as imageio
import mujoco

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import alley

out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "out")
os.makedirs(out, exist_ok=True)

m = alley.build_model(3)
d = mujoco.MjData(m)
mujoco.mj_forward(m, d)
r = mujoco.Renderer(m, 720, 1280)
cams = ["house", "L0_deckcam", "L0_robocam", "L0_lanecam", "L1_deckcam"]
for c in cams:
    r.update_scene(d, camera=c)
    imageio.imwrite(os.path.join(out, f"snap_{c}.png"), r.render())
    print("wrote", f"snap_{c}.png")
