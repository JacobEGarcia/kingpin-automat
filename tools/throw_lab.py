"""Throw physics lab: launch balls directly (no robot choreography) and report.

  python tools/throw_lab.py --one speed=8.2 yaw=1.2 y=-0.30 rev=30 skid=0.35
  python tools/throw_lab.py --grid            # coarse strike-parameter sweep
"""
import math
import os
import sys

import mujoco
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import alley
from alley import BALL_R, HEAD_PIN_X


def throw(m, d, speed, yaw_deg, y_rel, rev, skid, sim_s=4.5, trace=False):
    mujoco.mj_resetData(m, d)
    # machinery joints must be held parked (no controllers running here)
    park = []
    for jn, v in (("arm", math.radians(25)), ("carriage", 0.0), ("turret", 0.0),
                  ("rack", 0.0), ("sweep_z", 0.0), ("sweep_x", 0.0)):
        jj = m.joint(f"L0_{jn}")
        park.append((jj.qposadr[0], jj.dofadr[0], v))
    psi = math.radians(yaw_deg)
    bq = m.joint("L0_ball").qposadr[0]
    bv = m.joint("L0_ball").dofadr[0]
    # launch state matches the robot's release: bottom of swing at the gantry
    d.qpos[bq:bq + 3] = (alley.BEAM_X, y_rel, alley.TURRET_Z - alley.ARM_L)
    d.qpos[bq + 3:bq + 7] = (1, 0, 0, 0)
    d.qvel[bv:bv + 3] = (speed * math.cos(psi), speed * math.sin(psi), 0)
    w_roll = skid * speed / BALL_R
    dirx, diry = math.cos(psi), math.sin(psi)
    d.qvel[bv + 3:bv + 6] = (rev * dirx - w_roll * diry,
                             rev * diry + w_roll * dirx, 0)
    pins_q = [m.joint(f"L0_pin{k}").qposadr[0] for k in range(10)]
    spots = alley.pin_spots(0.0)
    stations = {6.0: None, 12.0: None, 15.0: None, 17.0: None, 18.29: None}
    n_steps = int(sim_s / m.opt.timestep)
    path = []
    for i in range(n_steps):
        for qa, da, v in park:
            d.qpos[qa] = v
            d.qvel[da] = 0.0
        mujoco.mj_step(m, d)
        x, y = d.qpos[bq], d.qpos[bq + 1]
        for sx in stations:
            if stations[sx] is None and x >= sx:
                stations[sx] = y
        if trace and i % 200 == 0:
            path.append((round(float(x), 2), round(float(y), 3)))
    standing = []
    for k, a in enumerate(pins_q):
        qx, qy = d.qpos[a + 4], d.qpos[a + 5]
        r_zz = 1 - 2 * (qx * qx + qy * qy)
        near = (abs(d.qpos[a] - spots[k][0]) < 0.30
                and abs(d.qpos[a + 1] - spots[k][1]) < 0.30)
        if r_zz > 0.766 and near and -0.05 < d.qpos[a + 2] < 0.15:
            standing.append(k + 1)
    return dict(standing=standing, n_down=10 - len(standing),
                stations={k: (round(v, 3) if v is not None else None)
                          for k, v in stations.items()},
                ball_xyz=[round(float(v), 3) for v in d.qpos[bq:bq + 3]],
                path=path)


def main():
    m = alley.build_model(1)
    d = mujoco.MjData(m)
    args = sys.argv[1:]
    if "--grid" in args:
        best = []
        for speed in (7.6, 8.2, 8.8):
            for yaw in (0.0, 0.8, 1.6, 2.4):
                for y in (-0.45, -0.30, -0.15):
                    for rev in (-35, -18, 0, 18, 35):
                        r = throw(m, d, speed, yaw, y, rev, 0.35)
                        pocket_y = r["stations"].get(18.29)
                        print(f"v={speed} yaw={yaw} y={y} rev={rev:+d} -> "
                              f"down={r['n_down']:2d} standing={r['standing']} "
                              f"y@pins={pocket_y}")
                        best.append((r["n_down"], speed, yaw, y, rev))
        best.sort(reverse=True)
        print("\nTOP 5:", best[:5])
    else:
        kv = dict(speed=8.2, yaw=1.2, y=-0.30, rev=30.0, skid=0.35)
        for a in args:
            if "=" in a:
                k, v = a.split("=")
                kv[k] = float(v)
        r = throw(m, d, kv["speed"], kv["yaw"], kv["y"], kv["rev"], kv["skid"],
                  trace="--trace" in args)
        print(r)


if __name__ == "__main__":
    main()
