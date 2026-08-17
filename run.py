"""THE KINGPIN AUTOMAT — fully robotic bowling house in MuJoCo.

  python run.py --video out/kingpin.mp4 --seconds 100     render broadcast video
  python run.py --sim 120                                 headless soak + report
  python run.py --shot 25:out/still.png                   still at sim-time 25s
  python run.py --shot 25:out/still.png:L0_deckcam        ... from a named camera
  python run.py --live                                    interactive viewer
"""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import machines
from director import Director, Hud


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default=None)
    ap.add_argument("--seconds", type=float, default=100.0)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--lanes", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sim", type=float, default=None)
    ap.add_argument("--shot", action="append", default=[])
    ap.add_argument("--live", action="store_true")
    args = ap.parse_args()

    sim = machines.Sim(n_lanes=args.lanes, seed=args.seed)

    if args.sim is not None:
        t0 = time.time()
        report_every = max(10.0, args.sim / 10)
        next_rep = report_every
        while sim.t < args.sim:
            sim.step()
            if sim.t >= next_rep:
                print(f"[{sim.t:7.1f}s sim] " + " | ".join(
                    f"L{l.idx + 1}:{l.state}" for l in sim.lanes), flush=True)
                next_rep += report_every
        print(f"\nsimulated {args.sim}s in {time.time() - t0:.1f}s wall")
        print(sim.report())
        return

    if args.shot:
        import imageio.v2 as imageio
        import mujoco
        r = mujoco.Renderer(sim.model, args.height, args.width)
        director = Director(sim)
        hud = Hud(args.width, args.height)
        shots = []
        for s in args.shot:
            t_str, rest = s.split(":", 1)
            cam = None
            if ":" in rest:                       # trailing :camera (no path chars)
                head, tail = rest.rsplit(":", 1)
                if tail and not any(c in tail for c in "\\/.") and len(tail) > 1:
                    rest, cam = head, tail
            shots.append((float(t_str), rest, cam))
        shots.sort()
        for t_shot, path, cam in shots:
            while sim.t < t_shot:             # same 30Hz director cadence as video
                director.pick(sim.t)
                sim.step_to(min(t_shot, sim.t + 1 / 30.0))
            shot_cam, slowmo, label = director.pick(sim.t)
            use = cam or shot_cam
            if cam:
                label = cam
            r.update_scene(sim.data, camera=use)
            frame = hud.paint(r.render(), sim, sim.t, label, slowmo)
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
            imageio.imwrite(path, frame)
            print("wrote", path, f"(t={sim.t:.1f}s cam={use})")
        r.close()
        return

    if args.live:
        import mujoco.viewer
        with mujoco.viewer.launch_passive(sim.model, sim.data) as v:
            t_wall = time.time()
            while v.is_running():
                sim.step_to(sim.t + 1 / 60)
                v.sync()
                lag = sim.t - (time.time() - t_wall)
                if lag > 0:
                    time.sleep(min(lag, 0.05))
        print(sim.report())
        return

    # ---------------------------------------------------------------- video
    import imageio.v2 as imageio
    import mujoco
    out = args.video or os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                     "out", "kingpin.mp4")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    r = mujoco.Renderer(sim.model, args.height, args.width)
    director = Director(sim)
    hud = Hud(args.width, args.height)
    n_frames = int(args.seconds * args.fps)
    t0 = time.time()
    try:
        with imageio.get_writer(out, fps=args.fps, codec="libx264",
                                quality=8) as writer:
            for f in range(n_frames):
                cam, slowmo, label = director.pick(sim.t)
                sim.step_to(sim.t + (1.0 / args.fps) / slowmo)
                r.update_scene(sim.data, camera=cam)
                frame = hud.paint(r.render(), sim, sim.t, label, slowmo)
                writer.append_data(frame)
                if f % (args.fps * 10) == 0:
                    print(f"frame {f}/{n_frames}  sim_t={sim.t:6.1f}s  "
                          f"wall={time.time() - t0:5.0f}s", flush=True)
    finally:
        r.close()
    print(f"\nwrote {out} ({n_frames} frames) in {time.time() - t0:.0f}s wall")
    print(sim.report())


if __name__ == "__main__":
    main()
