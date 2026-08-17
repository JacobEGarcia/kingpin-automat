# The Kingpin Automat

A fully robotic bowling house simulated in [MuJoCo](https://mujoco.org). Three
lanes, zero humans.

**[Site](https://jacobegarcia.github.io/kingpin-automat/)** ·
**[1-Bit Edition](https://jacobegarcia.github.io/kingpin-automat/kare.html)**

https://github.com/JacobEGarcia/kingpin-automat/raw/main/media/kingpin_demo.mp4

![the house](media/poster_house.jpg)

Gantry robots pick balls off the return tray, aim, wind up and throw hook
shots. Real pinsetter machinery sweeps deadwood and re-spots standing pins.
Balls ride an under-lane return back to the tray. A broadcast director cuts
between cameras with slow-motion pin impacts over a live scoreboard running
full ten-pin scoring.

---

## The physics that matters

**The ball hooks because of friction, not because it was told to.**

A real bowling lane is oiled for roughly the first two thirds and dry after
that. A ball thrown with side rotation slides through the oil with its spin
largely uncoupled from its path, then bites when it reaches the dry backend
and curves into the pocket. That is the whole sport.

`alley.py` builds the lane as two friction zones and lets that happen. The
throw injects linear velocity from the arm swing and rev spin at release; the
hook is what the solver does with it. Nothing scripts the curve.

The pins are assembled from primitive geoms with a real pin's mass
distribution, so they topple and spread rather than tipping like dominoes.
Machines are driven kinematically — exact choreography written into
`qpos`/`qvel` each tick — while the ball and pins stay pure physics. That
split keeps the machinery reliable without faking the part that should be
earned.

---

## Run it

```bash
pip install mujoco imageio imageio-ffmpeg pillow numpy

python run.py --video out/kingpin.mp4 --seconds 100   # broadcast render, 720p30
python run.py --live                                  # interactive viewer
python run.py --sim 120                               # headless soak + score report
python run.py --shot 8.1:out/impact.png               # still at a given sim time
python run.py --shot 8.1:out/impact.png:L0_deckcam    # ... from a named camera
```

Cameras: `house`, `dolly` (director-driven chase), and per lane
`L{i}_deckcam`, `L{i}_robocam`, `L{i}_lanecam`.

`--sim` runs headless with no renderer, plays a full game per lane, and prints
the scorecard. It is the regression check: if the state machines jam, the
throw physics drift, or scoring breaks, the soak reports it without anyone
watching a video.

---

## How it works

| File | Role |
|---|---|
| `alley.py` | Builds the MJCF procedurally — 60 ft lanes with the oil/dry friction split, gutters, kickbacks, pit, pins, gantry robots, pinsetter housings, ball returns, and PIL-generated textures |
| `machines.py` | Per-lane state machine: pickup → carry → windup → swing → ball physics → pit detection → under-lane return → pinsetter cycle. Includes a jam watchdog |
| `scoring.py` | Full ten-pin scoring including tenth-frame bonus balls |
| `director.py` | Priority-based shot selection (impact slow-mo > swing > ball chase > machinery > wide), mocap dolly camera, scoreboard HUD |
| `tools/throw_lab.py` | Launches balls directly for physics tuning — `--grid` sweeps, or `--one speed=8.2 yaw=0.5 y=-0.35 rev=-9` |
| `tools/pixel_art.py` | 1-bit assets for the alternate edition |

Roughly 1,750 lines of Python. No hand-authored XML — the entire model is
generated.

---

## Gallery

| | |
|---|---|
| ![swing](media/act_swing.jpg) | ![impact](media/act_impact.jpg) |
| ![sweep](media/act_sweep.jpg) | ![rack](media/act_rack.jpg) |

Left to right: a robot mid-swing, pin impact, the sweep bar clearing deadwood,
and a fresh rack being set.

---

## Notes

`out/` is gitignored — it holds the full-resolution 37 MB broadcast render and
full-size stills, all reproducible from the commands above. The web-sized
derivatives in `media/` are committed.

Related work: [robotics-rl-portfolio](https://github.com/JacobEGarcia/robotics-rl-portfolio)
(reinforcement learning, tendon modeling, and real-to-sim identification against
a physical Franka) and
[robotics-simulation-portfolio](https://github.com/JacobEGarcia/robotics-simulation-portfolio)
(simulation engineering, ROS2, regression infrastructure).

Jacob E. Garcia
