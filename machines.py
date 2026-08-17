"""Lane machinery: bowler robot, pinsetter, ball return, and the state machine
that runs a full automated game on each lane.

Everything mechanical is driven kinematically (qpos/qvel written every step)
so the choreography is exact; pins and the rolling ball are pure physics.
"""
import math

import mujoco
import numpy as np

import alley
import scoring
from alley import (ARM_L, BEAM_X, HEAD_PIN_X, LANE_PITCH, RACK_DOWN_DZ,
                   RACK_GRAB_DZ, RACK_TOP_Z, SWEEP_DOWN_DZ, SWEEP_RUN_DX,
                   TRAY_Y, TURRET_Z, BALL_R)

PIN_HANG = 0.438            # pin base below rack plate when racked
DECK_EDGE_X = alley.DECK_X1

# strike-ball parameters (tuned via tools/throw_lab.py sweeps; strike window at
# the pins is ~5cm wide so robot precision is what sets the strike rate)
STRIKE = dict(speed=8.2, yaw_deg=-0.1, y_rel=-0.40, rev=-7.0, skid=0.35)
NOISE = dict(speed=0.05, yaw_deg=0.06, y_rel=0.008, rev=0.35)


def ease(u):
    u = min(max(u, 0.0), 1.0)
    return u * u * (3 - 2 * u)


def dease(u):
    if u <= 0.0 or u >= 1.0:
        return 0.0
    return 6 * u * (1 - u)


class Chan:
    """Piecewise cubic-eased keyframe channel for one joint."""

    def __init__(self, v0=0.0):
        self.keys = [(0.0, v0)]

    def plan(self, t_now, segs):
        """segs = [(duration, target), ...] starting from the current value."""
        v_now, _ = self.val(t_now)
        self.keys = [(t_now, v_now)]
        t = t_now
        for dur, target in segs:
            t += max(dur, 1e-6)
            self.keys.append((t, target))

    def hold(self, t_now, v):
        self.keys = [(t_now, v)]

    def val(self, t):
        ks = self.keys
        if t <= ks[0][0] or len(ks) == 1:
            return ks[0][1], 0.0
        for i in range(len(ks) - 1):
            t0, v0 = ks[i]
            t1, v1 = ks[i + 1]
            if t <= t1:
                T = t1 - t0
                u = (t - t0) / T
                return v0 + (v1 - v0) * ease(u), (v1 - v0) * dease(u) / T
        return ks[-1][1], 0.0

    def done(self, t):
        return t >= self.keys[-1][0]


class Lane:
    """One lane: robot + pinsetter + ball return + game logic."""

    def __init__(self, model, data, idx, seed=0, name=None):
        self.m, self.d = model, data
        self.idx = idx
        self.y0 = idx * LANE_PITCH
        self.rng = np.random.default_rng(1000 + seed * 97 + idx)
        self.name = name or alley.ROBOT_NAMES[idx % len(alley.ROBOT_NAMES)]
        self.game = scoring.Game()
        self.games_finished = []       # final scores of completed games
        self.stats = dict(throws=0, strikes=0, gutters=0, pins=0)

        j = lambda n: model.joint(f"L{idx}_{n}")
        self.j_carriage = j("carriage").qposadr[0], j("carriage").dofadr[0]
        self.j_turret = j("turret").qposadr[0], j("turret").dofadr[0]
        self.j_arm = j("arm").qposadr[0], j("arm").dofadr[0]
        self.j_rack = j("rack").qposadr[0], j("rack").dofadr[0]
        self.j_sweep_z = j("sweep_z").qposadr[0], j("sweep_z").dofadr[0]
        self.j_sweep_x = j("sweep_x").qposadr[0], j("sweep_x").dofadr[0]
        self.ball_q = j("ball").qposadr[0]
        self.ball_v = j("ball").dofadr[0]
        self.ball_geom = model.geom(f"L{idx}_ballgeom").id
        self.pin_q = np.array([j(f"pin{k}").qposadr[0] for k in range(10)])
        self.pin_v = np.array([j(f"pin{k}").dofadr[0] for k in range(10)])
        self.pin_geoms = [[model.geom(f"L{idx}_pin{k}_{p}").id
                           for p in ("base", "belly", "neck", "head")]
                          for k in range(10)]
        self.spots = np.array(alley.pin_spots(self.y0))

        self.ch = {n: Chan() for n in
                   ("carriage", "turret", "arm", "rack", "sweep_z", "sweep_x")}
        self.ch["arm"].hold(0, math.radians(25))

        self.state = "IDLE"
        self.t_state = 0.0
        self.state_deadline = 30.0
        self.start_delay = 0.8 + idx * 3.1

        # ball handling
        self.ball_mode = "free"        # free | held | transport
        self.ball_path = []            # [(t, xyz)] waypoints for transport
        self.hold_lerp = None          # (t0, t1, from_xyz) magnet grab blend
        self.prev_cup = None
        self.ball_ready = False        # resting on tray, ready for pickup
        # swing bookkeeping
        self.throw = dict(STRIKE)
        self.swing = None
        self.release_t = None
        self.impact_t = None
        self.first_ball_pins = 10
        self.was_gutter = False
        self.held_pins = {}            # pin -> (from_pos, from_quat)
        self.rack_hold = None
        self.banner = None             # (text, until_t) for the HUD
        self.watchdog_hits = 0

    # ------------------------------------------------------------ helpers
    def _set_joint(self, adr, v, vd):
        self.d.qpos[adr[0]] = v
        self.d.qvel[adr[1]] = vd

    def _drive_channels(self, t):
        for name, adr in (("carriage", self.j_carriage), ("turret", self.j_turret),
                          ("arm", self.j_arm), ("rack", self.j_rack),
                          ("sweep_z", self.j_sweep_z), ("sweep_x", self.j_sweep_x)):
            if name == "arm" and self.swing is not None:
                continue
            v, vd = self.ch[name].val(t)
            self._set_joint(adr, v, vd)

    def _ball_contact(self, on):
        self.m.geom_contype[self.ball_geom] = 1 if on else 0
        self.m.geom_conaffinity[self.ball_geom] = 1 if on else 0

    def _pin_contact(self, k, on):
        for g in self.pin_geoms[k]:
            self.m.geom_contype[g] = 1 if on else 0
            self.m.geom_conaffinity[g] = 1 if on else 0

    def ball_pos(self):
        return self.d.qpos[self.ball_q:self.ball_q + 3]

    def cup_pose(self, t):
        c, cd = self.ch["carriage"].val(t)
        psi, psid = self.ch["turret"].val(t)
        if self.swing is not None:
            phi, phid = self._swing_phi(t)
        else:
            phi, phid = self.ch["arm"].val(t)
        sp, cp = math.sin(phi), math.cos(phi)
        sy, cy = math.sin(psi), math.cos(psi)
        pos = np.array([BEAM_X - ARM_L * sp * cy,
                        self.y0 + c - ARM_L * sp * sy,
                        TURRET_Z - ARM_L * cp])
        vel = np.array([-ARM_L * cp * phid * cy + ARM_L * sp * sy * psid,
                        cd - ARM_L * cp * phid * sy - ARM_L * sp * cy * psid,
                        ARM_L * sp * phid])
        return pos, vel

    def pin_standing(self):
        """Bool[10]: upright, on its own deck, near its spot area."""
        q = self.d.qpos
        out = np.zeros(10, bool)
        for k in range(10):
            a = self.pin_q[k]
            x, y, z = q[a], q[a + 1], q[a + 2]
            qx, qy = q[a + 4], q[a + 5]
            r_zz = 1 - 2 * (qx * qx + qy * qy)
            near = (abs(x - self.spots[k, 0]) < 0.30
                    and abs(y - self.spots[k, 1]) < 0.30)
            out[k] = r_zz > 0.766 and near and -0.05 < z < 0.15
        return out

    def pins_quiet(self):
        v = self.d.qvel
        for k in range(10):
            a = self.pin_v[k]
            if np.abs(v[a:a + 6]).max() > 0.45:
                return False
        return True

    # ------------------------------------------------------------ states
    def goto(self, state):
        self.state = state
        self.t_state = 0.0
        self.state_deadline = {"ROLLING": 8.0, "SETTLE": 5.0}.get(state, 25.0)

    def update(self, t, dt):
        self.t_state += dt
        st = self.state
        if self.t_state > self.state_deadline:
            self._recover(t)
            return
        getattr(self, "_st_" + st.lower())(t)
        self._drive_channels(t)
        self._update_ball(t, dt)
        self._update_pins(t)

    # -- individual states ------------------------------------------------
    def _st_idle(self, t):
        if t >= self.start_delay:
            self._begin_throw(t)

    def _begin_throw(self, t):
        if self.game.over:                 # keep the finished sheet on the HUD
            self.game = scoring.Game()     # until the next throw actually starts
        need = self.game.pins_standing_before_roll()
        standing = int(self.pin_standing().sum())
        if need == 10 and standing < 10:
            self._start_fullset(t)
            return
        if not self.ball_ready:
            self.goto("WAIT_BALL")
            return
        self._aim()
        bx = float(self.ball_pos()[0])
        bx = min(max(bx, BEAM_X - ARM_L + 0.02), BEAM_X + ARM_L - 0.02)
        phi_pick = math.asin((BEAM_X - bx) / ARM_L)
        self.ch["carriage"].plan(t, [(1.1, TRAY_Y)])
        self.ch["turret"].plan(t, [(1.1, 0.0)])
        self.ch["arm"].plan(t, [(1.1, phi_pick)])
        self.goto("PICKUP")

    def _st_wait_ball(self, t):
        if self.ball_ready:
            self._begin_throw(t)

    def _st_pickup(self, t):
        if all(self.ch[c].done(t) for c in ("carriage", "turret", "arm")):
            self._ball_contact(False)
            self.ball_mode = "held"
            self.ball_ready = False
            self.hold_lerp = (t, t + 0.35, self.ball_pos().copy())
            self.prev_cup = None
            self.goto("GRAB")

    def _st_grab(self, t):
        if self.t_state > 0.4:
            self.ch["arm"].plan(t, [(0.7, math.radians(75))])
            self.goto("LIFT")

    def _st_lift(self, t):
        if self.ch["arm"].done(t):
            th = self.throw
            self.ch["carriage"].plan(t, [(1.15, th["y_rel"])])
            self.ch["turret"].plan(t, [(1.15, math.radians(th["yaw_deg"]))])
            self.goto("CARRY")

    def _st_carry(self, t):
        if self.ch["carriage"].done(t) and self.ch["turret"].done(t):
            self.ch["arm"].plan(t, [(0.55, math.radians(115))])
            self.goto("WINDUP")

    def _st_windup(self, t):
        if self.ch["arm"].done(t):
            phi0 = math.radians(115)
            omega = self.throw["speed"] / ARM_L
            alpha = omega * omega / (2 * phi0)
            self.swing = dict(t0=t, phi0=phi0, alpha=alpha, released=False,
                              omega=omega)
            self.goto("SWING")

    def _swing_phi(self, t):
        s = self.swing
        tau = max(t - s["t0"], 0.0)
        phi = s["phi0"] - 0.5 * s["alpha"] * tau * tau
        phid = -s["alpha"] * tau
        return phi, phid

    def _st_swing(self, t):
        s = self.swing
        phi, phid = self._swing_phi(t)
        if not s["released"] and phi <= 0.0:
            self._release_ball(t)                # exact phi=0 analytic release
            s["released"] = True
        if phi <= -1.62:
            self._set_joint(self.j_arm, phi, phid)
            self.swing = None
            self.ch["arm"].hold(t, phi)
            self.ch["arm"].plan(t, [(1.4, math.radians(25))])
            self.goto("ROLLING")
            return
        self._set_joint(self.j_arm, phi, phid)

    def _release_ball(self, t):
        th = self.throw
        psi = math.radians(th["yaw_deg"])
        v = th["speed"]
        vel = np.array([v * math.cos(psi), v * math.sin(psi), 0.0])
        # exact bottom-of-swing pose (phi = 0), independent of control-tick phase
        c, _ = self.ch["carriage"].val(t)
        pos = np.array([BEAM_X, self.y0 + c, TURRET_Z - ARM_L])
        q = self.d.qpos
        q[self.ball_q:self.ball_q + 3] = pos
        q[self.ball_q + 3:self.ball_q + 7] = (1, 0, 0, 0)
        w_roll = th["skid"] * v / BALL_R
        dirx, diry = math.cos(psi), math.sin(psi)
        omega = np.array([th["rev"] * dirx - w_roll * diry,
                          th["rev"] * diry + w_roll * dirx, 0.0])
        self.d.qvel[self.ball_v:self.ball_v + 3] = vel
        self.d.qvel[self.ball_v + 3:self.ball_v + 6] = omega
        self.ball_mode = "free"
        self._ball_contact(True)
        self.release_t = t
        self.impact_t = None
        self.stats["throws"] += 1
        self.first_ball_pins = int(self.pin_standing().sum())

    def _st_rolling(self, t):
        b = self.ball_pos()
        if self.impact_t is None and b[0] > HEAD_PIN_X - 0.30:
            self.impact_t = t
        if abs(b[1] - self.y0) > 0.55 and 1.0 < b[0] < DECK_EDGE_X:
            self.was_gutter = True
        if b[0] > DECK_EDGE_X + 0.05 and b[2] < -0.10:
            self._start_ball_return(t)
            self.goto("SETTLE")

    def _st_settle(self, t):
        if self.t_state > 1.1 and (self.pins_quiet() or self.t_state > 4.5):
            self._assess(t)

    def _assess(self, t):
        standing = self.pin_standing()
        n_stand = int(standing.sum())
        downed = max(0, self.first_ball_pins - n_stand)
        self.stats["pins"] += downed
        if self.was_gutter and downed == 0:
            self.stats["gutters"] += 1
        self.game.roll(downed)
        if downed == 10 and self.first_ball_pins == 10:
            self.stats["strikes"] += 1
            self.banner = ("STRIKE!", t + 2.5)
        elif n_stand == 0 and downed > 0 and self.first_ball_pins < 10:
            self.banner = ("SPARE!", t + 2.5)
        elif downed == 0:
            self.banner = ("GUTTER..." if self.was_gutter else "NO COUNT",
                           t + 2.0)
        self.was_gutter = False
        if self.game.over:
            score = self.game.score()
            self.games_finished.append(score)
            self.banner = (f"GAME: {score}", t + 3.5)
        fresh = self.game.pins_standing_before_roll() == 10 or self.game.over
        if fresh:                          # game reset is deferred to _begin_throw
            self._start_fullset(t, celebrate=downed == 10)
        else:
            self._start_respot(t)

    # -- pinsetter cycles -------------------------------------------------
    def _start_respot(self, t):
        self.ch["rack"].plan(t, [(1.0, RACK_GRAB_DZ)])
        self.goto("RESPOT_DOWN")

    def _st_respot_down(self, t):
        if self.ch["rack"].done(t):
            standing = self.pin_standing()
            self.held_pins = {}
            plate_z = RACK_TOP_Z + self.d.qpos[self.j_rack[0]]
            for k in range(10):
                if standing[k]:
                    a = self.pin_q[k]
                    q0 = self.d.qpos[a + 3:a + 7].copy()
                    if q0[0] < 0:              # hemisphere fix for the quat lerp
                        q0 = -q0
                    self.held_pins[k] = (self.d.qpos[a:a + 3].copy(), q0)
                    self._pin_contact(k, False)
            self.rack_hold = dict(t0=t, dur=0.9, mode="lift")
            self.ch["rack"].plan(t, [(0.9, -0.35)])
            self.goto("RESPOT_LIFT")

    def _st_respot_lift(self, t):
        if self.ch["rack"].done(t):
            self.ch["sweep_z"].plan(t, [(0.35, SWEEP_DOWN_DZ)])
            self.goto("SWEEP_DOWN")

    def _st_sweep_down(self, t):
        if self.ch["sweep_z"].done(t):
            self.ch["sweep_x"].plan(t, [(1.15, SWEEP_RUN_DX)])
            self.goto("SWEEP_RUN")

    def _st_sweep_run(self, t):
        if self.ch["sweep_x"].done(t):
            self.ch["sweep_z"].plan(t, [(0.35, 0.0)])
            self.goto("SWEEP_UP")

    def _st_sweep_up(self, t):
        if self.ch["sweep_z"].done(t):
            self.ch["sweep_x"].plan(t, [(0.8, 0.0)])
            if self.held_pins:                          # respot cycle
                # re-capture poses (now spot-aligned) so the new hold phase
                # lerps from where the pins actually are, not the grab pose
                for k in list(self.held_pins):
                    a = self.pin_q[k]
                    self.held_pins[k] = (self.d.qpos[a:a + 3].copy(),
                                         self.d.qpos[a + 3:a + 7].copy())
                self.ch["rack"].plan(t, [(0.9, RACK_DOWN_DZ)])
                self.rack_hold = dict(t0=t, dur=0.9, mode="place")
                self.goto("RESPOT_PLACE")
            else:                                       # fullset cycle
                self._rack_new_set(t)
                self.ch["rack"].plan(t, [(1.1, RACK_DOWN_DZ)])
                self.goto("FULLSET_PLACE")

    def _st_respot_place(self, t):
        if self.ch["rack"].done(t):
            self._release_pins(t)
            self.ch["rack"].plan(t, [(0.9, 0.0)])
            self.goto("RACK_UP")

    def _st_fullset_place(self, t):
        if self.ch["rack"].done(t):
            self._release_pins(t)
            self.ch["rack"].plan(t, [(1.0, 0.0)])
            self.goto("RACK_UP")

    def _st_rack_up(self, t):
        if self.ch["rack"].done(t):
            self._begin_throw(t)

    def _start_fullset(self, t, celebrate=False):
        self.held_pins = {}
        self.ch["sweep_z"].plan(t, [(0.35, SWEEP_DOWN_DZ)])
        if celebrate:
            self.ch["turret"].plan(t, [(0.25, 0.35), (0.25, -0.35), (0.25, 0.35),
                                       (0.25, -0.35), (0.3, 0.0)])
            self.ch["arm"].plan(t, [(0.3, math.radians(-60)),
                                    (0.3, math.radians(25)),
                                    (0.3, math.radians(-60)),
                                    (0.4, math.radians(25))])
        self.goto("SWEEP_DOWN")

    def _rack_new_set(self, t):
        """Teleport all 10 pins into the (raised, hidden) rack slots."""
        self.held_pins = {}
        plate_z = RACK_TOP_Z + self.d.qpos[self.j_rack[0]]
        for k in range(10):
            a = self.pin_q[k]
            self._pin_contact(k, False)
            self.d.qpos[a:a + 3] = (self.spots[k, 0], self.spots[k, 1],
                                    plate_z - PIN_HANG)
            self.d.qpos[a + 3:a + 7] = (1, 0, 0, 0)
            self.d.qvel[self.pin_v[k]:self.pin_v[k] + 6] = 0
            self.held_pins[k] = (self.d.qpos[a:a + 3].copy(),
                                 np.array([1.0, 0, 0, 0]))
        self.rack_hold = dict(t0=t, dur=1.1, mode="place")

    def _release_pins(self, t):
        for k in list(self.held_pins):
            a = self.pin_q[k]
            self.d.qpos[a:a + 3] = (self.spots[k, 0], self.spots[k, 1], 0.002)
            self.d.qpos[a + 3:a + 7] = (1, 0, 0, 0)
            self.d.qvel[self.pin_v[k]:self.pin_v[k] + 6] = 0
            self._pin_contact(k, True)
        self.held_pins = {}
        self.rack_hold = None

    def _update_pins(self, t):
        if not self.held_pins:
            return
        plate_z = RACK_TOP_Z + self.d.qpos[self.j_rack[0]]
        rh = self.rack_hold or dict(t0=t, dur=1.0)
        u = ease(min((t - rh["t0"]) / rh["dur"], 1.0)) if rh else 1.0
        for k, (p0, q0) in self.held_pins.items():
            a = self.pin_q[k]
            tx = p0[0] + (self.spots[k, 0] - p0[0]) * u
            ty = p0[1] + (self.spots[k, 1] - p0[1]) * u
            hang0 = p0[2]
            tz = plate_z - PIN_HANG
            # blend initial hang offset into canonical during the first lift
            if rh.get("mode") == "lift":
                z0_off = hang0 - (RACK_TOP_Z + RACK_GRAB_DZ - PIN_HANG)
                tz += z0_off * (1 - u)
            self.d.qpos[a:a + 3] = (tx, ty, tz)
            qq = q0 * (1 - u) + np.array([1.0, 0, 0, 0]) * u
            qq /= np.linalg.norm(qq)
            self.d.qpos[a + 3:a + 7] = qq
            self.d.qvel[self.pin_v[k]:self.pin_v[k] + 6] = 0

    # -- ball handling ----------------------------------------------------
    def _update_ball(self, t, dt):
        if self.ball_mode == "held":
            cup, cupv = self.cup_pose(t)
            target = cup.copy()
            if self.hold_lerp:
                t0, t1, p0 = self.hold_lerp
                if t >= t1:
                    self.hold_lerp = None
                else:
                    u = ease((t - t0) / (t1 - t0))
                    target = p0 + (cup - p0) * u
            q = self.d.qpos
            q[self.ball_q:self.ball_q + 3] = target
            q[self.ball_q + 3:self.ball_q + 7] = (1, 0, 0, 0)
            self.d.qvel[self.ball_v:self.ball_v + 3] = cupv
            self.d.qvel[self.ball_v + 3:self.ball_v + 6] = 0
        elif self.ball_mode == "transport":
            path = self.ball_path
            if t >= path[-1][0]:
                q = self.d.qpos
                q[self.ball_q:self.ball_q + 3] = path[-1][1]
                q[self.ball_q + 3:self.ball_q + 7] = (1, 0, 0, 0)
                self.d.qvel[self.ball_v:self.ball_v + 3] = (1.35, 0, 0)
                self.d.qvel[self.ball_v + 3:self.ball_v + 6] = 0
                self.ball_mode = "free"
                self._ball_contact(True)
            else:
                for i in range(len(path) - 1):
                    t0, p0 = path[i]
                    t1, p1 = path[i + 1]
                    if t <= t1:
                        u = ease((t - t0) / (t1 - t0))
                        pos = np.asarray(p0) + (np.asarray(p1) - np.asarray(p0)) * u
                        q = self.d.qpos
                        q[self.ball_q:self.ball_q + 3] = pos
                        self.d.qvel[self.ball_v:self.ball_v + 6] = 0
                        break
        else:
            # ball at rest near the tray stop -> ready for pickup
            if not self.ball_ready:
                b = self.ball_pos()
                v = self.d.qvel[self.ball_v:self.ball_v + 3]
                if (b[0] > -1.80 and b[0] < -1.45
                        and abs(b[1] - self.y0 - TRAY_Y) < 0.2
                        and b[2] > 0.35 and np.linalg.norm(v) < 0.12):
                    self.ball_ready = True

    def _start_ball_return(self, t):
        self._ball_contact(False)
        self.ball_mode = "transport"
        b = self.ball_pos().copy()
        ty = self.y0 + TRAY_Y
        self.ball_path = [
            (t, b),
            (t + 0.5, np.array([20.0, self.y0, -0.62])),
            (t + 2.3, np.array([-3.175, self.y0, -0.62])),
            (t + 2.9, np.array([-3.175, ty, -0.62])),
            (t + 3.5, np.array([-3.175, ty, 0.585])),
        ]

    # -- aiming -----------------------------------------------------------
    def _aim(self):
        need = self.game.pins_standing_before_roll()
        rng = self.rng
        if need == 10:
            th = dict(STRIKE)
        else:
            standing = self.pin_standing()
            ys = [self.spots[k, 1] - self.y0 for k in range(10) if standing[k]]
            xs = [self.spots[k, 0] for k in range(10) if standing[k]]
            y_t = float(np.mean(ys)) if ys else 0.0
            x_t = float(np.mean(xs)) if xs else HEAD_PIN_X
            # a low-rev ball still hooks left on the dry backend: bias the aim
            # right, more so for right-side targets (measured drift 4.5-10 cm)
            y_aim = y_t + (-0.07 + 0.03 * (y_t / 0.457))
            y_rel = min(max(y_aim * 0.4, -0.55), 0.55)
            yaw = math.degrees(math.atan2(y_aim - y_rel, x_t - BEAM_X))
            th = dict(speed=8.3, yaw_deg=yaw, y_rel=y_rel, rev=-2.0, skid=0.5)
        th["speed"] += rng.normal(0, NOISE["speed"])
        th["yaw_deg"] += rng.normal(0, NOISE["yaw_deg"])
        th["y_rel"] += rng.normal(0, NOISE["y_rel"])
        th["rev"] += rng.normal(0, NOISE["rev"])
        self.throw = th

    # -- recovery ---------------------------------------------------------
    def _recover(self, t):
        """Watchdog: something jammed. Reset ball to tray and set a fresh rack."""
        self.watchdog_hits += 1
        # keep the scorer consistent with the fresh physical rack we set below
        if self.game.pins_standing_before_roll() != 10:
            self.game.roll(0)
        self.swing = None
        self.ball_mode = "free"
        self._ball_contact(True)
        q = self.d.qpos
        ty = self.y0 + TRAY_Y
        q[self.ball_q:self.ball_q + 3] = (alley.TRAY_BALL_X, ty, 0.60)
        q[self.ball_q + 3:self.ball_q + 7] = (1, 0, 0, 0)
        self.d.qvel[self.ball_v:self.ball_v + 6] = 0
        self.ball_ready = False
        for c in self.ch.values():
            c.hold(t, c.val(t)[0])
        self.ch["arm"].plan(t, [(0.8, math.radians(25))])
        self.ch["rack"].plan(t, [(0.6, 0.0)])
        self.ch["sweep_z"].plan(t, [(0.4, 0.0)])
        self.ch["sweep_x"].plan(t, [(0.6, 0.0)])
        self._release_pins(t)
        self._start_fullset(t)

    # -- info for the director/HUD ---------------------------------------
    def phase_info(self, t):
        b = self.ball_pos()
        rolling = (self.state in ("ROLLING", "SETTLE") and self.ball_mode == "free"
                   and self.release_t is not None)
        return dict(state=self.state, ball=b.copy(), rolling=rolling,
                    swing=self.state in ("WINDUP", "SWING"),
                    sweeping=self.state.startswith(("SWEEP", "RESPOT", "FULLSET")),
                    banner=self.banner if self.banner and self.banner[1] > t else None)


class Sim:
    def __init__(self, n_lanes=3, seed=0):
        self.model = alley.build_model(n_lanes)
        self.data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, self.data)
        self.lanes = [Lane(self.model, self.data, i, seed=seed)
                      for i in range(n_lanes)]
        self.t = 0.0
        self.dt = self.model.opt.timestep
        self.ctrl_every = 4                    # control tick = 2ms
        self._ctrl_count = 0

    def step(self):
        if self._ctrl_count % self.ctrl_every == 0:
            dt_ctrl = self.dt * self.ctrl_every
            for lane in self.lanes:
                lane.update(self.t, dt_ctrl)
        self._ctrl_count += 1
        mujoco.mj_step(self.model, self.data)
        self.t += self.dt

    def step_to(self, t_target):
        while self.t < t_target:
            self.step()

    def report(self):
        lines = []
        for lane in self.lanes:
            g = lane.game
            s = lane.stats
            done = ", ".join(str(x) for x in lane.games_finished) or "none"
            lines.append(
                f"L{lane.idx + 1} {lane.name}: frame {g.frame_number()}, "
                f"score {g.score()}, throws {s['throws']}, strikes {s['strikes']}, "
                f"finished games [{done}], watchdog {lane.watchdog_hits}")
        return "\n".join(lines)
