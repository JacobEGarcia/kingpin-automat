"""Camera director + scoreboard HUD for the Kingpin Automat broadcast."""
import math

import mujoco
import numpy as np

import alley


def look_quat(eye, target, up=(0, 0, 1)):
    """Quaternion for a mocap camera body at eye looking at target."""
    f = np.asarray(target, float) - np.asarray(eye, float)
    f /= max(np.linalg.norm(f), 1e-9)
    x = np.cross(f, np.asarray(up, float))
    n = np.linalg.norm(x)
    if n < 1e-6:
        x = np.array([0.0, -1.0, 0.0])
        n = 1.0
    x /= n
    z = -f
    y = np.cross(z, x)
    y /= np.linalg.norm(y)
    mat = np.stack([x, y, z], axis=1).reshape(9)
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, mat)
    return q


class Director:
    def __init__(self, sim):
        self.sim = sim
        self.mocap_id = sim.model.body("dollybody").mocapid[0]
        self.shot = ("house", 1.0, "HOUSE CAM")
        self.shot_t0 = -10.0
        self.idle_flip = 0.0
        self.idle_lane = 0
        self.dolly_eye = np.array([-4.0, 0.0, 2.0])

    def _set_dolly(self, eye, target):
        d = self.sim.data
        self.dolly_eye += (np.asarray(eye) - self.dolly_eye) * 0.14
        d.mocap_pos[self.mocap_id] = self.dolly_eye
        d.mocap_quat[self.mocap_id] = look_quat(self.dolly_eye, target)

    def pick(self, t):
        """Returns (camera_name, slowmo_factor, label). Call once per frame."""
        lanes = self.sim.lanes
        infos = [ln.phase_info(t) for ln in lanes]

        # 1) impact slow-mo
        best = None
        for ln, inf in zip(lanes, infos):
            if inf["rolling"]:
                bx = inf["ball"][0]
                if bx > 16.55 and (ln.impact_t is None or t < ln.impact_t + 0.75):
                    if best is None or bx > best[1]:
                        best = (ln, bx)
        if best is not None:
            ln = best[0]
            self._hold(t, (f"L{ln.idx}_deckcam", 3.0,
                           f"LANE {ln.idx + 1} · PIN DECK · SLOW-MO"))
            return self.shot
        if self._held(t, 1.2):
            return self.shot

        # 2) swing
        for ln, inf in zip(lanes, infos):
            if inf["swing"]:
                self._hold(t, (f"L{ln.idx}_robocam", 1.0,
                               f"LANE {ln.idx + 1} · {ln.name}"))
                return self.shot
        # 3) ball chase
        for ln, inf in zip(lanes, infos):
            if inf["rolling"] and 1.0 < inf["ball"][0] <= 16.55:
                b = inf["ball"]
                eye = b + np.array([-2.5, -0.95, 0.95])
                tgt = b + np.array([2.6, 0.15, 0.0])
                self._set_dolly(eye, tgt)
                self._hold(t, ("dolly", 1.0, f"LANE {ln.idx + 1} · BALL CAM"))
                return self.shot
        # 4) pinsetter machinery
        for ln, inf in zip(lanes, infos):
            if inf["sweeping"]:
                self._hold(t, (f"L{ln.idx}_deckcam", 1.0,
                               f"LANE {ln.idx + 1} · PINSETTER"))
                return self.shot
        # 5) idle: alternate wide house and lane dolly drift
        if t > self.idle_flip:
            self.idle_flip = t + 6.5
            self.idle_lane = (self.idle_lane + 1) % (len(lanes) + 1)
        if self.idle_lane == len(lanes):
            self._hold(t, ("house", 1.0, "HOUSE CAM"))
        else:
            y0 = lanes[self.idle_lane].y0
            u = (t % 13.0) / 13.0
            eye = np.array([-4.6 + 1.2 * math.sin(u * 6.283), y0 - 1.6, 2.1])
            self._set_dolly(eye, (9.0, y0, 0.2))
            self._hold(t, ("dolly", 1.0, "HOUSE CAM"))
        return self.shot

    def _hold(self, t, shot):
        if shot[0] != self.shot[0] or shot[2] != self.shot[2]:
            self.shot_t0 = t
        self.shot = shot

    def _held(self, t, dur):
        return (t - self.shot_t0) < dur and self.shot[1] > 1.0


# ------------------------------------------------------------------- HUD
class Hud:
    def __init__(self, w, h):
        from PIL import ImageFont
        self.w, self.h = w, h
        self.fonts = {}
        for key, size in (("s", 15), ("m", 19), ("l", 40), ("xl", 54)):
            f = None
            for name in ("bahnschrift.ttf", "arialbd.ttf", "arial.ttf"):
                try:
                    f = ImageFont.truetype("C:/Windows/Fonts/" + name, size)
                    break
                except OSError:
                    continue
            self.fonts[key] = f or ImageFont.load_default()

    def paint(self, frame, sim, t, label, slowmo):
        from PIL import Image, ImageDraw
        img = Image.fromarray(frame)
        d = ImageDraw.Draw(img, "RGBA")
        fs, fm, fl = self.fonts["s"], self.fonts["m"], self.fonts["l"]

        # scoreboard (top-left)
        x0, y0 = 14, 12
        row_h, cell_w, name_w = 40, 30, 158
        d.rounded_rectangle(
            [x0 - 8, y0 - 8, x0 + name_w + 10 * cell_w + 64, y0 + row_h * len(sim.lanes)],
            8, fill=(8, 8, 14, 215))
        for i, ln in enumerate(sim.lanes):
            yy = y0 + i * row_h
            a = tuple(int(c * 255) for c in alley.ACCENTS[ln.idx % len(alley.ACCENTS)])
            d.rectangle([x0, yy + 6, x0 + 10, yy + 26], fill=a)
            d.text((x0 + 18, yy + 6), ln.name, font=fm, fill=(235, 235, 240))
            cells = ln.game.frame_cells()
            cx = x0 + name_w
            cur = ln.game.frame_number()
            for f, cell in enumerate(cells):
                box = [cx, yy + 4, cx + cell_w - 2, yy + 30]
                hot = (f + 1) == cur
                d.rectangle(box, outline=(a if hot else (90, 90, 105)),
                            width=2 if hot else 1)
                sym = "".join(cell).strip()
                if sym:
                    tw = d.textlength(sym, font=fs)
                    d.text((cx + (cell_w - 2 - tw) / 2, yy + 8), sym,
                           font=fs, fill=(250, 250, 250))
                cx += cell_w
            d.text((cx + 8, yy + 6), f"{ln.game.score():3d}", font=fm, fill=a)

        # banners (centre)
        by = self.h * 0.30
        for ln in sim.lanes:
            info = ln.phase_info(t)
            if info["banner"]:
                a = tuple(int(c * 255) for c in alley.ACCENTS[ln.idx % len(alley.ACCENTS)])
                text = f"LANE {ln.idx + 1}  ·  {info['banner'][0]}"
                tw = d.textlength(text, font=fl)
                pos = ((self.w - tw) / 2, by)
                d.text((pos[0] + 3, pos[1] + 3), text, font=fl, fill=(0, 0, 0, 200))
                d.text(pos, text, font=fl, fill=a)
                by += 52

        # shot label (bottom-right) + slow-mo badge
        tw = d.textlength(label, font=fm)
        d.rounded_rectangle([self.w - tw - 58, self.h - 46, self.w - 12, self.h - 12],
                            6, fill=(8, 8, 14, 175))
        d.ellipse([self.w - tw - 48, self.h - 36, self.w - tw - 34, self.h - 22],
                  fill=(220, 40, 45) if int(t * 2) % 2 == 0 else (120, 30, 32))
        d.text((self.w - tw - 26, self.h - 40), label, font=fm,
               fill=(235, 235, 240))
        if slowmo > 1.0:
            msg = f"SLOW-MO ×{slowmo:.0f}"
            tw = d.textlength(msg, font=fm)
            d.text(((self.w - tw) / 2, self.h - 52), msg, font=fm,
                   fill=(255, 210, 90))

        # marquee (bottom-left)
        d.text((16, self.h - 40), "KINGPIN AUTOMAT · fully robotic tenpin house",
               font=fs, fill=(160, 160, 175))
        return np.asarray(img)
