"""THE KINGPIN AUTOMAT — procedural MJCF builder for a fully robotic bowling house.

Coordinate system (per lane):
  +X down-lane (foul line at x=0, head pin at x=18.29), +Y left, +Z up.
  Lane i is centered at y = i * LANE_PITCH.
"""
import math
import os

import numpy as np

# ---------------------------------------------------------------- dimensions
LANE_PITCH = 2.75          # lane-to-lane spacing
LANE_HALF_W = 0.527        # 41.5" lane width / 2
GUTTER_W = 0.235
HEAD_PIN_X = 18.29         # 60 ft
ROW_DX = 0.3048 * math.sqrt(3) / 2   # 10.39" row spacing
PIN_DY = 0.1524            # half of 12" pin spacing
DECK_X0, DECK_X1 = 17.8, 19.42
PIT_X1 = 20.7
OIL_END_X = 13.0           # oiled (slick) lane ends here; dry backend after

BALL_R = 0.1085            # 8.5" ball
BALL_M = 6.35              # 14 lb

# robot geometry
BEAM_X = -0.95             # gantry beam x
TURRET_Z = 0.945           # swing pivot height
ARM_L = 0.80               # pivot -> ball centre when held
TRAY_Y = 1.00              # ball-return tray offset from lane centre
TRAY_BALL_X = -1.656       # ball rest position on tray (on the arm's reach circle)
TRAY_BALL_Z = 0.568

# pinsetter
RACK_TOP_Z = 1.55          # rack plate z when raised (qpos=0)
RACK_DOWN_DZ = -1.11       # slide travel to put pins on the deck
RACK_GRAB_DZ = -1.06       # slide travel to hover over standing pins
PIN_BASE_UNDER_PLATE = 0.438
SWEEP_HOME_X = 17.55
SWEEP_RUN_DX = 2.25        # push distance into the pit
SWEEP_UP_Z = 0.86          # bar centre height raised
SWEEP_DOWN_DZ = -0.675     # lower travel (bar bottom ends ~1cm over deck)

ACCENTS = [(0.90, 0.22, 0.25), (0.15, 0.75, 0.72), (0.98, 0.66, 0.12),
           (0.55, 0.40, 0.95), (0.35, 0.85, 0.30), (0.95, 0.35, 0.75)]
ROBOT_NAMES = ["STRIKEZILLA", "PIN-KY 3000", "THE DUDE MK-II",
               "GUTTERSNAKE", "TURKEYTRON", "MS. SPLITFIRE"]


def cam_xyaxes(pos, target, up=(0, 0, 1)):
    """MJCF camera xyaxes string for a camera at pos looking at target."""
    p, t = np.asarray(pos, float), np.asarray(target, float)
    f = t - p
    f /= np.linalg.norm(f)
    x = np.cross(f, np.asarray(up, float))
    x /= np.linalg.norm(x)
    y = np.cross(-f, x)                      # cam looks along -z, z = -f
    y /= np.linalg.norm(y)
    return ("{:.4f} {:.4f} {:.4f} {:.4f} {:.4f} {:.4f}"
            .format(x[0], x[1], x[2], y[0], y[1], y[2]))


def pin_spots(y0=0.0):
    """World (x, y) of the 10 pin spots for a lane centred at y0."""
    s = [(HEAD_PIN_X, 0.0),
         (HEAD_PIN_X + ROW_DX, +PIN_DY), (HEAD_PIN_X + ROW_DX, -PIN_DY),
         (HEAD_PIN_X + 2 * ROW_DX, +2 * PIN_DY), (HEAD_PIN_X + 2 * ROW_DX, 0.0),
         (HEAD_PIN_X + 2 * ROW_DX, -2 * PIN_DY),
         (HEAD_PIN_X + 3 * ROW_DX, +3 * PIN_DY), (HEAD_PIN_X + 3 * ROW_DX, +PIN_DY),
         (HEAD_PIN_X + 3 * ROW_DX, -PIN_DY), (HEAD_PIN_X + 3 * ROW_DX, -3 * PIN_DY)]
    return [(x, y + y0) for x, y in s]


# ---------------------------------------------------------------- textures
def _wood(im_w, im_h, rng, base=(200, 152, 96), dark=12):
    from PIL import Image, ImageDraw
    img = Image.new("RGB", (im_w, im_h), base)
    d = ImageDraw.Draw(img)
    boards = 39
    bh = im_h / boards
    for b in range(boards):
        tint = rng.integers(-dark, dark)
        col = tuple(int(np.clip(c + tint, 0, 255)) for c in base)
        d.rectangle([0, b * bh, im_w, (b + 1) * bh - 1], fill=col)
        for _ in range(im_w // 90):                      # grain streaks
            x0 = rng.integers(0, im_w); ln = rng.integers(30, 160)
            yy = b * bh + rng.integers(1, max(2, int(bh) - 1))
            g = tuple(int(np.clip(c - rng.integers(8, 26), 0, 255)) for c in col)
            d.line([x0, yy, x0 + ln, yy], fill=g, width=1)
        d.line([0, (b + 1) * bh - 1, im_w, (b + 1) * bh - 1],
               fill=tuple(int(c * 0.82) for c in col), width=1)
    return img, d


def make_lane_texture(path, rng):
    """Front lane section 0..OIL_END_X m. Baked: foul line, dots, arrows."""
    from PIL import Image
    im_w, im_h = 2600, 256
    img, d = _wood(im_w, im_h, rng)
    px = im_w / OIL_END_X                                # px per metre in x
    ymid = im_h / 2
    d.rectangle([0, 0, int(0.04 * px), im_h], fill=(165, 32, 34))   # foul line
    for yy in (-0.31, -0.155, 0.0, 0.155, 0.31):                    # approach dots
        cy = ymid + yy / 1.054 * im_h
        cx = 2.13 * px
        d.ellipse([cx - 5, cy - 5, cx + 5, cy + 5], fill=(60, 42, 30))
    for i, yy in enumerate((-0.405, -0.27, -0.135, 0.0, 0.135, 0.27, 0.405)):
        cx = (4.57 + (0.5 - abs(yy) / 0.81) * 1.4) * px             # arrow chevron
        cy = ymid + yy / 1.054 * im_h
        # long shafts so the arrows read down-lane even under foreshortening
        d.polygon([(cx + 70, cy), (cx + 18, cy - 10), (cx + 18, cy + 10)],
                  fill=(58, 38, 26))
        d.rectangle([cx - 40, cy - 4, cx + 22, cy + 4], fill=(58, 38, 26))
    img.save(path)


def make_backend_texture(path, rng):
    img, _ = _wood(1200, 256, rng, base=(196, 148, 92))
    img.save(path)


def make_deck_texture(path, rng):
    """Pin deck with the 10 spot markers baked in."""
    im_w, im_h = 512, 336
    img, d = _wood(im_w, im_h, rng, base=(96, 78, 62), dark=8)
    x0, x1 = DECK_X0, DECK_X1
    for sx, sy in pin_spots(0.0):
        cx = (sx - x0) / (x1 - x0) * im_w
        cy = im_h / 2 + sy / 1.054 * im_h
        d.ellipse([cx - 8, cy - 8, cx + 8, cy + 8], outline=(180, 60, 60), width=3)
    img.save(path)


def make_approach_texture(path, rng):
    img, _ = _wood(1400, 256, rng, base=(126, 96, 66), dark=10)
    img.save(path)


def _font(size):
    from PIL import ImageFont
    for name in ("bahnschrift.ttf", "arialbd.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype("C:/Windows/Fonts/" + name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def make_sign_texture(path, n_lanes):
    """Neon marquee that spans the back wall above the pin decks."""
    from PIL import Image, ImageDraw, ImageFilter
    im_w, im_h = 3072, 640
    img = Image.new("RGB", (im_w, im_h), (16, 14, 22))
    d = ImageDraw.Draw(img)
    for yy in range(0, im_h, 8):                        # subtle panel lines
        d.line([0, yy, im_w, yy], fill=(20, 18, 27))
    glow = Image.new("RGB", (im_w, im_h), (0, 0, 0))
    gd = ImageDraw.Draw(glow)
    f_big, f_small = _font(230), _font(80)
    msg = "KINGPIN AUTOMAT"
    tw = gd.textlength(msg, font=f_big)
    gd.text(((im_w - tw) / 2, 110), msg, font=f_big, fill=(255, 60, 90))
    sub = "* FULLY ROBOTIC TENPIN HOUSE *  EST. 2026  *  HUMANS WELCOME *"
    tw2 = gd.textlength(sub, font=f_small)
    gd.text(((im_w - tw2) / 2, 420), sub, font=f_small, fill=(80, 220, 255))
    blur = glow.filter(ImageFilter.GaussianBlur(18))
    from PIL import ImageChops
    img = ImageChops.add(img, blur)
    img = ImageChops.add(img, glow)
    # the sign wall is a box rotated euler 0 -90 0: its texture s-axis runs
    # vertically in the world, so pre-rotate the art to compensate
    img = img.transpose(Image.ROTATE_270)
    img.save(path)


def make_plate_texture(path, lane_idx, accent):
    from PIL import Image, ImageDraw
    im_w, im_h = 512, 256
    a = tuple(int(c * 255) for c in accent)
    img = Image.new("RGB", (im_w, im_h), (24, 22, 30))
    d = ImageDraw.Draw(img)
    d.rectangle([6, 6, im_w - 7, im_h - 7], outline=a, width=6)
    f = _font(150)
    msg = f"LANE {lane_idx + 1}"
    tw = d.textlength(msg, font=f)
    d.text(((im_w - tw) / 2, 46), msg, font=f, fill=a)
    img = img.transpose(Image.ROTATE_270)
    img.save(path)


def build_textures(assets_dir, n_lanes, seed=4):
    os.makedirs(assets_dir, exist_ok=True)
    rng = np.random.default_rng(seed)
    jobs = {"lane_wood.png": lambda p: make_lane_texture(p, rng),
            "backend_wood.png": lambda p: make_backend_texture(p, rng),
            "deck_wood.png": lambda p: make_deck_texture(p, rng),
            "approach_wood.png": lambda p: make_approach_texture(p, rng),
            "sign.png": lambda p: make_sign_texture(p, n_lanes)}
    for i in range(n_lanes):
        jobs[f"plate{i}.png"] = (lambda p, i=i:
                                 make_plate_texture(p, i, ACCENTS[i % len(ACCENTS)]))
    for name, fn in jobs.items():
        fn(os.path.join(assets_dir, name))


# ---------------------------------------------------------------- MJCF
def _pin_xml(lane, idx, x, y):
    n = f"L{lane}_pin{idx}"
    return f"""
    <body name="{n}" pos="{x:.4f} {y:.4f} 0.002">
      <freejoint name="{n}"/>
      <geom name="{n}_base" type="cylinder" size="0.026 0.010" pos="0 0 0.010"
            mass="0.35" material="pin_white" friction="0.35 0.005 0.0008" condim="6"/>
      <geom name="{n}_belly" type="sphere" size="0.0605" pos="0 0 0.115"
            mass="0.80" material="pin_white" friction="0.35 0.005 0.0008" condim="6"
            solref="0.008 0.42"/>
      <geom name="{n}_neck" type="capsule" fromto="0 0 0.165 0 0 0.275" size="0.030"
            mass="0.25" material="pin_white" friction="0.35 0.005 0.0008" condim="6"/>
      <geom name="{n}_head" type="sphere" size="0.0345" pos="0 0 0.325"
            mass="0.15" material="pin_white" friction="0.35 0.005 0.0008" condim="6"/>
      <geom type="capsule" fromto="0 0 0.03 0 0 0.085" size="0.0455" mass="0"
            material="pin_white" contype="0" conaffinity="0"/>
      <geom type="cylinder" size="0.0312 0.006" pos="0 0 0.232" mass="0"
            material="pin_stripe" contype="0" conaffinity="0"/>
      <geom type="cylinder" size="0.0308 0.006" pos="0 0 0.258" mass="0"
            material="pin_stripe" contype="0" conaffinity="0"/>
    </body>"""


def _robot_xml(lane, y0, accent):
    a = f"{accent[0]} {accent[1]} {accent[2]}"
    legs = ""
    for sy in (+1.16, -1.16):
        legs += f"""
    <geom type="cylinder" size="0.055 1.175" pos="{BEAM_X} {y0 + sy} 1.175"
          material="steel"/>
    <geom type="cylinder" size="0.075 0.035" pos="{BEAM_X} {y0 + sy} 0.03"
          material="dark"/>"""
    return f"""{legs}
    <geom type="box" size="0.06 1.24 0.06" pos="{BEAM_X} {y0} 2.36" material="steel"/>
    <geom type="box" size="0.045 1.20 0.012" pos="{BEAM_X} {y0} 2.295"
          rgba="{a} 1"/>
    <body name="L{lane}_carriage" pos="{BEAM_X} {y0} 2.36">
      <joint name="L{lane}_carriage" type="slide" axis="0 1 0" range="-1.1 1.1"/>
      <geom type="box" size="0.10 0.16 0.10" rgba="{a} 1" contype="0" conaffinity="0"/>
      <geom type="cylinder" size="0.045 0.7075" pos="0 0 -0.7075"
            material="steel" contype="0" conaffinity="0"/>
      <body name="L{lane}_turret" pos="0 0 {TURRET_Z - 2.36}">
        <joint name="L{lane}_turret" type="hinge" axis="0 0 1" range="-40 40"/>
        <geom type="sphere" size="0.095" material="dark" contype="0" conaffinity="0"/>
        <geom type="cylinder" size="0.099 0.018" pos="0 0 0.02" rgba="{a} 1"
              contype="0" conaffinity="0"/>
        <geom name="L{lane}_eye" type="sphere" size="0.030" pos="0.085 0 0.01"
              material="eye" contype="0" conaffinity="0"/>
        <body name="L{lane}_arm" pos="0 0 0">
          <joint name="L{lane}_arm" type="hinge" axis="0 1 0" range="-125 130"/>
          <geom type="capsule" fromto="0 0 0 0 0 -0.40" size="0.040" rgba="{a} 1"
                contype="0" conaffinity="0"/>
          <geom type="capsule" fromto="0 0 -0.40 0 0 -0.66" size="0.031"
                material="steel" contype="0" conaffinity="0"/>
          <geom type="sphere" size="0.052" pos="0 0 -0.40" material="dark"
                contype="0" conaffinity="0"/>
          <geom type="cylinder" size="0.075 0.014" pos="0 0 -0.706" material="dark"
                contype="0" conaffinity="0"/>
          <geom type="cylinder" size="0.058 0.006" pos="0 0 -0.723" material="eye"
                contype="0" conaffinity="0"/>
        </body>
      </body>
    </body>"""


def _pinsetter_xml(lane, y0, accent):
    a = f"{accent[0]} {accent[1]} {accent[2]}"
    cups = ""
    for sx, sy in pin_spots(0.0):
        cups += (f'\n      <geom type="cylinder" size="0.075 0.030" '
                 f'pos="{sx - 18.61:.4f} {sy:.4f} -0.045" material="dark" '
                 f'contype="0" conaffinity="0"/>')
    hx = 18.61                                    # housing centre x
    return f"""
    <geom type="box" size="0.015 0.90 0.44" pos="17.72 {y0} 1.46" material="housing"/>
    <geom type="box" size="0.015 0.90 0.44" pos="19.53 {y0} 1.46" material="housing"/>
    <geom type="box" size="0.92 0.015 0.44" pos="{hx} {y0 + 0.90} 1.46" material="housing"/>
    <geom type="box" size="0.92 0.015 0.44" pos="{hx} {y0 - 0.90} 1.46" material="housing"/>
    <geom type="box" size="0.92 0.90 0.015" pos="{hx} {y0} 1.905" material="housing"/>
    <geom type="box" size="0.005 0.86 0.055" pos="17.703 {y0} 1.13" rgba="{a} 1"
          contype="0" conaffinity="0"/>
    <geom type="box" size="0.005 0.36 0.18" pos="17.700 {y0} 1.56"
          material="plate{lane}" euler="0 -90 0" contype="0" conaffinity="0"/>
    <body name="L{lane}_rack" pos="{hx} {y0} {RACK_TOP_Z}">
      <joint name="L{lane}_rack" type="slide" axis="0 0 1" range="-1.3 0.1"/>
      <geom type="box" size="0.62 0.62 0.030" material="steel"
            contype="0" conaffinity="0"/>{cups}
    </body>
    <body name="L{lane}_sweepbase" pos="{SWEEP_HOME_X} {y0} {SWEEP_UP_Z}">
      <joint name="L{lane}_sweep_z" type="slide" axis="0 0 1" range="-0.75 0.1"/>
      <geom type="box" size="0.045 0.70 0.025" pos="0 0 0.21" material="steel"
            contype="0" conaffinity="0"/>
      <body name="L{lane}_sweep" pos="0 0 0">
        <joint name="L{lane}_sweep_x" type="slide" axis="1 0 0" range="-0.1 2.5"/>
        <geom name="L{lane}_sweepbar" type="box" size="0.030 0.76 0.175"
              material="sweep" friction="0.4 0.005 0.0001"/>
        <geom type="box" size="0.034 0.74 0.03" pos="0 0 -0.11" rgba="{a} 1"
              contype="0" conaffinity="0"/>
      </body>
    </body>"""


def _return_xml(lane, y0, accent):
    """Ball-return housing + tray rails near the robot."""
    a = f"{accent[0]} {accent[1]} {accent[2]}"
    ty = y0 + TRAY_Y
    rails = ""
    for sy in (+0.055, -0.055):
        rails += f"""
    <geom type="box" size="0.885 0.016 0.020" pos="-2.395 {ty + sy} 0.455"
          material="steel" friction="0.05 0.003 0.0002"/>"""
    return f"""{rails}
    <geom type="box" size="0.02 0.095 0.055" pos="-1.512 {ty} 0.445" material="dark"/>
    <geom type="box" size="0.885 0.012 0.045" pos="-2.395 {ty + 0.105} 0.435"
          material="dark"/>
    <geom type="box" size="0.885 0.012 0.045" pos="-2.395 {ty - 0.105} 0.435"
          material="dark"/>
    <geom type="box" size="0.185 0.16 0.02" pos="-3.175 {ty} 0.76" material="housing"/>
    <geom type="box" size="0.185 0.015 0.38" pos="-3.175 {ty + 0.145} 0.38"
          material="housing"/>
    <geom type="box" size="0.185 0.015 0.38" pos="-3.175 {ty - 0.145} 0.38"
          material="housing"/>
    <geom type="box" size="0.015 0.16 0.38" pos="-3.345 {ty} 0.38" material="housing"/>
    <geom type="box" size="0.012 0.14 0.012" pos="-3.00 {ty} 0.70" rgba="{a} 1"
          contype="0" conaffinity="0"/>"""


def _lane_xml(lane, y0, accent):
    a = f"{accent[0]} {accent[1]} {accent[2]}"
    parts = [f"\n    <!-- ===================== LANE {lane} ===================== -->"]
    # approach + lane surfaces (tops flush at z=0)
    parts.append(f"""
    <geom name="L{lane}_approach" type="box" size="2.3 1.373 0.075"
          pos="-2.3 {y0} -0.075" material="approach" friction="0.30 0.005 0.0001"/>
    <geom name="L{lane}_oil" type="box" size="{OIL_END_X / 2} {LANE_HALF_W} 0.075"
          pos="{OIL_END_X / 2} {y0} -0.075" material="lane"
          friction="0.04 0.004 0.00015"/>
    <geom name="L{lane}_dry" type="box" size="{(DECK_X0 - OIL_END_X) / 2} {LANE_HALF_W} 0.075"
          pos="{(OIL_END_X + DECK_X0) / 2} {y0} -0.075" material="backend"
          friction="0.23 0.004 0.0003"/>
    <geom name="L{lane}_deck" type="box" size="{(DECK_X1 - DECK_X0) / 2} {LANE_HALF_W} 0.075"
          pos="{(DECK_X0 + DECK_X1) / 2} {y0} -0.075" material="deck"
          friction="0.20 0.004 0.0003"/>""")
    # gutters: floor + outer kerb, running the whole lane length
    glen = DECK_X1 / 2
    for s in (+1, -1):
        gy = y0 + s * (LANE_HALF_W + GUTTER_W / 2)
        ky = y0 + s * (LANE_HALF_W + GUTTER_W + 0.02)
        parts.append(f"""
    <geom type="box" size="{glen} {GUTTER_W / 2} 0.035" pos="{glen} {gy} -0.12"
          material="gutter" friction="0.10 0.004 0.0002"/>
    <geom type="box" size="{glen} 0.02 0.0475" pos="{glen} {ky} -0.0475"
          material="gutter"/>""")
    # kickbacks flanking deck+pit, pit floor/walls, curtain
    for s in (+1, -1):
        parts.append(f"""
    <geom type="box" size="1.45 0.03 0.325" pos="19.25 {y0 + s * 0.812} 0.325"
          material="kick"/>""")
    parts.append(f"""
    <geom type="box" size="{(PIT_X1 - DECK_X1) / 2} 0.782 0.05"
          pos="{(DECK_X1 + PIT_X1) / 2} {y0} -0.50" material="pit"
          friction="0.6 0.01 0.001"/>
    <geom type="box" size="0.015 0.782 0.16" pos="{DECK_X1 + 0.015} {y0} -0.31"
          material="pit"/>
    <geom type="box" size="0.03 0.782 0.55" pos="{PIT_X1 + 0.03} {y0} 0.10"
          material="pit"/>
    <geom type="box" size="0.012 0.72 0.30" pos="20.42 {y0} 0.34" material="curtain"/>
    <geom type="box" size="0.66 0.782 0.02" pos="20.08 {y0} 0.625" material="kick"/>
    <light pos="{HEAD_PIN_X} {y0} 3.1" dir="0 0 -1" cutoff="42" exponent="8"
           diffuse="0.85 0.82 0.75" specular="0.35 0.35 0.32" castshadow="true"/>
    <light pos="-1.4 {y0} 3.2" dir="0.18 0 -1" cutoff="55" exponent="3"
           diffuse="0.75 0.72 0.68" specular="0.12 0.12 0.12" castshadow="false"/>
    <geom type="box" size="3.4 0.10 0.015" pos="9.6 {y0} 3.35" rgba="{a} 1"
          contype="0" conaffinity="0" material="emit"/>""")
    parts.append(_pinsetter_xml(lane, y0, accent))
    parts.append(_robot_xml(lane, y0, accent))
    parts.append(_return_xml(lane, y0, accent))
    # pins + ball
    for i, (sx, sy) in enumerate(pin_spots(y0)):
        parts.append(_pin_xml(lane, i, sx, sy))
    br, bg, bb = accent
    parts.append(f"""
    <body name="L{lane}_ball" pos="{TRAY_BALL_X} {y0 + TRAY_Y} {TRAY_BALL_Z}">
      <freejoint name="L{lane}_ball"/>
      <geom name="L{lane}_ballgeom" type="sphere" size="{BALL_R}" mass="{BALL_M}"
            rgba="{br * 0.85} {bg * 0.85} {bb * 0.85} 1" friction="0.03 0.006 0.00012"
            condim="6" material="ballmat"/>
    </body>""")
    # fixed cameras
    deck_p = (15.15, y0 - 1.95, 1.25)
    robo_p = (1.35, y0 + 1.60, 1.15)
    lane_p = (-3.7, y0 - 1.55, 2.0)
    parts.append(f"""
    <camera name="L{lane}_deckcam" mode="fixed" pos="{deck_p[0]} {deck_p[1]} {deck_p[2]}"
            xyaxes="{cam_xyaxes(deck_p, (18.62, y0, 0.22))}"/>
    <camera name="L{lane}_robocam" mode="fixed" pos="{robo_p[0]} {robo_p[1]} {robo_p[2]}"
            xyaxes="{cam_xyaxes(robo_p, (BEAM_X - 0.35, y0 + 0.35, 0.72))}"/>
    <camera name="L{lane}_lanecam" mode="fixed" pos="{lane_p[0]} {lane_p[1]} {lane_p[2]}"
            xyaxes="{cam_xyaxes(lane_p, (11.5, y0 - 0.15, 0.05))}"/>""")
    return "".join(parts)


def build_xml(n_lanes=3, assets_dir=None):
    here = os.path.dirname(os.path.abspath(__file__))
    if assets_dir is None:
        assets_dir = os.path.join(here, "assets")
    build_textures(assets_dir, n_lanes)
    y_mid = (n_lanes - 1) * LANE_PITCH / 2
    y_lo = -LANE_PITCH / 2 - 0.7
    y_hi = (n_lanes - 1) * LANE_PITCH + LANE_PITCH / 2 + 0.7
    all_half_y = (y_hi - y_lo) / 2
    lanes = "".join(_lane_xml(i, i * LANE_PITCH, ACCENTS[i % len(ACCENTS)])
                    for i in range(n_lanes))
    # deck caps between lanes (and outside the outer lanes)
    caps = ""
    for b in range(n_lanes + 1):
        yb = (b - 0.5) * LANE_PITCH
        caps += f"""
    <geom type="box" size="{DECK_X1 / 2} 0.594 0.075" pos="{DECK_X1 / 2} {yb} -0.075"
          material="cap"/>"""
    plates = "".join(
        f'\n  <texture name="plate{i}" type="2d" file="plate{i}.png"/>'
        f'\n  <material name="plate{i}" texture="plate{i}" specular="0.2" shininess="0.3"/>'
        for i in range(n_lanes))
    return f"""
<mujoco model="kingpin_automat">
  <compiler texturedir="{assets_dir}" angle="degree" autolimits="true"/>
  <option timestep="0.0005" integrator="implicitfast" cone="elliptic" impratio="8"/>
  <visual>
    <global offwidth="1920" offheight="1080"/>
    <quality shadowsize="4096" offsamples="8"/>
    <map znear="0.002" zfar="60" haze="0.2"/>
    <headlight ambient="0.16 0.16 0.19" diffuse="0.14 0.14 0.16" specular="0 0 0"/>
    <rgba haze="0.05 0.045 0.07 1"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.05 0.045 0.09"
             rgb2="0.02 0.02 0.03" width="64" height="64"/>
    <texture name="lane" type="2d" file="lane_wood.png"/>
    <texture name="backend" type="2d" file="backend_wood.png"/>
    <texture name="deck" type="2d" file="deck_wood.png"/>
    <texture name="approach" type="2d" file="approach_wood.png"/>
    <texture name="sign" type="2d" file="sign.png"/>{plates}
    <material name="lane" texture="lane" specular="0.75" shininess="0.7"
              reflectance="0.28"/>
    <material name="backend" texture="backend" specular="0.6" shininess="0.55"
              reflectance="0.18"/>
    <material name="deck" texture="deck" specular="0.4" shininess="0.4"/>
    <material name="approach" texture="approach" specular="0.35" shininess="0.35"
              reflectance="0.08"/>
    <material name="sign" texture="sign" emission="0.9" specular="0.1" shininess="0.1"/>
    <material name="pin_white" rgba="0.96 0.94 0.90 1" specular="0.55" shininess="0.6"/>
    <material name="pin_stripe" rgba="0.82 0.10 0.12 1" specular="0.5" shininess="0.6"/>
    <material name="ballmat" specular="0.9" shininess="0.85" rgba="1 1 1 1"/>
    <material name="steel" rgba="0.55 0.57 0.62 1" specular="0.7" shininess="0.75"/>
    <material name="dark" rgba="0.16 0.16 0.19 1" specular="0.4" shininess="0.5"/>
    <material name="housing" rgba="0.13 0.13 0.16 1" specular="0.3" shininess="0.4"/>
    <material name="sweep" rgba="0.82 0.83 0.86 1" specular="0.5" shininess="0.5"/>
    <material name="gutter" rgba="0.22 0.22 0.25 1" specular="0.5" shininess="0.6"/>
    <material name="kick" rgba="0.30 0.20 0.14 1" specular="0.3" shininess="0.3"/>
    <material name="pit" rgba="0.08 0.08 0.09 1" specular="0.1" shininess="0.1"/>
    <material name="curtain" rgba="0.32 0.08 0.10 1" specular="0.05" shininess="0.05"/>
    <material name="cap" rgba="0.24 0.23 0.27 1" specular="0.45" shininess="0.5"
              reflectance="0.05"/>
    <material name="wall" rgba="0.10 0.095 0.13 1" specular="0.25" shininess="0.3"/>
    <material name="emit" emission="1.0"/>
    <material name="eye" rgba="0.7 0.95 1.0 1" emission="0.8"/>
  </asset>
  <worldbody>
    <light directional="true" dir="0.35 0.1 -1" diffuse="0.22 0.21 0.24"
           specular="0.05 0.05 0.05" castshadow="false"/>
    <geom name="subfloor" type="box" size="13.01 {all_half_y + 0.6} 0.05"
          pos="6.41 {y_mid} -0.20" material="wall"/>
    <geom name="pit_apron" type="box" size="1.0 {all_half_y + 0.6} 0.05"
          pos="20.42 {y_mid} -0.65" material="pit"/>
    <geom name="catch_floor" type="box" size="15.5 {all_half_y + 2.0} 0.05"
          pos="7.3 {y_mid} -2.0" rgba="0 0 0 1"/>
    {caps}
    <geom name="backwall" type="box" size="0.02 {all_half_y + 0.6} 1.8"
          pos="-6.2 {y_mid} 1.75" material="wall"/>
    <geom name="sidewall_lo" type="box" size="13.9 0.02 1.9" pos="7.3 {y_lo - 0.55} 1.85"
          material="wall"/>
    <geom name="sidewall_hi" type="box" size="13.9 0.02 1.9" pos="7.3 {y_hi + 0.55} 1.85"
          material="wall"/>
    <geom name="ceiling" type="box" size="14.0 {all_half_y + 0.7} 0.02"
          pos="7.3 {y_mid} 3.55" material="wall" contype="0" conaffinity="0"/>
    <geom name="signwall" type="box" euler="0 -90 0"
          size="0.95 {all_half_y + 0.55} 0.012" pos="20.85 {y_mid} 2.45"
          material="sign"/>
    <camera name="house" mode="fixed" pos="-5.9 {y_mid} 3.05"
            xyaxes="0 -1 0 0.30 0 0.954"/>
    <body name="dollybody" mocap="true" pos="-4 {y_mid} 2">
      <camera name="dolly" mode="fixed" pos="0 0 0"/>
    </body>
    {lanes}
  </worldbody>
</mujoco>"""


def build_model(n_lanes=3):
    import mujoco
    xml = build_xml(n_lanes)
    return mujoco.MjModel.from_xml_string(xml)


if __name__ == "__main__":
    import mujoco
    m = build_model(3)
    print("compiled ok:", m.ngeom, "geoms,", m.nbody, "bodies,", m.njnt, "joints")
