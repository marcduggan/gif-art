import argparse, colorsys, math, random, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

JULIA_PRESETS = {
    "spiral": (-0.7, 0.27015), "dragon": (-0.8, 0.156), "dendrite": (0.0, 1.0),
    "rabbit": (-0.123, 0.745), "siegel": (-0.391, -0.587), "galaxy": (0.285, 0.01), "snowflake": (-0.4, 0.6),
}
MANDELBROT_PRESETS = {
    "overview": (-0.5, 0.0), "seahorse": (-0.743643887037151, 0.131825904205330),
    "elephant": (0.281717921930775, 0.5771052841488505), "triple-spiral": (-0.088, 0.654), "mini-brot": (-1.7497591451303665, 0.0),
}
MATH_PRESETS = {
    "ripples": ("sin(r * 20 - t)", "cos(r * 20 - t)", "0"),
    "spiral": ("sin(theta * 5 + r * 10 - t)", "cos(theta * 5 - t)", "sin(r * 5)"),
    "plasma": ("sin(x * 6 + t)", "sin(y * 6 + t)", "sin((x + y) * 6 + t)"),
    "vortex": ("cos(theta * 3 + sin(r * 8 - t))", "sin(theta * 3 - t)", "cos(r * 10 + t)"),
}
HARMONIC_PRESETS = {
    "lissajous-knot": ("lissajous", 3.0, 4.0, 1.0, 0.35, 0.75, 1),
    "lissajous-crown": ("lissajous", 5.0, 6.0, 1.0, 0.35, 0.75, 1),
    "spiro-flower": ("hypotrochoid", 3.0, 4.0, 1.0, 0.35, 0.85, 7),
    "spiro-star": ("hypotrochoid", 3.0, 4.0, 1.0, 0.28, 0.90, 7),
    "spiro-lace": ("epitrochoid", 3.0, 4.0, 1.0, 0.22, 0.65, 11),
}
MANDALA_PRESETS = {
    "lotus": (8, 5, 0.45, 1.0, "neon"),
    "sacred": (12, 6, 0.30, 1.5, "gold"),
    "starburst": (16, 4, 0.60, 2.0, "rainbow"),
    "prism": (6, 7, 0.40, 1.0, "sunset"),
}
SHAPE_CHOICES = ["circle", "square", "triangle", "diamond", "pentagon", "hexagon", "star"]
SHAPE_BG_CHOICES = [
    "solid", "gradient", "starfield", "grid", "ripples", "stripes", "checkerboard", "plasma",
    "vortex", "tunnel", "sunburst", "waves", "polka", "matrix", "aurora", "interference",
]

def _parse_hex_color(hex_str):
    c = hex_str.lstrip("#")
    if len(c) == 3:
        c = "".join(ch * 2 for ch in c)
    return tuple(int(c[i:i+2], 16) for i in (0, 2, 4))

def post_process_frames(frames, args):
    if not frames:
        return frames
    out_frames = frames
    if args.trail > 0:
        decay = float(np.clip(args.trail, 0.05, 0.92))
        keep = 1.0 - decay
        acc = np.asarray(out_frames[0], dtype=np.float32)
        blended = []
        for img in out_frames:
            acc = np.asarray(img, dtype=np.float32) * keep + acc * decay
            blended.append(Image.fromarray(np.clip(acc, 0, 255).astype(np.uint8), mode="RGB"))
        out_frames = blended
    if args.mirror != "none":
        mirrored = []
        for img in out_frames:
            arr = np.asarray(img).copy()
            h, w, _ = arr.shape
            if args.mirror in ("horizontal", "quad"):
                hw = w // 2
                arr[:, w - hw:] = arr[:, :hw][:, ::-1]
            if args.mirror in ("vertical", "quad"):
                hh = h // 2
                arr[h - hh:, :] = arr[:hh, :][::-1, :]
            mirrored.append(Image.fromarray(arr, mode="RGB"))
        out_frames = mirrored
    if args.retro > 1:
        factor = max(2, int(args.retro))
        retro_frames = []
        for img in out_frames:
            w, h = img.size
            low = img.resize((max(8, w // factor), max(8, h // factor)), resample=Image.Resampling.BILINEAR)
            q = low.quantize(colors=16, method=Image.Quantize.MEDIANCUT).convert("RGB")
            retro_frames.append(q.resize((w, h), resample=Image.Resampling.NEAREST))
        out_frames = retro_frames
    if args.ping_pong and len(out_frames) > 2:
        out_frames = out_frames + out_frames[-2:0:-1]
    return out_frames

def save_gif(frames, args):
    final = post_process_frames(frames, args)
    final[0].save(args.output, save_all=True, append_images=final[1:], duration=max(1, int(1000 / args.fps)), loop=0)
    print(f"Saved '{args.output}' ({final[0].width}x{final[0].height}, {len(final)} frames @ {args.fps} FPS)")

def run_math_effect(args):
    n = max(1, int(args.fps * args.duration))
    dr, dg, db = MATH_PRESETS[args.preset] if args.preset else ("sin(x * 10 + t)", "cos(y * 10 + t)", "sin(r * 15 - t)")
    re, ge, be = args.red or dr, args.green or dg, args.blue or db
    x, y = np.meshgrid(np.linspace(-1, 1, args.width), np.linspace(-1, 1, args.height))
    env = {"x": x, "y": y, "r": np.sqrt(x**2 + y**2), "theta": np.arctan2(y, x),
           "sin": np.sin, "cos": np.cos, "tan": np.tan, "sqrt": np.sqrt, "abs": np.abs, "exp": np.exp, "pi": np.pi}
    to_u8 = lambda a: np.clip((np.broadcast_to(a, (args.height, args.width)) + 1) * 127.5, 0, 255).astype(np.uint8)
    frames = []
    for i in range(n):
        env["t"] = (i / n) * 2 * np.pi
        rgb = np.stack([to_u8(eval(re, {"__builtins__": None}, env)),
                        to_u8(eval(ge, {"__builtins__": None}, env)),
                        to_u8(eval(be, {"__builtins__": None}, env))], axis=-1)
        frames.append(Image.fromarray(rgb, mode="RGB"))
    save_gif(frames, args)

def _poly_pts(cx, cy, r, sides, rot=-90):
    return [(cx + r * math.cos(math.radians(rot + (360 / sides) * s)),
             cy + r * math.sin(math.radians(rot + (360 / sides) * s))) for s in range(sides)]

def _star_pts(cx, cy, r_out, r_in, pts=5, rot=-90):
    tot = pts * 2
    return [(cx + (r_out if v % 2 == 0 else r_in) * math.cos(math.radians(rot + (360 / tot) * v)),
             cy + (r_out if v % 2 == 0 else r_in) * math.sin(math.radians(rot + (360 / tot) * v))) for v in range(tot)]

def _render_shape_bg(w, h, prog, eff, c1, c2, stars):
    if eff == "solid":
        return Image.new("RGB", (w, h), color=tuple(c1.astype(int)))
    gx, gy = np.meshgrid(np.linspace(-1.0, 1.0, w, dtype=np.float32), np.linspace(-1.0, 1.0, h, dtype=np.float32))
    ph = prog * 2.0 * np.pi
    if eff == "starfield":
        img = Image.new("RGB", (w, h), color=tuple(c1.astype(int)))
        d = ImageDraw.Draw(img)
        sc = tuple(c2.astype(int))
        for sx, sy, sp, sz in stars:
            px, py = int(((sx - prog * sp) % 1.0) * w), int(sy * h)
            d.ellipse((px - sz, py - sz, px + sz, py + sz), fill=sc)
        return img
    if eff == "gradient":
        m = 0.5 + 0.5 * np.sin(gx * 2.0 + gy * 2.0 + ph)
    elif eff == "grid":
        m = ((np.abs(np.sin((gx + prog * 0.5) * 8.0 * np.pi)) > 0.94) | (np.abs(np.sin((gy + prog * 0.5) * 8.0 * np.pi)) > 0.94)).astype(np.float32)
    elif eff == "ripples":
        m = 0.5 + 0.5 * np.sin(np.sqrt(gx**2 + gy**2) * 18.0 - ph * 2.0)
    elif eff == "stripes":
        m = (np.sin((gx + gy) * 10.0 * np.pi - ph * 2.0) > 0).astype(np.float32)
    elif eff == "checkerboard":
        m = (((np.floor((gx + prog * 0.5) * 5.0) + np.floor((gy + prog * 0.5) * 5.0)) % 2) == 0).astype(np.float32)
    elif eff == "vortex":
        m = 0.5 + 0.5 * np.sin(np.arctan2(gy, gx) * 5.0 + np.sqrt(gx**2 + gy**2) * 12.0 - ph * 2.0)
    elif eff == "tunnel":
        r = np.sqrt(gx**2 + gy**2) + 0.08
        wall = (((np.floor((1.2 / r) + prog * 4.0) + np.floor((np.arctan2(gy, gx) / np.pi) * 6.0)) % 2) == 0)
        arr = np.where(wall[:, :, None], c2, c1) * np.clip(r * 1.15, 0.15, 1.0)[:, :, None]
        return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")
    elif eff == "sunburst":
        m = (np.sin(np.arctan2(gy, gx) * 12.0 + ph) > 0).astype(np.float32)
    elif eff == "waves":
        wy = 0.25 * np.sin(gx * 5.0 + ph * 2.0) + 0.12 * np.cos(gx * 11.0 - ph)
        m = (np.abs(((gy - wy + 1.0) % 0.4) - 0.2) < 0.06).astype(np.float32)
    elif eff == "polka":
        cx, cy = ((gx + prog * 0.4) * 4.0) % 1.0 - 0.5, ((gy - prog * 0.4) * 4.0) % 1.0 - 0.5
        m = (np.sqrt(cx**2 + cy**2) < (0.26 + 0.08 * math.sin(ph))).astype(np.float32)
    elif eff == "matrix":
        cid = np.floor((gx + 1.0) * 18.0)
        st = ((gy + 1.0) * 0.5 - prog * (1.0 + ((cid * 7.0) % 3.0)) + ((cid * 0.37) % 1.0)) % 1.0
        m = (st ** 3) * (((np.floor((gy + 1.0) * 24.0) + cid) % 2) * 0.5 + 0.5)
    elif eff == "aurora":
        curt = np.sin(gx * 3.5 + ph) * 0.45 + np.cos(gx * 7.0 - ph * 2.0) * 0.2
        m = np.exp(-((gy - curt) ** 2) * 6.5)
    elif eff == "interference":
        d1 = np.sqrt((gx - 0.45 * math.cos(ph))**2 + (gy - 0.45 * math.sin(ph))**2)
        d2 = np.sqrt((gx + 0.45 * math.cos(ph))**2 + (gy + 0.45 * math.sin(ph))**2)
        m = 0.5 + 0.25 * (np.sin(d1 * 22.0 - ph * 2.0) + np.sin(d2 * 22.0 - ph * 2.0))
    else:
        m = 0.5 + 0.5 * ((np.sin(gx * 5.0 + ph) + np.sin(gy * 5.0 - ph) + np.sin((gx + gy) * 4.0 + ph)) / 3.0)
    arr = c1 * (1.0 - m[:, :, None]) + c2 * m[:, :, None]
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")

def run_shape_effect(args):
    n = max(1, int(args.fps * args.duration))
    rad = max(8, min(args.width, args.height) // 8)
    c1, c2 = np.array(_parse_hex_color(args.bg_color), dtype=np.float32), np.array(_parse_hex_color(args.bg_color2), dtype=np.float32)
    rng = np.random.default_rng(42)
    stars = [(float(rng.random()), float(rng.random()), float(rng.choice([1.0, 2.0, 3.0])), int(rng.choice([1, 2]))) for _ in range(45)]
    frames = []
    for i in range(n):
        prog = i / n
        img = _render_shape_bg(args.width, args.height, prog, args.bg_effect, c1, c2, stars)
        d = ImageDraw.Draw(img)
        cx, cy = int(prog * args.width), args.height // 2
        if args.shape == "circle": d.ellipse((cx - rad, cy - rad, cx + rad, cy + rad), fill=args.color)
        elif args.shape == "square": d.rectangle((cx - rad, cy - rad, cx + rad, cy + rad), fill=args.color)
        elif args.shape == "triangle": d.polygon(_poly_pts(cx, cy, rad, 3), fill=args.color)
        elif args.shape == "diamond": d.polygon(_poly_pts(cx, cy, rad, 4, 0), fill=args.color)
        elif args.shape == "pentagon": d.polygon(_poly_pts(cx, cy, rad, 5), fill=args.color)
        elif args.shape == "hexagon": d.polygon(_poly_pts(cx, cy, rad, 6), fill=args.color)
        elif args.shape == "star": d.polygon(_star_pts(cx, cy, rad, rad * 0.45, 5), fill=args.color)
        frames.append(img)
    save_gif(frames, args)

def _colorize_fractal(esc, max_iter, pal, phase):
    inside = esc >= max_iter
    norm = (esc / max_iter) + phase
    if pal == "electric":
        r, g, b = [(0.5 + 0.5 * np.sin(2 * np.pi * norm + off)) * 255 for off in (0.0, 2.1, 4.2)]
    elif pal == "fire":
        t = norm % 1.0
        r, g, b = np.clip(t * 3, 0, 1) * 255, np.clip(t * 3 - 1, 0, 1) * 255, np.clip(t * 3 - 2, 0, 1) * 255
    elif pal == "ocean":
        t = 0.5 + 0.5 * np.sin(2 * np.pi * norm)
        r, g, b = (t**3) * 180, (t**1.5) * 230, (0.3 + 0.7 * t) * 255
    else:
        r = g = b = (0.5 + 0.5 * np.sin(2 * np.pi * norm)) * 255
    rgb = np.stack([r, g, b], axis=-1).astype(np.uint8)
    rgb[inside] = [0, 0, 0]
    return rgb

def _escape_grid(z0, c_grid, max_iter):
    z = z0.copy()
    esc = np.full(z.shape, max_iter, dtype=np.float64)
    mask = np.ones(z.shape, dtype=bool)
    for it in range(max_iter):
        z[mask] = z[mask] ** 2 + c_grid[mask]
        newly = (np.abs(z) > 2.0) & mask
        esc[newly] = it
        mask &= ~newly
        if not mask.any(): break
    return esc

def run_mandelbrot_effect(args):
    n = max(1, int(args.fps * args.duration))
    px, py = MANDELBROT_PRESETS[args.preset]
    cx = args.center_x if args.center_x is not None else px
    cy = args.center_y if args.center_y is not None else py
    asp = args.width / args.height
    frames = []
    for i in range(n):
        prog = i / max(1, n - 1) if n > 1 else 0.0
        zoom = args.start_zoom * ((args.end_zoom / args.start_zoom) ** prog)
        hh = 1.5 / zoom
        hw = hh * asp
        c = np.linspace(cx - hw, cx + hw, args.width)[np.newaxis, :] + 1j * np.linspace(cy - hh, cy + hh, args.height)[:, np.newaxis]
        esc = _escape_grid(np.zeros_like(c), c, args.max_iter)
        frames.append(Image.fromarray(_colorize_fractal(esc, args.max_iter, args.palette, (i / n) * args.color_cycle), mode="RGB"))
    save_gif(frames, args)

def run_julia_effect(args):
    n = max(1, int(args.fps * args.duration))
    pr, pi_v = JULIA_PRESETS[args.preset]
    bcr = args.c_real if args.c_real is not None else pr
    bci = args.c_imag if args.c_imag is not None else pi_v
    asp = args.width / args.height
    frames = []
    for i in range(n):
        prog = i / max(1, n - 1) if n > 1 else 0.0
        zoom = args.start_zoom * ((args.end_zoom / args.start_zoom) ** prog)
        hh = 1.5 / zoom
        hw = hh * asp
        z0 = np.linspace(args.center_x - hw, args.center_x + hw, args.width)[np.newaxis, :] + 1j * np.linspace(args.center_y - hh, args.center_y + hh, args.height)[:, np.newaxis]
        ang = (i / n) * 2 * np.pi
        c_val = complex(bcr + args.orbit_radius * math.cos(ang), bci + args.orbit_radius * math.sin(ang))
        esc = _escape_grid(z0, np.full(z0.shape, c_val, dtype=np.complex128), args.max_iter)
        frames.append(Image.fromarray(_colorize_fractal(esc, args.max_iter, args.palette, (i / n) * args.color_cycle), mode="RGB"))
    save_gif(frames, args)

def run_harmonic_effect(args):
    n = max(1, int(args.fps * args.duration))
    pm, pfx, pfy, pR, pr, pd, pcyc = HARMONIC_PRESETS[args.preset]
    mode, fx, fy = args.mode or pm, args.freq_x or pfx, args.freq_y or pfy
    R, r, d, cyc = args.outer_radius or pR, args.inner_radius or pr, args.pen_offset or pd, args.cycles or pcyc
    base_rgb, bg_rgb = _parse_hex_color(args.color), _parse_hex_color(args.bg_color)
    hw, hh, cx0, cy0 = (args.width / 2.0) * 0.86, (args.height / 2.0) * 0.86, args.width / 2.0, args.height / 2.0
    max_ext = max(1e-6, abs(R - r) + abs(d)) if mode == "hypotrochoid" else (max(1e-6, abs(R + r) + abs(d)) if mode == "epitrochoid" else 1.0)
    samples = max(400, args.samples)
    theta = np.linspace(0, 2 * np.pi * cyc, samples)
    frames = []
    for i in range(n):
        prog = i / n
        ps = prog * 2 * np.pi * args.phase_speed
        if mode == "lissajous":
            xn, yn = np.sin(fx * theta + ps), np.sin(fy * theta)
        elif mode == "hypotrochoid":
            diff, rat = R - r, (R - r) / max(1e-6, r)
            xn, yn = (diff * np.cos(theta) + d * np.cos(rat * theta + ps)) / max_ext, (diff * np.sin(theta) - d * np.sin(rat * theta + ps)) / max_ext
        else:
            tot, rat = R + r, (R + r) / max(1e-6, r)
            xn, yn = (tot * np.cos(theta) - d * np.cos(rat * theta + ps)) / max_ext, (tot * np.sin(theta) - d * np.sin(rat * theta + ps)) / max_ext
        if args.rotate:
            rot = prog * 2 * np.pi
            xn, yn = xn * math.cos(rot) - yn * math.sin(rot), xn * math.sin(rot) + yn * math.cos(rot)
        px, py = cx0 + xn * hw, cy0 + yn * hh
        tc = max(2, int(samples * np.clip(args.trail_length, 0.05, 1.0)))
        if args.trail_length < 1.0:
            idx = np.arange(int(prog * samples) - tc, int(prog * samples)) % samples
            px, py = px[idx], py[idx]
        stroke = Image.new("RGB", (args.width, args.height), color=(0, 0, 0))
        draw = ImageDraw.Draw(stroke)
        segs = len(px) - 1
        for s in range(segs):
            fade = ((s + 1) / segs) ** 1.4 if args.trail_length < 1.0 else 1.0
            t = s / max(1, segs - 1)
            if args.palette == "solid": col = base_rgb
            elif args.palette == "rainbow":
                hue = (t + prog) % 1.0
                col = tuple(int((0.5 + 0.5 * math.sin(2 * math.pi * hue + off)) * 255) for off in (0.0, 2.094, 4.188))
            elif args.palette == "neon":
                ph = t * math.pi + prog * 2 * math.pi
                col = (int((0.5 + 0.5 * math.sin(ph)) * 255), int((0.2 + 0.8 * math.cos(ph * 0.5)**2) * 255), int((0.6 + 0.4 * math.cos(ph)) * 255))
            else:
                col = (int(min(255, t * 510)), int(max(0, min(255, (t - 0.35) * 420))), int(max(0, min(255, (t - 0.75) * 600))))
            draw.line([(px[s], py[s]), (px[s + 1], py[s + 1])], fill=tuple(int(c * fade) for c in col), width=args.line_width)
        abg, ast = np.asarray(Image.new("RGB", (args.width, args.height), color=bg_rgb), dtype=np.uint16), np.asarray(stroke, dtype=np.uint16)
        if args.glow > 0:
            ag = np.asarray(stroke.filter(ImageFilter.GaussianBlur(radius=args.glow)), dtype=np.uint16)
            comb = np.clip(abg + ast + ag, 0, 255).astype(np.uint8)
        else:
            comb = np.clip(abg + ast, 0, 255).astype(np.uint8)
        frames.append(Image.fromarray(comb, mode="RGB"))
    save_gif(frames, args)

def run_mandala_effect(args):
    """Generate a blooming, counter-rotating kaleidoscopic polar rose mandala."""
    n = max(1, int(args.fps * args.duration))
    p_petals, p_layers, p_bloom, p_spin, p_pal = MANDALA_PRESETS[args.preset]
    petals = args.petals if args.petals is not None else p_petals
    layers = max(1, args.layers if args.layers is not None else p_layers)
    bloom = args.bloom if args.bloom is not None else p_bloom
    spin = args.spin if args.spin is not None else p_spin
    palette = args.palette if args.palette is not None else p_pal

    bg_rgb = _parse_hex_color(args.bg_color)
    cx, cy = args.width / 2.0, args.height / 2.0
    max_rad = min(args.width, args.height) * 0.46
    theta = np.linspace(0, 2 * np.pi, 720, endpoint=True)
    frames = []

    for i in range(n):
        prog = i / n
        phase = prog * 2 * np.pi
        stroke = Image.new("RGB", (args.width, args.height), color=(0, 0, 0))
        draw = ImageDraw.Draw(stroke)

        for layer in range(layers):
            frac = (layer + 1) / layers
            direction = 1.0 if layer % 2 == 0 else -1.0
            rot = direction * phase * spin * (0.6 + 0.4 * frac)
            k = petals * (1 if layer % 2 == 0 else 2)
            pulse = 1.0 + bloom * math.sin(phase * 2.0 - layer * 0.85)
            base_r = max_rad * frac * 0.78
            petal_amp = max_rad * (0.22 / max(1, layers * 0.45)) * pulse
            r_curve = np.maximum(4.0, base_r + petal_amp * np.cos(k * (theta - rot)))

            pts = list(zip((cx + r_curve * np.cos(theta)).tolist(), (cy + r_curve * np.sin(theta)).tolist()))

            # Palette color per layer
            hue_shift = (frac * 0.75 + prog) % 1.0
            if palette == "gold":
                hue, sat, val = 0.08 + 0.07 * math.sin(frac * math.pi + phase), 0.85, 0.98
            elif palette == "sunset":
                hue, sat, val = (0.95 + frac * 0.18 + 0.05 * math.sin(phase)) % 1.0, 0.88, 0.98
            elif palette == "rainbow":
                hue, sat, val = hue_shift, 0.85, 0.98
            else:  # neon
                hue, sat, val = (0.48 + frac * 0.42 + prog * 0.5) % 1.0, 0.90, 1.0
            r_c, g_c, b_c = colorsys.hsv_to_rgb(hue, sat, val)
            col = (int(r_c * 255), int(g_c * 255), int(b_c * 255))

            draw.line(pts, fill=col, width=args.line_width)

            # Sacred-geometry vertices along petal tips
            tip_angles = rot + (2 * np.pi * np.arange(petals)) / petals
            tip_r = base_r + petal_amp
            dot_r = max(2, int(args.line_width * 1.5))
            for ang in tip_angles:
                tx, ty = cx + tip_r * math.cos(ang), cy + tip_r * math.sin(ang)
                draw.ellipse((tx - dot_r, ty - dot_r, tx + dot_r, ty + dot_r), fill=col)

        abg = np.asarray(Image.new("RGB", (args.width, args.height), color=bg_rgb), dtype=np.uint16)
        ast = np.asarray(stroke, dtype=np.uint16)
        if args.glow > 0:
            ag = np.asarray(stroke.filter(ImageFilter.GaussianBlur(radius=args.glow)), dtype=np.uint16)
            comb = np.clip(abg + ast + ag, 0, 255).astype(np.uint8)
        else:
            comb = np.clip(abg + ast, 0, 255).astype(np.uint8)
        frames.append(Image.fromarray(comb, mode="RGB"))

    save_gif(frames, args)

def _gen_rgb(gen_idx, pal):
    offsets = {"bio-neon": (0.48, 0.13, 0.85, 0.95), "microscope": (0.55, 0.16, 0.68, 0.92),
               "sunset": (0.03, 0.11, 0.82, 0.96), "pastel": (0.35, 0.15, 0.48, 0.96)}
    h0, step, s, v = offsets.get(pal, offsets["pastel"])
    r, g, b = colorsys.hsv_to_rgb((h0 + gen_idx * step) % 1.0, s, v)
    return np.array([r * 255.0, g * 255.0, b * 255.0], dtype=np.float32)

def run_cells_effect(args):
    n = max(1, int(args.fps * args.duration))
    rng = np.random.default_rng(args.seed)
    gx, gy = np.meshgrid(np.arange(args.width, dtype=np.float32), np.arange(args.height, dtype=np.float32))
    min_dim = float(min(args.width, args.height))
    base_r = min_dim * 0.17
    ic = max(1, min(args.initial_cells, args.max_cells))
    pos, vel = np.zeros((ic, 2), dtype=np.float32), np.zeros((ic, 2), dtype=np.float32)
    gens = np.zeros(ic, dtype=np.int32)
    mat = rng.uniform(0.15, 0.45, size=ic).astype(np.float32)
    rads = np.full(ic, base_r, dtype=np.float32)
    cx0, cy0 = args.width * 0.5, args.height * 0.5
    if ic == 1: pos[0] = [cx0, cy0]
    else:
        for idx in range(ic):
            ang = (2.0 * math.pi * idx) / ic
            pos[idx] = [cx0 + math.cos(ang) * base_r * 0.85, cy0 + math.sin(ang) * base_r * 0.85]
    gpf = (max(1, args.divisions) + 0.35) / max(1, n)
    bg_rgb = np.array(_parse_hex_color(args.bg_color), dtype=np.float32)
    frames = []
    for _ in range(n):
        mat += gpf * rng.uniform(0.85, 1.15, size=len(pos)).astype(np.float32)
        np_l, nv_l, ng_l, nm_l, nr_l = [], [], [], [], []
        for idx in range(len(pos)):
            gen = gens[idx]
            tr = max(min_dim * 0.032, base_r / (1.32 ** gen))
            if mat[idx] >= 1.0 and (len(pos) + len(np_l) + 1) <= args.max_cells:
                sa = rng.uniform(0, 2.0 * math.pi)
                nx, ny, dg = math.cos(sa), math.sin(sa), gen + 1
                dtr = max(min_dim * 0.032, base_r / (1.32 ** dg))
                for sgn in (-1.0, 1.0):
                    np_l.append(pos[idx] + np.array([nx * dtr * 0.42 * sgn, ny * dtr * 0.42 * sgn], dtype=np.float32))
                    nv_l.append(vel[idx] * 0.4 + np.array([nx * args.drift * 1.4 * sgn, ny * args.drift * 1.4 * sgn], dtype=np.float32))
                    ng_l.append(dg); nm_l.append(float(rng.uniform(0.0, 0.18))); nr_l.append(dtr * 0.62)
            else:
                np_l.append(pos[idx]); nv_l.append(vel[idx]); ng_l.append(gen); nm_l.append(min(mat[idx], 0.99)); nr_l.append(rads[idx] + (tr - rads[idx]) * 0.25)
        pos, vel, gens, mat, rads = np.array(np_l, dtype=np.float32), np.array(nv_l, dtype=np.float32), np.array(ng_l, dtype=np.int32), np.array(nm_l, dtype=np.float32), np.array(nr_l, dtype=np.float32)
        nc = len(pos)
        if nc > 1:
            diff = pos[:, None, :] - pos[None, :, :]
            dist = np.linalg.norm(diff, axis=-1) + 1e-5
            ov = np.maximum(0.0, (rads[:, None] + rads[None, :]) * 0.92 - dist)
            np.fill_diagonal(ov, 0.0)
            vel += np.sum((diff / dist[:, :, None]) * (ov[:, :, None] * 0.18), axis=1)
        vel = (vel + (np.array([cx0, cy0], dtype=np.float32) - pos) * 0.008 + rng.normal(0.0, args.drift * 0.25, size=vel.shape).astype(np.float32)) * 0.84
        pos += vel
        pad = rads[:, None] * 0.7
        pos[:, 0], pos[:, 1] = np.clip(pos[:, 0], pad[:, 0], args.width - pad[:, 0]), np.clip(pos[:, 1], pad[:, 0], args.height - pad[:, 0])
        nd = np.sqrt((gx[None, :, :] - pos[:, 0, None, None])**2 + (gy[None, :, :] - pos[:, 1, None, None])**2) / rads[:, None, None]
        n_idx, n_dist = np.argmin(nd, axis=0), np.min(nd, axis=0)
        w_gap = (np.partition(nd, 1, axis=0)[1] - n_dist) if nc > 1 else np.full_like(n_dist, 10.0)
        p_rgb = np.stack([_gen_rgb(int(g), args.palette) for g in gens], axis=0)[n_idx]
        c_rgb = np.clip(p_rgb * np.clip(1.08 - 0.38 * (n_dist ** 1.6), 0.45, 1.15)[:, :, None], 0, 255)
        c_rgb *= (0.38 + 0.62 * np.clip(w_gap / max(0.01, args.membrane_width * 0.06), 0.0, 1.0)[:, :, None])
        if args.nucleus:
            nm = np.clip(1.0 - (n_dist / (0.28 + 0.08 * mat[n_idx])) ** 2.2, 0.0, 1.0)[:, :, None]
            c_rgb = c_rgb * (1.0 - 0.72 * nm) + np.clip(p_rgb * 0.55 + 145.0, 0, 255) * (0.72 * nm)
        alpha = np.clip((1.04 - n_dist) / 0.10, 0.0, 1.0)[:, :, None]
        rim = np.clip(1.0 - np.abs(n_dist - 0.96) / 0.06, 0.0, 1.0)[:, :, None]
        c_rgb = np.clip(c_rgb + p_rgb * 0.25 * rim, 0, 255)
        frames.append(Image.fromarray((c_rgb * alpha + bg_rgb * (1.0 - alpha)).astype(np.uint8), mode="RGB"))
    save_gif(frames, args)

def _rand_hex(rng, vmin=0.3, vmax=1.0):
    r, g, b = colorsys.hsv_to_rgb(rng.random(), rng.uniform(0.65, 1.0), rng.uniform(vmin, vmax))
    return f"#{int(r*255):02X}{int(g*255):02X}{int(b*255):02X}"

def generate_random_args(base_args):
    rng = random.Random(base_args.seed)
    eff = rng.choice(["math", "shape", "mandelbrot", "julia", "harmonic", "mandala", "cells"])
    mirror_v = base_args.mirror if base_args.mirror != "none" else rng.choice(["none", "none", "horizontal", "quad"])
    trail_v = base_args.trail if base_args.trail > 0 else rng.choice([0.0, 0.0, 0.35, 0.55])
    retro_v = base_args.retro if base_args.retro > 1 else rng.choice([1, 1, 1, 4, 6])
    pp_v = base_args.ping_pong or (rng.random() < 0.35)
    toks = [eff, "-w", str(base_args.width), "-H", str(base_args.height), "-f", str(base_args.fps),
            "-d", str(base_args.duration), "-o", str(base_args.output), "--mirror", mirror_v,
            "--trail", str(trail_v), "--retro", str(retro_v)]
    if pp_v: toks.append("--ping-pong")
    if eff == "math":
        ex = [f"{rng.choice(['sin','cos'])}(x * {rng.randint(4,16)} + t)", f"{rng.choice(['sin','cos'])}(y * {rng.randint(4,16)} - t)", f"sin(r * {rng.randint(5,20)} + theta * {rng.randint(1,6)} - t)"]
        rng.shuffle(ex); toks += ["--red", ex[0], "--green", ex[1], "--blue", ex[2]]
    elif eff == "shape":
        toks += ["--shape", rng.choice(SHAPE_CHOICES), "--color", _rand_hex(rng, 0.75, 1.0), "--bg-effect", rng.choice(SHAPE_BG_CHOICES), "--bg-color", _rand_hex(rng, 0.06, 0.22), "--bg-color2", _rand_hex(rng, 0.35, 0.75)]
    elif eff == "mandelbrot":
        sz = round(rng.uniform(0.8, 2.5), 2)
        toks += ["--preset", rng.choice(list(MANDELBROT_PRESETS)), "--start-zoom", str(sz), "--end-zoom", str(round(sz * rng.uniform(6, 30), 2)), "--max-iter", str(rng.randint(60, 100)), "--palette", rng.choice(["electric", "fire", "ocean", "grayscale"]), "--color-cycle", str(round(rng.uniform(0.5, 2.0), 2))]
    elif eff == "julia":
        cr, ci = JULIA_PRESETS[rng.choice(list(JULIA_PRESETS))] if rng.random() < 0.5 else (round(0.7885 * math.cos(rng.uniform(0, 6.28)), 4), round(0.7885 * math.sin(rng.uniform(0, 6.28)), 4))
        toks += ["--c-real", str(cr), "--c-imag", str(ci), "--orbit-radius", str(round(rng.uniform(0.02, 0.08), 3)), "--start-zoom", "1.0", "--end-zoom", str(round(rng.uniform(1.0, 2.5), 2)), "--max-iter", str(rng.randint(60, 95)), "--palette", rng.choice(["electric", "fire", "ocean", "grayscale"]), "--color-cycle", str(round(rng.uniform(0.5, 2.0), 2))]
    elif eff == "harmonic":
        toks += ["--mode", rng.choice(["lissajous", "hypotrochoid", "epitrochoid"]), "--freq-x", str(rng.randint(2, 7)), "--freq-y", str(rng.randint(3, 8)), "--outer-radius", "1.0", "--inner-radius", str(round(rng.uniform(0.18, 0.45), 2)), "--pen-offset", str(round(rng.uniform(0.45, 0.95), 2)), "--cycles", str(rng.randint(5, 10)), "--phase-speed", str(rng.choice([1.0, 2.0])), "--trail-length", str(round(rng.choice([1.0, 0.35, 0.55]), 2)), "--line-width", str(rng.randint(2, 3)), "--glow", str(round(rng.uniform(2.0, 4.0), 1)), "--palette", rng.choice(["neon", "rainbow", "fire", "solid"]), "--color", _rand_hex(rng, 0.8, 1.0), "--bg-color", _rand_hex(rng, 0.04, 0.14)]
        if rng.random() < 0.5: toks.append("--rotate")
    elif eff == "mandala":
        toks += ["--petals", str(rng.choice([6, 8, 10, 12, 16])), "--layers", str(rng.randint(4, 7)), "--bloom", str(round(rng.uniform(0.25, 0.65), 2)), "--spin", str(rng.choice([1.0, 1.5, 2.0])), "--palette", rng.choice(["neon", "rainbow", "gold", "sunset"]), "--line-width", str(rng.randint(2, 3)), "--glow", str(round(rng.uniform(2.0, 4.0), 1)), "--bg-color", _rand_hex(rng, 0.04, 0.12)]
    elif eff == "cells":
        toks += ["--initial-cells", str(rng.randint(1, 3)), "--divisions", str(rng.randint(3, 5)), "--max-cells", str(rng.choice([20, 28, 36])), "--palette", rng.choice(["bio-neon", "microscope", "sunset", "pastel"]), "--membrane-width", str(round(rng.uniform(1.0, 2.5), 1)), "--drift", str(round(rng.uniform(0.8, 2.0), 2)), "--bg-color", _rand_hex(rng, 0.03, 0.12), "--seed", str(rng.randint(1, 9999))]
        if rng.random() < 0.25: toks.append("--no-nucleus")
    print(f"Randomly selected command: {' '.join(toks)}")
    return toks

def build_parser():
    sp = argparse.ArgumentParser(add_help=False)
    sp.add_argument("-w", "--width", type=int, default=400, help="Output width in pixels (default: 400)")
    sp.add_argument("-H", "--height", type=int, default=400, help="Output height in pixels (default: 400)")
    sp.add_argument("-f", "--fps", type=int, default=25, help="Frames per second (default: 25)")
    sp.add_argument("-d", "--duration", type=float, default=2.0, help="Total duration in seconds (default: 2.0)")
    sp.add_argument("-o", "--output", type=str, default="output.gif", help="Output filename (default: output.gif)")
    sp.add_argument("--mirror", choices=["none", "horizontal", "vertical", "quad"], default="none", help="Kaleidoscope symmetry mode")
    sp.add_argument("--ping-pong", action="store_true", help="Append reversed frames for a seamless forward-backward loop")
    sp.add_argument("--trail", type=float, default=0.0, help="Phosphor persistence decay between frames (0.0 to 0.9)")
    sp.add_argument("--retro", type=int, default=1, help="8-bit pixelation block size & 16-color quantization; 1 disables")

    fp = argparse.ArgumentParser(add_help=False)
    fp.add_argument("--start-zoom", type=float, default=1.0, help="Starting magnification level")
    fp.add_argument("--end-zoom", type=float, default=1.0, help="Ending magnification level")
    fp.add_argument("--max-iter", type=int, default=80, help="Maximum escape iterations per pixel")
    fp.add_argument("--palette", choices=["electric", "fire", "ocean", "grayscale"], default="electric", help="Fractal color palette")
    fp.add_argument("--color-cycle", type=float, default=1.0, help="Color palette cycles over duration")

    mp = argparse.ArgumentParser(parents=[sp], description="Modular CLI tool for generating animated GIFs.")
    mp.add_argument("-r", "--random", action="store_true", help="Randomly choose an effect and parameters")
    mp.add_argument("--seed", type=int, default=None, help="Random seed for --random")
    subs = mp.add_subparsers(dest="effect", required=False, help="Available visual effects")

    p_math = subs.add_parser("math", parents=[sp], help="Generate pixel shaders from math formulas")
    p_math.add_argument("--preset", choices=list(MATH_PRESETS), default=None)
    p_math.add_argument("--red", type=str, default=None); p_math.add_argument("--green", type=str, default=None); p_math.add_argument("--blue", type=str, default=None)
    p_math.set_defaults(func=run_math_effect)

    p_shape = subs.add_parser("shape", parents=[sp], help="Animate geometric shapes over varied backgrounds")
    p_shape.add_argument("--shape", choices=SHAPE_CHOICES, default="circle")
    p_shape.add_argument("--color", type=str, default="#FF6464")
    p_shape.add_argument("--bg-effect", choices=SHAPE_BG_CHOICES, default="solid")
    p_shape.add_argument("--bg-color", type=str, default="#191932")
    p_shape.add_argument("--bg-color2", type=str, default="#3B4278")
    p_shape.set_defaults(func=run_shape_effect)

    p_mand = subs.add_parser("mandelbrot", parents=[sp, fp], help="Generate animated Mandelbrot set zooms")
    p_mand.add_argument("--preset", choices=list(MANDELBROT_PRESETS), default="seahorse")
    p_mand.add_argument("--center-x", type=float, default=None); p_mand.add_argument("--center-y", type=float, default=None)
    p_mand.set_defaults(func=run_mandelbrot_effect)

    p_jul = subs.add_parser("julia", parents=[sp, fp], help="Generate animated Julia set fractals")
    p_jul.add_argument("--preset", choices=list(JULIA_PRESETS), default="spiral")
    p_jul.add_argument("--c-real", type=float, default=None); p_jul.add_argument("--c-imag", type=float, default=None)
    p_jul.add_argument("--orbit-radius", type=float, default=0.05)
    p_jul.add_argument("--center-x", type=float, default=0.0); p_jul.add_argument("--center-y", type=float, default=0.0)
    p_jul.set_defaults(func=run_julia_effect)

    p_harm = subs.add_parser("harmonic", parents=[sp], help="Generate animated Lissajous curves and Spirographs")
    p_harm.add_argument("--preset", choices=list(HARMONIC_PRESETS), default="spiro-flower")
    p_harm.add_argument("--mode", choices=["lissajous", "hypotrochoid", "epitrochoid"], default=None)
    p_harm.add_argument("--freq-x", type=float, default=None); p_harm.add_argument("--freq-y", type=float, default=None)
    p_harm.add_argument("--outer-radius", type=float, default=None); p_harm.add_argument("--inner-radius", type=float, default=None)
    p_harm.add_argument("--pen-offset", type=float, default=None); p_harm.add_argument("--cycles", type=int, default=None)
    p_harm.add_argument("--phase-speed", type=float, default=1.0); p_harm.add_argument("--trail-length", type=float, default=1.0)
    p_harm.add_argument("--line-width", type=int, default=2); p_harm.add_argument("--glow", type=float, default=3.0)
    p_harm.add_argument("--palette", choices=["neon", "rainbow", "fire", "solid"], default="neon")
    p_harm.add_argument("--color", type=str, default="#00FFCC"); p_harm.add_argument("--bg-color", type=str, default="#0B0C1A")
    p_harm.add_argument("--rotate", action="store_true"); p_harm.add_argument("--samples", type=int, default=900)
    p_harm.set_defaults(func=run_harmonic_effect)

    p_mandala = subs.add_parser("mandala", parents=[sp], help="Generate blooming kaleidoscopic polar rose mandalas")
    p_mandala.add_argument("--preset", choices=list(MANDALA_PRESETS), default="lotus", help="Named mandala preset (default: lotus)")
    p_mandala.add_argument("--petals", type=int, default=None, help="Number of symmetry petals per ring")
    p_mandala.add_argument("--layers", type=int, default=None, help="Number of concentric counter-rotating rings")
    p_mandala.add_argument("--bloom", type=float, default=None, help="Radial breathing/bloom amplitude (0.0 to 1.0)")
    p_mandala.add_argument("--spin", type=float, default=None, help="Rotation speed multiplier over the loop")
    p_mandala.add_argument("--palette", choices=["neon", "rainbow", "gold", "sunset"], default=None, help="Mandala color palette")
    p_mandala.add_argument("--line-width", type=int, default=2, help="Stroke thickness in pixels (default: 2)")
    p_mandala.add_argument("--glow", type=float, default=3.0, help="Neon blur glow radius; 0 to disable (default: 3.0)")
    p_mandala.add_argument("--bg-color", type=str, default="#080614", help="Background hex color (default: #080614)")
    p_mandala.set_defaults(func=run_mandala_effect)

    p_cells = subs.add_parser("cells", parents=[sp], help="Simulate biological cells dividing via mitosis")
    p_cells.add_argument("--initial-cells", type=int, default=1); p_cells.add_argument("--divisions", type=int, default=4)
    p_cells.add_argument("--max-cells", type=int, default=32); p_cells.add_argument("--palette", choices=["bio-neon", "microscope", "sunset", "pastel"], default="bio-neon")
    p_cells.add_argument("--membrane-width", type=float, default=1.5); p_cells.add_argument("--no-nucleus", action="store_false", dest="nucleus")
    p_cells.add_argument("--drift", type=float, default=1.2); p_cells.add_argument("--bg-color", type=str, default="#070B14")
    p_cells.add_argument("--seed", type=int, default=42)
    p_cells.set_defaults(func=run_cells_effect, nucleus=True)

    return mp

if __name__ == "__main__":
    parser = build_parser()
    args = parser.parse_args()
    if args.random:
        args = parser.parse_args(generate_random_args(args))
    elif not args.effect:
        parser.print_help(sys.stderr)
        sys.exit(2)
    args.func(args)
