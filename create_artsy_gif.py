import argparse
import colorsys
import math
import random
import sys
import numpy as np
from PIL import Image, ImageDraw, ImageFilter


JULIA_PRESETS = {
    "spiral": (-0.7, 0.27015),
    "dragon": (-0.8, 0.156),
    "dendrite": (0.0, 1.0),
    "rabbit": (-0.123, 0.745),
    "siegel": (-0.391, -0.587),
    "galaxy": (0.285, 0.01),
    "snowflake": (-0.4, 0.6),
}

MANDELBROT_PRESETS = {
    "overview": (-0.5, 0.0),
    "seahorse": (-0.743643887037151, 0.131825904205330),
    "elephant": (0.281717921930775, 0.5771052841488505),
    "triple-spiral": (-0.088, 0.654),
    "mini-brot": (-1.7497591451303665, 0.0),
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

SHAPE_CHOICES = ["circle", "square", "triangle", "diamond", "pentagon", "hexagon", "star"]
SHAPE_BG_CHOICES = [
    "solid", "gradient", "starfield", "grid", "ripples", "stripes", "checkerboard", "plasma",
    "vortex", "tunnel", "sunburst", "waves", "polka", "matrix", "aurora", "interference",
]


def post_process_frames(frames, args):
    """Apply global post-processing effects (trail, mirror, retro, ping-pong) to any frame sequence."""
    if not frames:
        return frames

    processed = frames

    # 1. Phosphor / motion-blur trail persistence
    if args.trail > 0:
        decay = float(np.clip(args.trail, 0.05, 0.92))
        keep = 1.0 - decay
        blended = []
        acc = np.asarray(processed[0], dtype=np.float32)
        for img in processed:
            cur = np.asarray(img, dtype=np.float32)
            acc = cur * keep + acc * decay
            blended.append(Image.fromarray(np.clip(acc, 0, 255).astype(np.uint8), mode="RGB"))
        processed = blended

    # 2. Kaleidoscope mirroring
    if args.mirror != "none":
        mirrored = []
        for img in processed:
            arr = np.asarray(img)
            h, w, _ = arr.shape
            out = arr.copy()
            if args.mirror in ("horizontal", "quad"):
                half_w = w // 2
                left = out[:, :half_w]
                out[:, w - half_w:] = left[:, ::-1]
            if args.mirror in ("vertical", "quad"):
                half_h = h // 2
                top = out[:half_h, :]
                out[h - half_h:, :] = top[::-1, :]
            mirrored.append(Image.fromarray(out, mode="RGB"))
        processed = mirrored

    # 3. Retro 8-bit pixelation + palette quantization
    if args.retro > 1:
        pixelated = []
        factor = max(2, int(args.retro))
        for img in processed:
            w, h = img.size
            small_w = max(8, w // factor)
            small_h = max(8, h // factor)
            low = img.resize((small_w, small_h), resample=Image.Resampling.BILINEAR)
            quant = low.quantize(colors=16, method=Image.Quantize.MEDIANCUT).convert("RGB")
            up = quant.resize((w, h), resample=Image.Resampling.NEAREST)
            pixelated.append(up)
        processed = pixelated

    # 4. Seamless reverse loop (ping-pong)
    if args.ping_pong and len(processed) > 2:
        processed = processed + processed[-2:0:-1]

    return processed


def save_gif(frames, args):
    """Post-process and save a list of PIL Images as a looping animated GIF."""
    if not frames:
        raise ValueError("No frames generated to save.")
    final_frames = post_process_frames(frames, args)
    frame_delay_ms = max(1, int(1000 / args.fps))
    final_frames[0].save(
        args.output,
        save_all=True,
        append_images=final_frames[1:],
        duration=frame_delay_ms,
        loop=0,
    )
    print(f"Saved '{args.output}' ({final_frames[0].width}x{final_frames[0].height}, {len(final_frames)} frames @ {args.fps} FPS)")


def _parse_hex_color(hex_str):
    clean = hex_str.lstrip("#")
    if len(clean) == 3:
        clean = "".join(ch * 2 for ch in clean)
    return tuple(int(clean[i : i + 2], 16) for i in (0, 2, 4))


def run_math_effect(args):
    num_frames = max(1, int(args.fps * args.duration))
    frames = []

    if args.preset:
        default_r, default_g, default_b = MATH_PRESETS[args.preset]
        r_expr = args.red if args.red is not None else default_r
        g_expr = args.green if args.green is not None else default_g
        b_expr = args.blue if args.blue is not None else default_b
    else:
        r_expr = args.red if args.red is not None else "sin(x * 10 + t)"
        g_expr = args.green if args.green is not None else "cos(y * 10 + t)"
        b_expr = args.blue if args.blue is not None else "sin(r * 15 - t)"

    x_lin = np.linspace(-1, 1, args.width)
    y_lin = np.linspace(-1, 1, args.height)
    x, y = np.meshgrid(x_lin, y_lin)

    r = np.sqrt(x**2 + y**2)
    theta = np.arctan2(y, x)

    safe_env = {
        "x": x, "y": y, "r": r, "theta": theta,
        "sin": np.sin, "cos": np.cos, "tan": np.tan,
        "sqrt": np.sqrt, "abs": np.abs, "exp": np.exp, "pi": np.pi,
    }

    def to_uint8(arr):
        full_arr = np.broadcast_to(arr, (args.height, args.width))
        return np.clip((full_arr + 1) * 127.5, 0, 255).astype(np.uint8)

    for i in range(num_frames):
        safe_env["t"] = (i / num_frames) * 2 * np.pi
        red = eval(r_expr, {"__builtins__": None}, safe_env)
        green = eval(g_expr, {"__builtins__": None}, safe_env)
        blue = eval(b_expr, {"__builtins__": None}, safe_env)
        rgb_array = np.stack([to_uint8(red), to_uint8(green), to_uint8(blue)], axis=-1)
        frames.append(Image.fromarray(rgb_array, mode="RGB"))

    save_gif(frames, args)


def _regular_polygon_points(cx, cy, radius, sides, rotation_deg=-90):
    return [
        (cx + radius * math.cos(math.radians(rotation_deg + (360 / sides) * s)),
         cy + radius * math.sin(math.radians(rotation_deg + (360 / sides) * s)))
        for s in range(sides)
    ]


def _star_points(cx, cy, outer_radius, inner_radius, points_count=5, rotation_deg=-90):
    total_vertices = points_count * 2
    return [
        (cx + (outer_radius if v % 2 == 0 else inner_radius) * math.cos(math.radians(rotation_deg + (360 / total_vertices) * v)),
         cy + (outer_radius if v % 2 == 0 else inner_radius) * math.sin(math.radians(rotation_deg + (360 / total_vertices) * v)))
        for v in range(total_vertices)
    ]


def _render_shape_background(width, height, progress, bg_effect, bg_rgb, bg_rgb2, star_coords):
    if bg_effect == "solid":
        return Image.new("RGB", (width, height), color=tuple(bg_rgb.astype(int)))

    x_lin = np.linspace(-1.0, 1.0, width, dtype=np.float32)
    y_lin = np.linspace(-1.0, 1.0, height, dtype=np.float32)
    gx, gy = np.meshgrid(x_lin, y_lin)
    phase = progress * 2.0 * np.pi

    if bg_effect == "gradient":
        mix = 0.5 + 0.5 * np.sin(gx * 2.0 + gy * 2.0 + phase)
        arr = bg_rgb * (1.0 - mix[:, :, None]) + bg_rgb2 * mix[:, :, None]
        return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")

    if bg_effect == "starfield":
        img = Image.new("RGB", (width, height), color=tuple(bg_rgb.astype(int)))
        draw = ImageDraw.Draw(img)
        star_col = tuple(bg_rgb2.astype(int))
        for sx, sy, speed, size in star_coords:
            px = int(((sx - progress * speed) % 1.0) * width)
            py = int(sy * height)
            draw.ellipse((px - size, py - size, px + size, py + size), fill=star_col)
        return img

    if bg_effect == "grid":
        scroll_x = (gx + progress * 0.5) * 8.0 * np.pi
        scroll_y = (gy + progress * 0.5) * 8.0 * np.pi
        line_mask = (np.abs(np.sin(scroll_x)) > 0.94) | (np.abs(np.sin(scroll_y)) > 0.94)
        return Image.fromarray(np.where(line_mask[:, :, None], bg_rgb2, bg_rgb).astype(np.uint8), mode="RGB")

    if bg_effect == "ripples":
        r = np.sqrt(gx**2 + gy**2)
        wave = 0.5 + 0.5 * np.sin(r * 18.0 - phase * 2.0)
        arr = bg_rgb * (1.0 - wave[:, :, None]) + bg_rgb2 * wave[:, :, None]
        return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")

    if bg_effect == "stripes":
        band = np.sin((gx + gy) * 10.0 * np.pi - phase * 2.0) > 0
        return Image.fromarray(np.where(band[:, :, None], bg_rgb2, bg_rgb).astype(np.uint8), mode="RGB")

    if bg_effect == "checkerboard":
        cx = np.floor((gx + progress * 0.5) * 5.0)
        cy = np.floor((gy + progress * 0.5) * 5.0)
        checker = ((cx + cy) % 2) == 0
        return Image.fromarray(np.where(checker[:, :, None], bg_rgb2, bg_rgb).astype(np.uint8), mode="RGB")

    if bg_effect == "vortex":
        r = np.sqrt(gx**2 + gy**2)
        theta = np.arctan2(gy, gx)
        swirl = 0.5 + 0.5 * np.sin(theta * 5.0 + r * 12.0 - phase * 2.0)
        arr = bg_rgb * (1.0 - swirl[:, :, None]) + bg_rgb2 * swirl[:, :, None]
        return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")

    if bg_effect == "tunnel":
        r = np.sqrt(gx**2 + gy**2) + 0.08
        theta = np.arctan2(gy, gx)
        inv_r = (1.2 / r) + progress * 4.0
        wall = ((np.floor(inv_r) + np.floor((theta / np.pi) * 6.0)) % 2) == 0
        depth_fade = np.clip(r * 1.15, 0.15, 1.0)[:, :, None]
        arr = np.where(wall[:, :, None], bg_rgb2, bg_rgb) * depth_fade
        return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")

    if bg_effect == "sunburst":
        rays = np.sin(np.arctan2(gy, gx) * 12.0 + phase) > 0
        return Image.fromarray(np.where(rays[:, :, None], bg_rgb2, bg_rgb).astype(np.uint8), mode="RGB")

    if bg_effect == "waves":
        wave_y = 0.25 * np.sin(gx * 5.0 + phase * 2.0) + 0.12 * np.cos(gx * 11.0 - phase)
        band = np.abs(((gy - wave_y + 1.0) % 0.4) - 0.2) < 0.06
        return Image.fromarray(np.where(band[:, :, None], bg_rgb2, bg_rgb).astype(np.uint8), mode="RGB")

    if bg_effect == "polka":
        cell_x = ((gx + progress * 0.4) * 4.0) % 1.0 - 0.5
        cell_y = ((gy - progress * 0.4) * 4.0) % 1.0 - 0.5
        dot_mask = np.sqrt(cell_x**2 + cell_y**2) < (0.26 + 0.08 * math.sin(phase))
        return Image.fromarray(np.where(dot_mask[:, :, None], bg_rgb2, bg_rgb).astype(np.uint8), mode="RGB")

    if bg_effect == "matrix":
        col_id = np.floor((gx + 1.0) * 18.0)
        col_speed = 1.0 + ((col_id * 7.0) % 3.0)
        col_offset = (col_id * 0.37) % 1.0
        stream = ((gy + 1.0) * 0.5 - progress * col_speed + col_offset) % 1.0
        streak = (stream ** 3) * (((np.floor((gy + 1.0) * 24.0) + col_id) % 2) * 0.5 + 0.5)
        arr = bg_rgb * (1.0 - streak[:, :, None]) + bg_rgb2 * streak[:, :, None]
        return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")

    if bg_effect == "aurora":
        curtain = np.sin(gx * 3.5 + phase) * 0.45 + np.cos(gx * 7.0 - phase * 2.0) * 0.2
        glow = np.exp(-((gy - curtain) ** 2) * 6.5)
        arr = bg_rgb * (1.0 - glow[:, :, None]) + bg_rgb2 * glow[:, :, None]
        return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")

    if bg_effect == "interference":
        s1_x, s1_y = 0.45 * math.cos(phase), 0.45 * math.sin(phase)
        s2_x, s2_y = -0.45 * math.cos(phase), -0.45 * math.sin(phase)
        d1 = np.sqrt((gx - s1_x) ** 2 + (gy - s1_y) ** 2)
        d2 = np.sqrt((gx - s2_x) ** 2 + (gy - s2_y) ** 2)
        mix = 0.5 + 0.25 * (np.sin(d1 * 22.0 - phase * 2.0) + np.sin(d2 * 22.0 - phase * 2.0))
        arr = bg_rgb * (1.0 - mix[:, :, None]) + bg_rgb2 * mix[:, :, None]
        return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")

    v = (np.sin(gx * 5.0 + phase) + np.sin(gy * 5.0 - phase) + np.sin((gx + gy) * 4.0 + phase)) / 3.0
    mix = 0.5 + 0.5 * v
    arr = bg_rgb * (1.0 - mix[:, :, None]) + bg_rgb2 * mix[:, :, None]
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")


def run_shape_effect(args):
    num_frames = max(1, int(args.fps * args.duration))
    frames = []
    radius = max(8, min(args.width, args.height) // 8)

    bg_rgb = np.array(_parse_hex_color(args.bg_color), dtype=np.float32)
    bg_rgb2 = np.array(_parse_hex_color(args.bg_color2), dtype=np.float32)

    rng = np.random.default_rng(42)
    star_coords = [
        (float(rng.random()), float(rng.random()), float(rng.choice([1.0, 2.0, 3.0])), int(rng.choice([1, 2])))
        for _ in range(45)
    ]

    for i in range(num_frames):
        progress = i / num_frames
        img = _render_shape_background(
            args.width, args.height, progress, args.bg_effect, bg_rgb, bg_rgb2, star_coords
        )
        draw = ImageDraw.Draw(img)

        cx = int(progress * args.width)
        cy = args.height // 2
        bbox = (cx - radius, cy - radius, cx + radius, cy + radius)

        if args.shape == "circle":
            draw.ellipse(bbox, fill=args.color)
        elif args.shape == "square":
            draw.rectangle(bbox, fill=args.color)
        elif args.shape == "triangle":
            draw.polygon(_regular_polygon_points(cx, cy, radius, sides=3), fill=args.color)
        elif args.shape == "diamond":
            draw.polygon(_regular_polygon_points(cx, cy, radius, sides=4, rotation_deg=0), fill=args.color)
        elif args.shape == "pentagon":
            draw.polygon(_regular_polygon_points(cx, cy, radius, sides=5), fill=args.color)
        elif args.shape == "hexagon":
            draw.polygon(_regular_polygon_points(cx, cy, radius, sides=6), fill=args.color)
        elif args.shape == "star":
            draw.polygon(_star_points(cx, cy, radius, radius * 0.45, points_count=5), fill=args.color)

        frames.append(img)

    save_gif(frames, args)


def _colorize_fractal(escape_count, max_iter, palette, phase):
    inside = escape_count >= max_iter
    norm = (escape_count / max_iter) + phase

    if palette == "electric":
        r = (0.5 + 0.5 * np.sin(2 * np.pi * norm + 0.0)) * 255
        g = (0.5 + 0.5 * np.sin(2 * np.pi * norm + 2.1)) * 255
        b = (0.5 + 0.5 * np.sin(2 * np.pi * norm + 4.2)) * 255
    elif palette == "fire":
        t = norm % 1.0
        r = np.clip(t * 3.0, 0, 1) * 255
        g = np.clip(t * 3.0 - 1.0, 0, 1) * 255
        b = np.clip(t * 3.0 - 2.0, 0, 1) * 255
    elif palette == "ocean":
        t = 0.5 + 0.5 * np.sin(2 * np.pi * norm)
        r = (t ** 3) * 180
        g = (t ** 1.5) * 230
        b = (0.3 + 0.7 * t) * 255
    else:
        t = 0.5 + 0.5 * np.sin(2 * np.pi * norm)
        r = g = b = t * 255

    rgb = np.stack([r, g, b], axis=-1).astype(np.uint8)
    rgb[inside] = [0, 0, 0]
    return rgb


def _compute_escape_grid(z_init, c_grid, max_iter):
    z = z_init.copy()
    escape_count = np.full(z.shape, max_iter, dtype=np.float64)
    mask = np.ones(z.shape, dtype=bool)

    for iteration in range(max_iter):
        z[mask] = z[mask] ** 2 + c_grid[mask]
        escaped = np.abs(z) > 2.0
        newly_escaped = escaped & mask
        escape_count[newly_escaped] = iteration
        mask &= ~newly_escaped
        if not mask.any():
            break

    return escape_count


def run_mandelbrot_effect(args):
    num_frames = max(1, int(args.fps * args.duration))
    frames = []
    aspect = args.width / args.height

    preset_x, preset_y = MANDELBROT_PRESETS[args.preset]
    center_x = args.center_x if args.center_x is not None else preset_x
    center_y = args.center_y if args.center_y is not None else preset_y

    for i in range(num_frames):
        progress = i / max(1, num_frames - 1) if num_frames > 1 else 0.0
        current_zoom = args.start_zoom * ((args.end_zoom / args.start_zoom) ** progress)

        half_height = 1.5 / current_zoom
        half_width = half_height * aspect

        real = np.linspace(center_x - half_width, center_x + half_width, args.width)
        imag = np.linspace(center_y - half_height, center_y + half_height, args.height)
        c = real[np.newaxis, :] + 1j * imag[:, np.newaxis]

        escape_count = _compute_escape_grid(np.zeros_like(c), c, args.max_iter)
        phase = (i / num_frames) * args.color_cycle
        rgb_array = _colorize_fractal(escape_count, args.max_iter, args.palette, phase)
        frames.append(Image.fromarray(rgb_array, mode="RGB"))

    save_gif(frames, args)


def run_julia_effect(args):
    num_frames = max(1, int(args.fps * args.duration))
    frames = []
    aspect = args.width / args.height

    preset_real, preset_imag = JULIA_PRESETS[args.preset]
    base_c_real = args.c_real if args.c_real is not None else preset_real
    base_c_imag = args.c_imag if args.c_imag is not None else preset_imag

    for i in range(num_frames):
        progress = i / max(1, num_frames - 1) if num_frames > 1 else 0.0
        current_zoom = args.start_zoom * ((args.end_zoom / args.start_zoom) ** progress)

        half_height = 1.5 / current_zoom
        half_width = half_height * aspect

        real = np.linspace(args.center_x - half_width, args.center_x + half_width, args.width)
        imag = np.linspace(args.center_y - half_height, args.center_y + half_height, args.height)
        z0 = real[np.newaxis, :] + 1j * imag[:, np.newaxis]

        angle = (i / num_frames) * 2 * np.pi
        c_real = base_c_real + args.orbit_radius * math.cos(angle)
        c_imag = base_c_imag + args.orbit_radius * math.sin(angle)
        c_val = complex(c_real, c_imag)
        c_grid = np.full(z0.shape, c_val, dtype=np.complex128)

        escape_count = _compute_escape_grid(z0, c_grid, args.max_iter)
        phase = (i / num_frames) * args.color_cycle
        rgb_array = _colorize_fractal(escape_count, args.max_iter, args.palette, phase)
        frames.append(Image.fromarray(rgb_array, mode="RGB"))

    save_gif(frames, args)


def _harmonic_segment_color(idx, total_segments, frame_progress, palette, base_rgb):
    t = idx / max(1, total_segments - 1)
    if palette == "solid":
        return base_rgb
    elif palette == "rainbow":
        hue = (t + frame_progress) % 1.0
        r = int((0.5 + 0.5 * math.sin(2 * math.pi * hue)) * 255)
        g = int((0.5 + 0.5 * math.sin(2 * math.pi * hue + 2.094)) * 255)
        b = int((0.5 + 0.5 * math.sin(2 * math.pi * hue + 4.188)) * 255)
        return (r, g, b)
    elif palette == "neon":
        phase = t * math.pi + frame_progress * 2 * math.pi
        r = int((0.5 + 0.5 * math.sin(phase)) * 255)
        g = int((0.2 + 0.8 * math.cos(phase * 0.5) ** 2) * 255)
        b = int((0.6 + 0.4 * math.cos(phase)) * 255)
        return (r, g, b)
    else:
        r = int(min(255, t * 510))
        g = int(max(0, min(255, (t - 0.35) * 420)))
        b = int(max(0, min(255, (t - 0.75) * 600)))
        return (r, g, b)


def run_harmonic_effect(args):
    num_frames = max(1, int(args.fps * args.duration))
    frames = []

    p_mode, p_fx, p_fy, p_R, p_r, p_d, p_cycles = HARMONIC_PRESETS[args.preset]
    mode = args.mode if args.mode is not None else p_mode
    freq_x = args.freq_x if args.freq_x is not None else p_fx
    freq_y = args.freq_y if args.freq_y is not None else p_fy
    R = args.outer_radius if args.outer_radius is not None else p_R
    r = args.inner_radius if args.inner_radius is not None else p_r
    d = args.pen_offset if args.pen_offset is not None else p_d
    cycles = args.cycles if args.cycles is not None else p_cycles

    base_rgb = _parse_hex_color(args.color)
    bg_rgb = _parse_hex_color(args.bg_color)

    margin = 0.86
    half_w = (args.width / 2.0) * margin
    half_h = (args.height / 2.0) * margin
    cx0 = args.width / 2.0
    cy0 = args.height / 2.0

    if mode == "hypotrochoid":
        max_extent = max(1e-6, abs(R - r) + abs(d))
    elif mode == "epitrochoid":
        max_extent = max(1e-6, abs(R + r) + abs(d))
    else:
        max_extent = 1.0

    samples = max(400, args.samples)
    theta = np.linspace(0, 2 * np.pi * cycles, samples)

    for i in range(num_frames):
        progress = i / num_frames
        phase_shift = progress * 2 * np.pi * args.phase_speed

        if mode == "lissajous":
            x_norm = np.sin(freq_x * theta + phase_shift)
            y_norm = np.sin(freq_y * theta)
        elif mode == "hypotrochoid":
            diff = R - r
            ratio = diff / max(1e-6, r)
            x_raw = diff * np.cos(theta) + d * np.cos(ratio * theta + phase_shift)
            y_raw = diff * np.sin(theta) - d * np.sin(ratio * theta + phase_shift)
            x_norm = x_raw / max_extent
            y_norm = y_raw / max_extent
        else:
            total = R + r
            ratio = total / max(1e-6, r)
            x_raw = total * np.cos(theta) - d * np.cos(ratio * theta + phase_shift)
            y_raw = total * np.sin(theta) - d * np.sin(ratio * theta + phase_shift)
            x_norm = x_raw / max_extent
            y_norm = y_raw / max_extent

        if args.rotate:
            rot = progress * 2 * np.pi
            cos_r, sin_r = math.cos(rot), math.sin(rot)
            x_norm, y_norm = x_norm * cos_r - y_norm * sin_r, x_norm * sin_r + y_norm * cos_r

        px = cx0 + x_norm * half_w
        py = cy0 + y_norm * half_h

        trail_count = max(2, int(samples * np.clip(args.trail_length, 0.05, 1.0)))
        if args.trail_length < 1.0:
            head = int(progress * samples)
            indices = (np.arange(head - trail_count, head)) % samples
            px_vis, py_vis = px[indices], py[indices]
        else:
            px_vis, py_vis = px, py

        canvas = Image.new("RGB", (args.width, args.height), color=bg_rgb)
        stroke_layer = Image.new("RGB", (args.width, args.height), color=(0, 0, 0))
        draw = ImageDraw.Draw(stroke_layer)

        num_segs = len(px_vis) - 1
        for s in range(num_segs):
            fade = ((s + 1) / num_segs) ** 1.4 if args.trail_length < 1.0 else 1.0
            seg_rgb = _harmonic_segment_color(s, num_segs, progress, args.palette, base_rgb)
            faded_rgb = tuple(int(c * fade) for c in seg_rgb)
            draw.line(
                [(px_vis[s], py_vis[s]), (px_vis[s + 1], py_vis[s + 1])],
                fill=faded_rgb,
                width=args.line_width,
            )

        arr_bg = np.asarray(canvas, dtype=np.uint16)
        arr_stroke = np.asarray(stroke_layer, dtype=np.uint16)
        if args.glow > 0:
            glow_layer = stroke_layer.filter(ImageFilter.GaussianBlur(radius=args.glow))
            arr_glow = np.asarray(glow_layer, dtype=np.uint16)
            combined = np.clip(arr_bg + arr_stroke + arr_glow, 0, 255).astype(np.uint8)
        else:
            combined = np.clip(arr_bg + arr_stroke, 0, 255).astype(np.uint8)

        frames.append(Image.fromarray(combined, mode="RGB"))

    save_gif(frames, args)


def _generation_rgb(gen_idx, palette, phase_offset=0.0):
    if palette == "bio-neon":
        hue = (0.48 + gen_idx * 0.13 + phase_offset) % 1.0
        r, g, b = colorsys.hsv_to_rgb(hue, 0.85, 0.95)
    elif palette == "microscope":
        hue = (0.55 + gen_idx * 0.16 + phase_offset) % 1.0
        r, g, b = colorsys.hsv_to_rgb(hue, 0.68, 0.92)
    elif palette == "sunset":
        hue = (0.03 + gen_idx * 0.11 + phase_offset) % 1.0
        r, g, b = colorsys.hsv_to_rgb(hue, 0.82, 0.96)
    else:
        hue = (0.35 + gen_idx * 0.15 + phase_offset) % 1.0
        r, g, b = colorsys.hsv_to_rgb(hue, 0.48, 0.96)
    return np.array([r * 255.0, g * 255.0, b * 255.0], dtype=np.float32)


def run_cells_effect(args):
    num_frames = max(1, int(args.fps * args.duration))
    frames = []
    rng = np.random.default_rng(args.seed)

    gx, gy = np.meshgrid(
        np.arange(args.width, dtype=np.float32),
        np.arange(args.height, dtype=np.float32),
    )

    min_dim = float(min(args.width, args.height))
    base_radius = min_dim * 0.17

    init_count = max(1, min(args.initial_cells, args.max_cells))
    positions = np.zeros((init_count, 2), dtype=np.float32)
    velocities = np.zeros((init_count, 2), dtype=np.float32)
    generations = np.zeros(init_count, dtype=np.int32)
    maturity = rng.uniform(0.15, 0.45, size=init_count).astype(np.float32)
    radii = np.full(init_count, base_radius, dtype=np.float32)

    cx0, cy0 = args.width * 0.5, args.height * 0.5
    if init_count == 1:
        positions[0] = [cx0, cy0]
    else:
        for idx in range(init_count):
            ang = (2.0 * math.pi * idx) / init_count
            spread = base_radius * 0.85
            positions[idx] = [cx0 + math.cos(ang) * spread, cy0 + math.sin(ang) * spread]

    divisions = max(1, args.divisions)
    growth_per_frame = (divisions + 0.35) / max(1, num_frames)
    bg_rgb = np.array(_parse_hex_color(args.bg_color), dtype=np.float32)

    for _ in range(num_frames):
        maturity += growth_per_frame * rng.uniform(0.85, 1.15, size=len(positions)).astype(np.float32)

        new_positions, new_velocities, new_generations, new_maturity, new_radii = [], [], [], [], []
        for idx in range(len(positions)):
            gen = generations[idx]
            target_r = max(min_dim * 0.032, base_radius / (1.32 ** gen))

            if maturity[idx] >= 1.0 and (len(positions) + len(new_positions) + 1) <= args.max_cells:
                split_angle = rng.uniform(0, 2.0 * math.pi)
                nx, ny = math.cos(split_angle), math.sin(split_angle)
                daughter_gen = gen + 1
                daughter_target_r = max(min_dim * 0.032, base_radius / (1.32 ** daughter_gen))
                offset = daughter_target_r * 0.42
                kick = args.drift * 1.4

                for sign in (-1.0, 1.0):
                    new_positions.append(positions[idx] + np.array([nx * offset * sign, ny * offset * sign], dtype=np.float32))
                    new_velocities.append(velocities[idx] * 0.4 + np.array([nx * kick * sign, ny * kick * sign], dtype=np.float32))
                    new_generations.append(daughter_gen)
                    new_maturity.append(float(rng.uniform(0.0, 0.18)))
                    new_radii.append(daughter_target_r * 0.62)
            else:
                grown_r = radii[idx] + (target_r - radii[idx]) * 0.25
                new_positions.append(positions[idx])
                new_velocities.append(velocities[idx])
                new_generations.append(gen)
                new_maturity.append(min(maturity[idx], 0.99))
                new_radii.append(grown_r)

        positions = np.array(new_positions, dtype=np.float32)
        velocities = np.array(new_velocities, dtype=np.float32)
        generations = np.array(new_generations, dtype=np.int32)
        maturity = np.array(new_maturity, dtype=np.float32)
        radii = np.array(new_radii, dtype=np.float32)

        n_cells = len(positions)
        if n_cells > 1:
            diff = positions[:, np.newaxis, :] - positions[np.newaxis, :, :]
            dist = np.linalg.norm(diff, axis=-1) + 1e-5
            desired = (radii[:, np.newaxis] + radii[np.newaxis, :]) * 0.92
            overlap = np.maximum(0.0, desired - dist)
            np.fill_diagonal(overlap, 0.0)
            force_dir = diff / dist[:, :, np.newaxis]
            velocities += np.sum(force_dir * (overlap[:, :, np.newaxis] * 0.18), axis=1)

        to_center = np.array([cx0, cy0], dtype=np.float32) - positions
        velocities += to_center * 0.008
        velocities += rng.normal(0.0, args.drift * 0.25, size=velocities.shape).astype(np.float32)
        velocities *= 0.84
        positions += velocities

        pad = radii[:, np.newaxis] * 0.7
        positions[:, 0] = np.clip(positions[:, 0], pad[:, 0], args.width - pad[:, 0])
        positions[:, 1] = np.clip(positions[:, 1], pad[:, 0], args.height - pad[:, 0])

        dx = gx[np.newaxis, :, :] - positions[:, 0, np.newaxis, np.newaxis]
        dy = gy[np.newaxis, :, :] - positions[:, 1, np.newaxis, np.newaxis]
        norm_dist = np.sqrt(dx * dx + dy * dy) / radii[:, np.newaxis, np.newaxis]

        nearest_idx = np.argmin(norm_dist, axis=0)
        nearest_dist = np.min(norm_dist, axis=0)

        if n_cells > 1:
            part = np.partition(norm_dist, 1, axis=0)
            wall_gap = part[1] - nearest_dist
        else:
            wall_gap = np.full_like(nearest_dist, 10.0)

        cell_colors = np.stack([_generation_rgb(int(g), args.palette) for g in generations], axis=0)
        pixel_base_rgb = cell_colors[nearest_idx]

        cyto_shade = np.clip(1.08 - 0.38 * (nearest_dist ** 1.6), 0.45, 1.15)[:, :, np.newaxis]
        cell_rgb = np.clip(pixel_base_rgb * cyto_shade, 0, 255)

        mem_thresh = max(0.01, args.membrane_width * 0.06)
        membrane_factor = np.clip(wall_gap / mem_thresh, 0.0, 1.0)[:, :, np.newaxis]
        cell_rgb = cell_rgb * (0.38 + 0.62 * membrane_factor)

        if args.nucleus:
            nuc_radius = 0.28 + 0.08 * maturity[nearest_idx]
            nuc_mask = np.clip(1.0 - (nearest_dist / nuc_radius) ** 2.2, 0.0, 1.0)[:, :, np.newaxis]
            bright_core = np.clip(pixel_base_rgb * 0.55 + 145.0, 0, 255)
            cell_rgb = cell_rgb * (1.0 - 0.72 * nuc_mask) + bright_core * (0.72 * nuc_mask)

        colony_alpha = np.clip((1.04 - nearest_dist) / 0.10, 0.0, 1.0)[:, :, np.newaxis]
        outer_rim = np.clip(1.0 - np.abs(nearest_dist - 0.96) / 0.06, 0.0, 1.0)[:, :, np.newaxis]
        cell_rgb = np.clip(cell_rgb + pixel_base_rgb * 0.25 * outer_rim, 0, 255)

        final_rgb = (cell_rgb * colony_alpha + bg_rgb * (1.0 - colony_alpha)).astype(np.uint8)
        frames.append(Image.fromarray(final_rgb, mode="RGB"))

    save_gif(frames, args)


def _random_hex_color(rng, min_val=0.3, max_val=1.0):
    h = rng.random()
    s = rng.uniform(0.65, 1.0)
    v = rng.uniform(min_val, max_val)
    r, g, b = colorsys.hsv_to_rgb(h, s, v)
    return f"#{int(r * 255):02X}{int(g * 255):02X}{int(b * 255):02X}"


def generate_random_args(base_args):
    rng = random.Random(base_args.seed)
    available_effects = ["math", "shape", "mandelbrot", "julia", "harmonic", "cells"]
    chosen_effect = rng.choice(available_effects)

    # Preserve user-supplied global & post-processing options, or randomize post-processing if untouched
    mirror_val = base_args.mirror if base_args.mirror != "none" else rng.choice(["none", "none", "horizontal", "quad"])
    trail_val = base_args.trail if base_args.trail > 0 else rng.choice([0.0, 0.0, 0.35, 0.55])
    retro_val = base_args.retro if base_args.retro > 1 else rng.choice([1, 1, 1, 4, 6])
    ping_pong_val = base_args.ping_pong or (rng.random() < 0.35)

    cli_tokens = [
        chosen_effect,
        "-w", str(base_args.width),
        "-H", str(base_args.height),
        "-f", str(base_args.fps),
        "-d", str(base_args.duration),
        "-o", str(base_args.output),
        "--mirror", mirror_val,
        "--trail", str(trail_val),
        "--retro", str(retro_val),
    ]
    if ping_pong_val:
        cli_tokens.append("--ping-pong")

    if chosen_effect == "math":
        freq1, freq2, freq3 = rng.randint(4, 16), rng.randint(4, 16), rng.randint(5, 20)
        op1, op2 = rng.choice(["sin", "cos"]), rng.choice(["sin", "cos"])
        exprs = [
            f"{op1}(x * {freq1} + t)",
            f"{op2}(y * {freq2} - t)",
            f"sin(r * {freq3} + theta * {rng.randint(1, 6)} - t)",
        ]
        rng.shuffle(exprs)
        cli_tokens += ["--red", exprs[0], "--green", exprs[1], "--blue", exprs[2]]

    elif chosen_effect == "shape":
        cli_tokens += [
            "--shape", rng.choice(SHAPE_CHOICES),
            "--color", _random_hex_color(rng, 0.75, 1.0),
            "--bg-effect", rng.choice(SHAPE_BG_CHOICES),
            "--bg-color", _random_hex_color(rng, 0.06, 0.22),
            "--bg-color2", _random_hex_color(rng, 0.35, 0.75),
        ]

    elif chosen_effect == "mandelbrot":
        preset = rng.choice(list(MANDELBROT_PRESETS.keys()))
        start_z = round(rng.uniform(0.8, 2.5), 2)
        end_z = round(start_z * rng.uniform(6.0, 30.0), 2)
        cli_tokens += [
            "--preset", preset,
            "--start-zoom", str(start_z),
            "--end-zoom", str(end_z),
            "--max-iter", str(rng.randint(60, 100)),
            "--palette", rng.choice(["electric", "fire", "ocean", "grayscale"]),
            "--color-cycle", str(round(rng.uniform(0.5, 2.0), 2)),
        ]

    elif chosen_effect == "julia":
        if rng.random() < 0.5:
            c_real, c_imag = JULIA_PRESETS[rng.choice(list(JULIA_PRESETS.keys()))]
        else:
            ang = rng.uniform(0, 2 * math.pi)
            c_real = round(0.7885 * math.cos(ang), 4)
            c_imag = round(0.7885 * math.sin(ang), 4)
        cli_tokens += [
            "--c-real", str(c_real),
            "--c-imag", str(c_imag),
            "--orbit-radius", str(round(rng.uniform(0.02, 0.08), 3)),
            "--start-zoom", "1.0",
            "--end-zoom", str(round(rng.uniform(1.0, 2.5), 2)),
            "--max-iter", str(rng.randint(60, 95)),
            "--palette", rng.choice(["electric", "fire", "ocean", "grayscale"]),
            "--color-cycle", str(round(rng.uniform(0.5, 2.0), 2)),
        ]

    elif chosen_effect == "harmonic":
        cli_tokens += [
            "--mode", rng.choice(["lissajous", "hypotrochoid", "epitrochoid"]),
            "--freq-x", str(rng.randint(2, 7)),
            "--freq-y", str(rng.randint(3, 8)),
            "--outer-radius", "1.0",
            "--inner-radius", str(round(rng.uniform(0.18, 0.45), 2)),
            "--pen-offset", str(round(rng.uniform(0.45, 0.95), 2)),
            "--cycles", str(rng.randint(5, 10)),
            "--phase-speed", str(rng.choice([1.0, 2.0])),
            "--trail-length", str(round(rng.choice([1.0, 1.0, 0.35, 0.55]), 2)),
            "--line-width", str(rng.randint(2, 3)),
            "--glow", str(round(rng.uniform(2.0, 4.0), 1)),
            "--palette", rng.choice(["neon", "rainbow", "fire", "solid"]),
            "--color", _random_hex_color(rng, 0.8, 1.0),
            "--bg-color", _random_hex_color(rng, 0.04, 0.14),
        ]
        if rng.random() < 0.5:
            cli_tokens.append("--rotate")

    elif chosen_effect == "cells":
        cli_tokens += [
            "--initial-cells", str(rng.randint(1, 3)),
            "--divisions", str(rng.randint(3, 5)),
            "--max-cells", str(rng.choice([20, 28, 36])),
            "--palette", rng.choice(["bio-neon", "microscope", "sunset", "pastel"]),
            "--membrane-width", str(round(rng.uniform(1.0, 2.5), 1)),
            "--drift", str(round(rng.uniform(0.8, 2.0), 2)),
            "--bg-color", _random_hex_color(rng, 0.03, 0.12),
            "--seed", str(rng.randint(1, 9999)),
        ]
        if rng.random() < 0.25:
            cli_tokens.append("--no-nucleus")

    print(f"Randomly selected command: {' '.join(cli_tokens)}")
    return cli_tokens


def build_parser():
    shared_parser = argparse.ArgumentParser(add_help=False)
    shared_parser.add_argument("-w", "--width", type=int, default=400, help="Output width in pixels (default: 400)")
    shared_parser.add_argument("-H", "--height", type=int, default=400, help="Output height in pixels (default: 400)")
    shared_parser.add_argument("-f", "--fps", type=int, default=25, help="Frames per second (default: 25)")
    shared_parser.add_argument("-d", "--duration", type=float, default=2.0, help="Total duration in seconds (default: 2.0)")
    shared_parser.add_argument("-o", "--output", type=str, default="output.gif", help="Output filename (default: output.gif)")

    # Global post-processing flags available across all effects
    shared_parser.add_argument("--mirror", choices=["none", "horizontal", "vertical", "quad"], default="none", help="Kaleidoscope symmetry mode (default: none)")
    shared_parser.add_argument("--ping-pong", action="store_true", help="Append reversed frames for a seamless forward-backward loop")
    shared_parser.add_argument("--trail", type=float, default=0.0, help="Phosphor persistence decay between frames (0.0 to 0.9, default: 0.0)")
    shared_parser.add_argument("--retro", type=int, default=1, help="8-bit pixelation block size & 16-color quantization; 1 disables (default: 1)")

    fractal_parser = argparse.ArgumentParser(add_help=False)
    fractal_parser.add_argument("--start-zoom", type=float, default=1.0, help="Starting magnification level (default: 1.0)")
    fractal_parser.add_argument("--end-zoom", type=float, default=1.0, help="Ending magnification level (default: 1.0)")
    fractal_parser.add_argument("--max-iter", type=int, default=80, help="Maximum escape iterations per pixel (default: 80)")
    fractal_parser.add_argument("--palette", choices=["electric", "fire", "ocean", "grayscale"], default="electric", help="Color palette (default: electric)")
    fractal_parser.add_argument("--color-cycle", type=float, default=1.0, help="Number of color palette cycles over duration (default: 1.0)")

    main_parser = argparse.ArgumentParser(
        parents=[shared_parser],
        description="Modular CLI tool for generating animated GIFs with multiple visual effects and global post-processing.",
    )
    main_parser.add_argument(
        "-r", "--random",
        action="store_true",
        help="Randomly choose an effect and generate randomized parameters (no subcommand required)",
    )
    main_parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional random seed when using --random for reproducible surprises",
    )

    subparsers = main_parser.add_subparsers(dest="effect", required=False, help="Available visual effects")

    math_parser = subparsers.add_parser("math", parents=[shared_parser], help="Generate pixel shaders from math formulas")
    math_parser.add_argument("--preset", choices=list(MATH_PRESETS.keys()), default=None, help="Named formula preset")
    math_parser.add_argument("--red", type=str, default=None, help="Formula for Red channel (overrides preset)")
    math_parser.add_argument("--green", type=str, default=None, help="Formula for Green channel (overrides preset)")
    math_parser.add_argument("--blue", type=str, default=None, help="Formula for Blue channel (overrides preset)")
    math_parser.set_defaults(func=run_math_effect)

    shape_parser = subparsers.add_parser("shape", parents=[shared_parser], help="Animate geometric shapes over varied backgrounds")
    shape_parser.add_argument("--shape", choices=SHAPE_CHOICES, default="circle", help=f"Shape to draw: {', '.join(SHAPE_CHOICES)} (default: circle)")
    shape_parser.add_argument("--color", type=str, default="#FF6464", help="Shape fill color (default: #FF6464)")
    shape_parser.add_argument("--bg-effect", choices=SHAPE_BG_CHOICES, default="solid", help=f"Animated background effect: {', '.join(SHAPE_BG_CHOICES)} (default: solid)")
    shape_parser.add_argument("--bg-color", type=str, default="#191932", help="Primary background color (default: #191932)")
    shape_parser.add_argument("--bg-color2", type=str, default="#3B4278", help="Secondary accent color for patterned/animated backgrounds (default: #3B4278)")
    shape_parser.set_defaults(func=run_shape_effect)

    mandel_parser = subparsers.add_parser("mandelbrot", parents=[shared_parser, fractal_parser], help="Generate animated Mandelbrot set zooms")
    mandel_parser.add_argument("--preset", choices=list(MANDELBROT_PRESETS.keys()), default="seahorse", help="Named Mandelbrot zoom target (default: seahorse)")
    mandel_parser.add_argument("--center-x", type=float, default=None, help="Custom real zoom center (overrides preset)")
    mandel_parser.add_argument("--center-y", type=float, default=None, help="Custom imaginary zoom center (overrides preset)")
    mandel_parser.set_defaults(func=run_mandelbrot_effect)

    julia_parser = subparsers.add_parser("julia", parents=[shared_parser, fractal_parser], help="Generate animated Julia set fractals")
    julia_parser.add_argument("--preset", choices=list(JULIA_PRESETS.keys()), default="spiral", help="Named Julia constant preset (default: spiral)")
    julia_parser.add_argument("--c-real", type=float, default=None, help="Custom real part of c (overrides preset)")
    julia_parser.add_argument("--c-imag", type=float, default=None, help="Custom imaginary part of c (overrides preset)")
    julia_parser.add_argument("--orbit-radius", type=float, default=0.05, help="Circular morph radius around c over the loop; 0 for static shape (default: 0.05)")
    julia_parser.add_argument("--center-x", type=float, default=0.0, help="Horizontal view center (default: 0.0)")
    julia_parser.add_argument("--center-y", type=float, default=0.0, help="Vertical view center (default: 0.0)")
    julia_parser.set_defaults(func=run_julia_effect)

    harmonic_parser = subparsers.add_parser("harmonic", parents=[shared_parser], help="Generate animated Lissajous curves and Spirographs")
    harmonic_parser.add_argument("--preset", choices=list(HARMONIC_PRESETS.keys()), default="spiro-flower", help="Named curve preset (default: spiro-flower)")
    harmonic_parser.add_argument("--mode", choices=["lissajous", "hypotrochoid", "epitrochoid"], default=None, help="Curve type")
    harmonic_parser.add_argument("--freq-x", type=float, default=None, help="Horizontal frequency for Lissajous mode")
    harmonic_parser.add_argument("--freq-y", type=float, default=None, help="Vertical frequency for Lissajous mode")
    harmonic_parser.add_argument("--outer-radius", type=float, default=None, help="Fixed outer ring radius R for spirographs")
    harmonic_parser.add_argument("--inner-radius", type=float, default=None, help="Rolling gear radius r for spirographs")
    harmonic_parser.add_argument("--pen-offset", type=float, default=None, help="Pen distance d from rolling gear center")
    harmonic_parser.add_argument("--cycles", type=int, default=None, help="Number of 2*pi revolutions to close the curve")
    harmonic_parser.add_argument("--phase-speed", type=float, default=1.0, help="Phase shift cycles over the GIF duration (default: 1.0)")
    harmonic_parser.add_argument("--trail-length", type=float, default=1.0, help="Fraction of curve visible (0.05 to 1.0, default: 1.0)")
    harmonic_parser.add_argument("--line-width", type=int, default=2, help="Stroke thickness in pixels (default: 2)")
    harmonic_parser.add_argument("--glow", type=float, default=3.0, help="Neon blur glow radius; 0 to disable (default: 3.0)")
    harmonic_parser.add_argument("--palette", choices=["neon", "rainbow", "fire", "solid"], default="neon", help="Stroke color palette (default: neon)")
    harmonic_parser.add_argument("--color", type=str, default="#00FFCC", help="Hex stroke color for solid palette (default: #00FFCC)")
    harmonic_parser.add_argument("--bg-color", type=str, default="#0B0C1A", help="Background hex color (default: #0B0C1A)")
    harmonic_parser.add_argument("--rotate", action="store_true", help="Rotate the entire curve 360 degrees over the duration")
    harmonic_parser.add_argument("--samples", type=int, default=900, help="Number of line segments sampled per frame (default: 900)")
    harmonic_parser.set_defaults(func=run_harmonic_effect)

    cells_parser = subparsers.add_parser("cells", parents=[shared_parser], help="Simulate biological cells dividing via mitosis")
    cells_parser.add_argument("--initial-cells", type=int, default=1, help="Starting parent cells at frame 0 (default: 1)")
    cells_parser.add_argument("--divisions", type=int, default=4, help="Target waves of cell division over the duration (default: 4)")
    cells_parser.add_argument("--max-cells", type=int, default=32, help="Maximum total cells allowed (default: 32)")
    cells_parser.add_argument("--palette", choices=["bio-neon", "microscope", "sunset", "pastel"], default="bio-neon", help="Generation color shift palette (default: bio-neon)")
    cells_parser.add_argument("--membrane-width", type=float, default=1.5, help="Thickness of intercellular walls (default: 1.5)")
    cells_parser.add_argument("--no-nucleus", action="store_false", dest="nucleus", help="Hide glowing inner cell nuclei")
    cells_parser.add_argument("--drift", type=float, default=1.2, help="Organic swimming and division push speed (default: 1.2)")
    cells_parser.add_argument("--bg-color", type=str, default="#070B14", help="Petri dish background color (default: #070B14)")
    cells_parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible cell split angles (default: 42)")
    cells_parser.set_defaults(func=run_cells_effect, nucleus=True)

    return main_parser


if __name__ == "__main__":
    parser = build_parser()
    args = parser.parse_args()

    if args.random:
        random_cli = generate_random_args(args)
        args = parser.parse_args(random_cli)
    elif not args.effect:
        parser.print_help(sys.stderr)
        sys.exit(2)

    args.func(args)
