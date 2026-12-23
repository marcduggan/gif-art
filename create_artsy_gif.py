import argparse
import math
import numpy as np
from PIL import Image, ImageDraw, ImageFilter


# Built-in presets for Julia sets, Mandelbrot locations, Math shaders, and Harmonic curves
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
    # (mode, freq_x, freq_y, outer_r, inner_r, pen_offset, cycles)
    "lissajous-knot": ("lissajous", 3.0, 4.0, 1.0, 0.35, 0.75, 1),
    "lissajous-crown": ("lissajous", 5.0, 6.0, 1.0, 0.35, 0.75, 1),
    "spiro-flower": ("hypotrochoid", 3.0, 4.0, 1.0, 0.35, 0.85, 7),
    "spiro-star": ("hypotrochoid", 3.0, 4.0, 1.0, 0.28, 0.90, 7),
    "spiro-lace": ("epitrochoid", 3.0, 4.0, 1.0, 0.22, 0.65, 11),
}


def save_gif(frames, output_filename, fps):
    """Helper to save a list of PIL Images as a looping animated GIF."""
    if not frames:
        raise ValueError("No frames generated to save.")
    frame_delay_ms = max(1, int(1000 / fps))
    frames[0].save(
        output_filename,
        save_all=True,
        append_images=frames[1:],
        duration=frame_delay_ms,
        loop=0,
    )
    print(f"Saved '{output_filename}' ({frames[0].width}x{frames[0].height}, {len(frames)} frames @ {fps} FPS)")


def run_math_effect(args):
    """Generate pixel-shader animations driven by mathematical formulas."""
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
        "x": x,
        "y": y,
        "r": r,
        "theta": theta,
        "sin": np.sin,
        "cos": np.cos,
        "tan": np.tan,
        "sqrt": np.sqrt,
        "abs": np.abs,
        "exp": np.exp,
        "pi": np.pi,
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

    save_gif(frames, args.output, args.fps)


def _regular_polygon_points(cx, cy, radius, sides, rotation_deg=-90):
    """Calculate vertices for a regular polygon centered at (cx, cy)."""
    points = []
    for s in range(sides):
        angle = math.radians(rotation_deg + (360 / sides) * s)
        px = cx + radius * math.cos(angle)
        py = cy + radius * math.sin(angle)
        points.append((px, py))
    return points


def _star_points(cx, cy, outer_radius, inner_radius, points_count=5, rotation_deg=-90):
    """Calculate alternating outer and inner vertices for a star shape."""
    vertices = []
    total_vertices = points_count * 2
    for v in range(total_vertices):
        angle = math.radians(rotation_deg + (360 / total_vertices) * v)
        r = outer_radius if v % 2 == 0 else inner_radius
        px = cx + r * math.cos(angle)
        py = cy + r * math.sin(angle)
        vertices.append((px, py))
    return vertices


def run_shape_effect(args):
    """Generate moving geometric shape animations."""
    num_frames = max(1, int(args.fps * args.duration))
    frames = []
    radius = max(8, min(args.width, args.height) // 8)

    for i in range(num_frames):
        img = Image.new("RGB", (args.width, args.height), color=args.bg_color)
        draw = ImageDraw.Draw(img)

        cx = int((i / num_frames) * args.width)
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

    save_gif(frames, args.output, args.fps)


def _colorize_fractal(escape_count, max_iter, palette, phase):
    """Map escape iterations to RGB colors with smooth palette cycling."""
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
    else:  # grayscale
        t = 0.5 + 0.5 * np.sin(2 * np.pi * norm)
        r = g = b = t * 255

    rgb = np.stack([r, g, b], axis=-1).astype(np.uint8)
    rgb[inside] = [0, 0, 0]
    return rgb


def _compute_escape_grid(z_init, c_grid, max_iter):
    """Run vectorized z = z^2 + c escape-time iteration."""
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
    """Generate animated Mandelbrot set zooms and color-cycling fractals."""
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

    save_gif(frames, args.output, args.fps)


def run_julia_effect(args):
    """Generate animated Julia set fractals with morphing c-constants and zoom."""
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

    save_gif(frames, args.output, args.fps)


def _parse_hex_color(hex_str):
    """Convert '#RRGGBB' hex string into an (R, G, B) integer tuple."""
    clean = hex_str.lstrip("#")
    if len(clean) == 3:
        clean = "".join(ch * 2 for ch in clean)
    return tuple(int(clean[i : i + 2], 16) for i in (0, 2, 4))


def _harmonic_segment_color(idx, total_segments, frame_progress, palette, base_rgb):
    """Compute per-segment RGB color along a harmonic trail."""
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
    else:  # fire
        r = int(min(255, t * 510))
        g = int(max(0, min(255, (t - 0.35) * 420)))
        b = int(max(0, min(255, (t - 0.75) * 600)))
        return (r, g, b)


def run_harmonic_effect(args):
    """Generate animated Lissajous harmonic curves and Spirograph (trochoid) loops."""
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

    # Compute normalization scale so curves fit neatly inside the canvas with padding
    margin = 0.86
    half_w = (args.width / 2.0) * margin
    half_h = (args.height / 2.0) * margin
    cx0 = args.width / 2.0
    cy0 = args.height / 2.0

    if mode == "hypotrochoid":
        max_extent = max(1e-6, abs(R - r) + abs(d))
    elif mode == "epitrochoid":
        max_extent = max(1e-6, abs(R + r) + abs(d))
    else:  # lissajous
        max_extent = 1.0

    # Sample parameter theta across the full closed curve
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
        else:  # epitrochoid
            total = R + r
            ratio = total / max(1e-6, r)
            x_raw = total * np.cos(theta) - d * np.cos(ratio * theta + phase_shift)
            y_raw = total * np.sin(theta) - d * np.sin(ratio * theta + phase_shift)
            x_norm = x_raw / max_extent
            y_norm = y_raw / max_extent

        # Apply optional global rotation over the animation
        if args.rotate:
            rot = progress * 2 * np.pi
            cos_r, sin_r = math.cos(rot), math.sin(rot)
            x_rot = x_norm * cos_r - y_norm * sin_r
            y_rot = x_norm * sin_r + y_norm * cos_r
            x_norm, y_norm = x_rot, y_rot

        px = cx0 + x_norm * half_w
        py = cy0 + y_norm * half_h

        # Slice visible trail window if trail_length < 1.0
        trail_count = max(2, int(samples * np.clip(args.trail_length, 0.05, 1.0)))
        if args.trail_length < 1.0:
            head = int(progress * samples)
            indices = (np.arange(head - trail_count, head)) % samples
            px_vis = px[indices]
            py_vis = py[indices]
        else:
            px_vis = px
            py_vis = py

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

        if args.glow > 0:
            glow_layer = stroke_layer.filter(ImageFilter.GaussianBlur(radius=args.glow))
            # Screen/additive blend for neon oscilloscope glow
            arr_bg = np.asarray(canvas, dtype=np.uint16)
            arr_stroke = np.asarray(stroke_layer, dtype=np.uint16)
            arr_glow = np.asarray(glow_layer, dtype=np.uint16)
            combined = np.clip(arr_bg + arr_stroke + arr_glow, 0, 255).astype(np.uint8)
            canvas = Image.fromarray(combined, mode="RGB")
        else:
            arr_bg = np.asarray(canvas, dtype=np.uint16)
            arr_stroke = np.asarray(stroke_layer, dtype=np.uint16)
            combined = np.clip(arr_bg + arr_stroke, 0, 255).astype(np.uint8)
            canvas = Image.fromarray(combined, mode="RGB")

        frames.append(canvas)

    save_gif(frames, args.output, args.fps)


def build_parser():
    # Shared global options inherited by every effect subcommand
    shared_parser = argparse.ArgumentParser(add_help=False)
    shared_parser.add_argument("-w", "--width", type=int, default=400, help="Output width in pixels (default: 400)")
    shared_parser.add_argument("-H", "--height", type=int, default=400, help="Output height in pixels (default: 400)")
    shared_parser.add_argument("-f", "--fps", type=int, default=25, help="Frames per second (default: 25)")
    shared_parser.add_argument("-d", "--duration", type=float, default=2.0, help="Total duration in seconds (default: 2.0)")
    shared_parser.add_argument("-o", "--output", type=str, default="output.gif", help="Output filename (default: output.gif)")

    # Shared fractal options inherited by Mandelbrot and Julia subcommands
    fractal_parser = argparse.ArgumentParser(add_help=False)
    fractal_parser.add_argument("--start-zoom", type=float, default=1.0, help="Starting magnification level (default: 1.0)")
    fractal_parser.add_argument("--end-zoom", type=float, default=1.0, help="Ending magnification level (default: 1.0)")
    fractal_parser.add_argument("--max-iter", type=int, default=80, help="Maximum escape iterations per pixel (default: 80)")
    fractal_parser.add_argument("--palette", choices=["electric", "fire", "ocean", "grayscale"], default="electric", help="Color palette (default: electric)")
    fractal_parser.add_argument("--color-cycle", type=float, default=1.0, help="Number of color palette cycles over duration (default: 1.0)")

    main_parser = argparse.ArgumentParser(
        description="Modular CLI tool for generating animated GIFs with multiple visual effects."
    )
    subparsers = main_parser.add_subparsers(dest="effect", required=True, help="Available visual effects")

    # Subcommand 1: math
    math_parser = subparsers.add_parser("math", parents=[shared_parser], help="Generate pixel shaders from math formulas")
    math_parser.add_argument("--preset", choices=list(MATH_PRESETS.keys()), default=None, help="Named formula preset")
    math_parser.add_argument("--red", type=str, default=None, help="Formula for Red channel (overrides preset)")
    math_parser.add_argument("--green", type=str, default=None, help="Formula for Green channel (overrides preset)")
    math_parser.add_argument("--blue", type=str, default=None, help="Formula for Blue channel (overrides preset)")
    math_parser.set_defaults(func=run_math_effect)

    # Subcommand 2: shape
    shape_choices = ["circle", "square", "triangle", "diamond", "pentagon", "hexagon", "star"]
    shape_parser = subparsers.add_parser("shape", parents=[shared_parser], help="Animate moving geometric shapes")
    shape_parser.add_argument("--shape", choices=shape_choices, default="circle", help=f"Shape to draw: {', '.join(shape_choices)} (default: circle)")
    shape_parser.add_argument("--color", type=str, default="#FF6464", help="Shape fill color (default: #FF6464)")
    shape_parser.add_argument("--bg-color", type=str, default="#191932", help="Background color (default: #191932)")
    shape_parser.set_defaults(func=run_shape_effect)

    # Subcommand 3: mandelbrot
    mandel_parser = subparsers.add_parser(
        "mandelbrot", parents=[shared_parser, fractal_parser], help="Generate animated Mandelbrot set zooms"
    )
    mandel_parser.add_argument("--preset", choices=list(MANDELBROT_PRESETS.keys()), default="seahorse", help="Named Mandelbrot zoom target (default: seahorse)")
    mandel_parser.add_argument("--center-x", type=float, default=None, help="Custom real zoom center (overrides preset)")
    mandel_parser.add_argument("--center-y", type=float, default=None, help="Custom imaginary zoom center (overrides preset)")
    mandel_parser.set_defaults(func=run_mandelbrot_effect)

    # Subcommand 4: julia
    julia_parser = subparsers.add_parser(
        "julia", parents=[shared_parser, fractal_parser], help="Generate animated Julia set fractals"
    )
    julia_parser.add_argument("--preset", choices=list(JULIA_PRESETS.keys()), default="spiral", help="Named Julia constant preset (default: spiral)")
    julia_parser.add_argument("--c-real", type=float, default=None, help="Custom real part of c (overrides preset)")
    julia_parser.add_argument("--c-imag", type=float, default=None, help="Custom imaginary part of c (overrides preset)")
    julia_parser.add_argument("--orbit-radius", type=float, default=0.05, help="Circular morph radius around c over the loop; 0 for static shape (default: 0.05)")
    julia_parser.add_argument("--center-x", type=float, default=0.0, help="Horizontal view center (default: 0.0)")
    julia_parser.add_argument("--center-y", type=float, default=0.0, help="Vertical view center (default: 0.0)")
    julia_parser.set_defaults(func=run_julia_effect)

    # Subcommand 5: harmonic (Lissajous curves & Spirographs)
    harmonic_parser = subparsers.add_parser(
        "harmonic", parents=[shared_parser], help="Generate animated Lissajous harmonic curves and Spirographs"
    )
    harmonic_parser.add_argument(
        "--preset",
        choices=list(HARMONIC_PRESETS.keys()),
        default="spiro-flower",
        help="Named curve preset (default: spiro-flower)",
    )
    harmonic_parser.add_argument(
        "--mode",
        choices=["lissajous", "hypotrochoid", "epitrochoid"],
        default=None,
        help="Curve type: lissajous, hypotrochoid (inside spirograph), or epitrochoid (outside spirograph)",
    )
    harmonic_parser.add_argument("--freq-x", type=float, default=None, help="Horizontal frequency for Lissajous mode")
    harmonic_parser.add_argument("--freq-y", type=float, default=None, help="Vertical frequency for Lissajous mode")
    harmonic_parser.add_argument("--outer-radius", type=float, default=None, help="Fixed outer ring radius R for spirographs")
    harmonic_parser.add_argument("--inner-radius", type=float, default=None, help="Rolling gear radius r for spirographs")
    harmonic_parser.add_argument("--pen-offset", type=float, default=None, help="Pen distance d from rolling gear center")
    harmonic_parser.add_argument("--cycles", type=int, default=None, help="Number of 2*pi revolutions to close the curve")
    harmonic_parser.add_argument("--phase-speed", type=float, default=1.0, help="Phase shift cycles over the GIF duration (default: 1.0)")
    harmonic_parser.add_argument("--trail-length", type=float, default=1.0, help="Fraction of curve visible (0.05 to 1.0; <1 creates a comet tail, default: 1.0)")
    harmonic_parser.add_argument("--line-width", type=int, default=2, help="Stroke thickness in pixels (default: 2)")
    harmonic_parser.add_argument("--glow", type=float, default=3.0, help="Neon blur glow radius; 0 to disable (default: 3.0)")
    harmonic_parser.add_argument("--palette", choices=["neon", "rainbow", "fire", "solid"], default="neon", help="Stroke color palette (default: neon)")
    harmonic_parser.add_argument("--color", type=str, default="#00FFCC", help="Hex stroke color when --palette solid is used (default: #00FFCC)")
    harmonic_parser.add_argument("--bg-color", type=str, default="#0B0C1A", help="Background hex color (default: #0B0C1A)")
    harmonic_parser.add_argument("--rotate", action="store_true", help="Rotate the entire curve 360 degrees over the duration")
    harmonic_parser.add_argument("--samples", type=int, default=900, help="Number of line segments sampled per frame (default: 900)")
    harmonic_parser.set_defaults(func=run_harmonic_effect)

    return main_parser


if __name__ == "__main__":
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)
