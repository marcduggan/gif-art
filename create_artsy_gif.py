import argparse
import math
import numpy as np
from PIL import Image, ImageDraw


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

        red = eval(args.red, {"__builtins__": None}, safe_env)
        green = eval(args.green, {"__builtins__": None}, safe_env)
        blue = eval(args.blue, {"__builtins__": None}, safe_env)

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


def build_parser():
    # Shared global options inherited by every effect subcommand
    shared_parser = argparse.ArgumentParser(add_help=False)
    shared_parser.add_argument("-w", "--width", type=int, default=400, help="Output width in pixels (default: 400)")
    shared_parser.add_argument("-H", "--height", type=int, default=400, help="Output height in pixels (default: 400)")
    shared_parser.add_argument("-f", "--fps", type=int, default=25, help="Frames per second (default: 25)")
    shared_parser.add_argument("-d", "--duration", type=float, default=2.0, help="Total duration in seconds (default: 2.0)")
    shared_parser.add_argument("-o", "--output", type=str, default="output.gif", help="Output filename (default: output.gif)")

    main_parser = argparse.ArgumentParser(
        description="Modular CLI tool for generating animated GIFs with multiple visual effects."
    )
    subparsers = main_parser.add_subparsers(dest="effect", required=True, help="Available visual effects")

    # Subcommand 1: math
    math_parser = subparsers.add_parser("math", parents=[shared_parser], help="Generate pixel shaders from math formulas")
    math_parser.add_argument("--red", type=str, default="sin(x * 10 + t)", help="Formula for Red channel")
    math_parser.add_argument("--green", type=str, default="cos(y * 10 + t)", help="Formula for Green channel")
    math_parser.add_argument("--blue", type=str, default="sin(r * 15 - t)", help="Formula for Blue channel")
    math_parser.set_defaults(func=run_math_effect)

    # Subcommand 2: shape
    shape_choices = ["circle", "square", "triangle", "diamond", "pentagon", "hexagon", "star"]
    shape_parser = subparsers.add_parser("shape", parents=[shared_parser], help="Animate moving geometric shapes")
    shape_parser.add_argument("--shape", choices=shape_choices, default="circle", help=f"Shape to draw: {', '.join(shape_choices)} (default: circle)")
    shape_parser.add_argument("--color", type=str, default="#FF6464", help="Shape fill color (default: #FF6464)")
    shape_parser.add_argument("--bg-color", type=str, default="#191932", help="Background color (default: #191932)")
    shape_parser.set_defaults(func=run_shape_effect)

    return main_parser


if __name__ == "__main__":
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)
