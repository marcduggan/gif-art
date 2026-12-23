import argparse
from PIL import Image, ImageDraw

def create_gif(width, height, fps, duration_sec, output_filename="output.gif"):
    # Calculate total frames and delay per frame in milliseconds
    num_frames = max(1, int(fps * duration_sec))
    frame_delay_ms = int(1000 / fps)
    frames = []

    # Scale the circle's radius relative to the smaller dimension
    radius = max(5, min(width, height) // 10)

    for i in range(num_frames):
        img = Image.new("RGB", (width, height), color=(25, 25, 50))
        draw = ImageDraw.Draw(img)

        # Calculate the circle's position across the full duration
        x = int((i / num_frames) * width)
        y = height // 2

        draw.ellipse(
            (x - radius, y - radius, x + radius, y + radius), 
            fill=(255, 100, 100)
        )
        frames.append(img)

    # Save the frames as an animated GIF
    frames[0].save(
        output_filename,
        save_all=True,
        append_images=frames[1:],
        duration=frame_delay_ms,
        loop=0
    )
    print(f"Saved '{output_filename}' ({width}x{height}, {fps} FPS, {duration_sec}s total / {num_frames} frames)")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate an animated GIF with custom dimensions, FPS, and duration.")
    
    # Dimension flags
    parser.add_argument("-w", "--width", type=int, default=400, help="Output width in pixels (default: 400)")
    parser.add_argument("-H", "--height", type=int, default=200, help="Output height in pixels (default: 200)")
    
    # Timing flags
    parser.add_argument("-f", "--fps", type=int, default=25, help="Frames per second (default: 25)")
    parser.add_argument("-d", "--duration", type=float, default=1.5, help="Total GIF duration in seconds (default: 1.5)")
    
    # Output file flag
    parser.add_argument("-o", "--output", type=str, default="output.gif", help="Output filename (default: output.gif)")

    args = parser.parse_args()

    create_gif(args.width, args.height, args.fps, args.duration, args.output)