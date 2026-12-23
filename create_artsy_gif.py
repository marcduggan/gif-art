import argparse
from PIL import Image, ImageDraw

def create_gif(width, height, output_filename="output.gif"):
    num_frames = 30
    frames = []

    # Scale the circle's radius relative to the smaller dimension
    radius = max(5, min(width, height) // 10)

    for i in range(num_frames):
        # Create a new image with the user-specified dimensions
        img = Image.new("RGB", (width, height), color=(25, 25, 50))
        draw = ImageDraw.Draw(img)

        # Calculate the circle's position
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
        duration=40,
        loop=0
    )
    print(f"GIF ({width}x{height}) successfully saved as '{output_filename}'!")

if __name__ == "__main__":
    # 1. Set up the command-line argument parser
    parser = argparse.ArgumentParser(description="Generate an animated GIF with custom dimensions.")
    
    # 2. Add the width and height flags (with default fallbacks)
    parser.add_argument("-w", "--width", type=int, default=400, help="Output image width in pixels (default: 400)")
    parser.add_argument("-H", "--height", type=int, default=200, help="Output image height in pixels (default: 200)")
    parser.add_argument("-o", "--output", type=str, default="output.gif", help="Output filename (default: output.gif)")

    # 3. Parse the flags from the terminal
    args = parser.parse_args()

    # 4. Run the generator with the parsed values
    create_gif(args.width, args.height, args.output)