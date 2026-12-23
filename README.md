# Animated GIF Generator (`gif_generator-v12.py`)

A modular, command-line Python tool for generating looping animated GIFs using **NumPy** and **Pillow**. It features seven distinct visual effect engines, named presets, a global post-processing pipeline, and a `--random` mode for instant generative art.

---

## Installation

### Prerequisites
* Python 3.8+
* `numpy` and `pillow`

Install the required dependencies via `pip`:

```bash
pip install numpy pillow
```

---

## Quick Start

Run the script by specifying an effect subcommand (`math`, `shape`, `mandelbrot`, `julia`, `harmonic`, `mandala`, or `cells`), or let `--random` choose an effect and parameters automatically:

```bash
# Generate a random surprise GIF
python gif_generator-v12.py --random -w 500 -H 500 -o surprise.gif

# Generate a blooming kaleidoscopic mandala with quad symmetry
python gif_generator-v12.py mandala --preset sacred --mirror quad -o sacred_mandala.gif

# Generate a Mandelbrot zoom into Seahorse Valley with a seamless ping-pong loop
python gif_generator-v12.py mandelbrot --preset seahorse --start-zoom 1.0 --end-zoom 25.0 --ping-pong -o zoom.gif
```

---

## Global Flags (Available on All Effects)

Every subcommand inherits these shared output and post-processing options:

| Flag | Short | Default | Description |
| :--- | :--- | :--- | :--- |
| `--width` | `-w` | `400` | Output image width in pixels. |
| `--height` | `-H` | `400` | Output image height in pixels. |
| `--fps` | `-f` | `25` | Frame rate (frames per second). |
| `--duration` | `-d` | `2.0` | Total animation length in seconds. |
| `--output` | `-o` | `output.gif` | Output GIF filename. |
| `--mirror` | — | `none` | Kaleidoscope symmetry mode (`none`, `horizontal`, `vertical`, `quad`). |
| `--ping-pong` | — | `False` | Appends reversed frames (`frames + frames[-2:0:-1]`) for seamless forward-backward loops. |
| `--trail` | — | `0.0` | Phosphor persistence / motion-blur decay between frames (`0.0` to `0.9`). |
| `--retro` | — | `1` | 8-bit pixelation block size and 16-color quantization (`1` disables). |

### Random Generator Mode
Run without a subcommand to generate a randomized animation (prints the exact CLI command used so you can reproduce or tweak it):

```bash
python gif_generator-v12.py --random --seed 123 -w 480 -H 480 -o random_art.gif
```
* `-r`, `--random`: Randomly selects an effect, parameters, and post-processing filters.
* `--seed <int>`: Optional seed for reproducible random generations.

---

## Visual Effects & Subcommands

### 1. `math` — Pixel Math Shaders
Evaluates custom mathematical expressions per pixel across normalized grids (`x`, `y` in `[-1, 1]`, polar radius `r`, angle `theta`, and looping time `t` in `[0, 2π]`).

* **Presets (`--preset`):** `ripples`, `spiral`, `plasma`, `vortex`
* **Flags:**
  * `--red <expr>`: Formula for the Red channel (expects values roughly in `[-1, 1]`).
  * `--green <expr>`: Formula for the Green channel.
  * `--blue <expr>`: Formula for the Blue channel.
* **Supported Functions:** `sin`, `cos`, `tan`, `sqrt`, `abs`, `exp`, `pi`

```bash
python gif_generator-v12.py math --red "sin(r * 20 - t)" --green "cos(theta * 4 + t)" --blue "sin((x + y) * 8 - t)"
```

---

### 2. `shape` — Animated Shapes & Backgrounds
Animates geometric shapes across 16 vectorized background effects with customizable two-tone colors.

* **Flags:**
  * `--shape`: `circle`, `square`, `triangle`, `diamond`, `pentagon`, `hexagon`, `star` (default: `circle`)
  * `--color`: Hex fill color for the shape (default: `#FF6464`)
  * `--bg-effect`: `solid`, `gradient`, `starfield`, `grid`, `ripples`, `stripes`, `checkerboard`, `plasma`, `vortex`, `tunnel`, `sunburst`, `waves`, `polka`, `matrix`, `aurora`, `interference` (default: `solid`)
  * `--bg-color`: Primary background hex color (default: `#191932`)
  * `--bg-color2`: Secondary accent hex color for background patterns (default: `#3B4278`)

```bash
python gif_generator-v12.py shape --shape star --color "#FFD700" --bg-effect tunnel --bg-color "#090A1A" --bg-color2 "#2B3570"
```

---

### 3. `mandelbrot` — Mandelbrot Set Zooms
Renders deep zooms and palette phase-cycling across the Mandelbrot set in the complex plane.

* **Presets (`--preset`):** `overview`, `seahorse` (default), `elephant`, `triple-spiral`, `mini-brot`
* **Flags:**
  * `--center-x <float>`, `--center-y <float>`: Custom complex coordinates (overrides preset).
  * `--start-zoom <float>`, `--end-zoom <float>`: Starting and ending magnification levels.
  * `--max-iter <int>`: Escape iteration limit per pixel (default: `80`).
  * `--palette`: `electric`, `fire`, `ocean`, `grayscale` (default: `electric`).
  * `--color-cycle <float>`: Number of color palette cycles over the loop (default: `1.0`).

```bash
python gif_generator-v12.py mandelbrot --preset elephant --start-zoom 1.5 --end-zoom 40.0 --palette fire
```

---

### 4. `julia` — Julia Set Fractals
Generates animated Julia sets where the complex constant $c = c_{	ext{real}} + i \cdot c_{	ext{imag}}$ orbits smoothly to morph the fractal structure.

* **Presets (`--preset`):** `spiral` (default), `dragon`, `dendrite`, `rabbit`, `siegel`, `galaxy`, `snowflake`
* **Flags:**
  * `--c-real <float>`, `--c-imag <float>`: Custom complex constant $c$ (overrides preset).
  * `--orbit-radius <float>`: Radius of circular morphing path around $c$; set to `0` for a static shape (default: `0.05`).
  * `--center-x <float>`, `--center-y <float>`: Viewport center coordinates (default: `0.0, 0.0`).
  * Also supports shared fractal flags: `--start-zoom`, `--end-zoom`, `--max-iter`, `--palette`, `--color-cycle`.

```bash
python gif_generator-v12.py julia --preset dragon --orbit-radius 0.04 --palette ocean
```

---

### 5. `harmonic` — Lissajous Curves & Spirographs
Draws glowing parametric curves (Lissajous figures, hypotrochoids, and epitrochoids) with optional comet trails and neon Gaussian bloom.

* **Presets (`--preset`):** `lissajous-knot`, `lissajous-crown`, `spiro-flower` (default), `spiro-star`, `spiro-lace`
* **Flags:**
  * `--mode`: `lissajous`, `hypotrochoid`, `epitrochoid`
  * `--freq-x <float>`, `--freq-y <float>`: Axis frequencies for `lissajous` mode.
  * `--outer-radius <float>`, `--inner-radius <float>`, `--pen-offset <float>`: Gear geometry for spirograph modes.
  * `--cycles <int>`: Number of $2\pi$ revolutions traced.
  * `--phase-speed <float>`: Phase animation cycles over the GIF duration (default: `1.0`).
  * `--trail-length <0.05–1.0>`: Fraction of curve visible; values `< 1.0` draw a fading comet tail (default: `1.0`).
  * `--line-width <int>`: Stroke thickness in pixels (default: `2`).
  * `--glow <float>`: Neon blur radius; `0` disables glow (default: `3.0`).
  * `--palette`: `neon`, `rainbow`, `fire`, `solid` (default: `neon`).
  * `--color <hex>`, `--bg-color <hex>`: Stroke color (for `solid` palette) and background color.
  * `--rotate`: Rotates the entire curve $360^\circ$ over the animation.
  * `--samples <int>`: Curve segment resolution per frame (default: `900`).

```bash
python gif_generator-v12.py harmonic --preset spiro-lace --trail-length 0.45 --palette rainbow --rotate
```

---

### 6. `mandala` — Kaleidoscopic Polar Rose Mandalas
Renders concentric, counter-rotating polar rose rings that pulse and bloom rhythmically with glowing petal vertices.

* **Presets (`--preset`):** `lotus` (default), `sacred`, `starburst`, `prism`
* **Flags:**
  * `--petals <int>`: Number of symmetry petals per ring.
  * `--layers <int>`: Number of concentric counter-rotating rings.
  * `--bloom <float>`: Radial breathing/expansion amplitude (default: `0.45` via preset).
  * `--spin <float>`: Rotation speed multiplier over the loop.
  * `--palette`: `neon`, `rainbow`, `gold`, `sunset`
  * `--line-width <int>`: Stroke width in pixels (default: `2`).
  * `--glow <float>`: Neon glow blur radius (default: `3.0`).
  * `--bg-color <hex>`: Background hex color (default: `#080614`).

```bash
python gif_generator-v12.py mandala --preset starburst --petals 12 --layers 6 --ping-pong
```

---

### 7. `cells` — Biological Mitosis Simulation
Simulates living cells floating in fluid, growing, pinching, and dividing into daughter cells while shifting colors across generations.

* **Flags:**
  * `--initial-cells <int>`: Number of parent cells at frame 0 (default: `1`).
  * `--divisions <int>`: Target waves of cell division over the duration (default: `4`).
  * `--max-cells <int>`: Maximum total cell count cap (default: `32`).
  * `--palette`: `bio-neon`, `microscope`, `sunset`, `pastel` (default: `bio-neon`).
  * `--membrane-width <float>`: Thickness of intercellular walls (default: `1.5`).
  * `--no-nucleus`: Hides the glowing inner nuclei inside each cell.
  * `--drift <float>`: Organic swimming velocity and division push force (default: `1.2`).
  * `--bg-color <hex>`: Petri dish background color (default: `#070B14`).
  * `--seed <int>`: Random seed for reproducible division angles (default: `42`).

```bash
python gif_generator-v12.py cells --initial-cells 2 --divisions 4 --palette microscope --ping-pong
```

---

## CLI Help Reference

To inspect all options directly in your terminal:

```bash
# Main help and global flags
python gif_generator-v12.py --help

# Help for a specific subcommand
python gif_generator-v12.py mandala --help
```
