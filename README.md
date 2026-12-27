# osu-area-fit

Inverse-problem **tablet area, aspect ratio, rotation angle, and center offset optimizer** for osu! — computed directly from your `.osr` replays and `.osu` beatmaps.

- **Zero dependencies** (Python 3 stdlib CLI + 100% client-side GitHub Pages Web App with pure-JS LZMA1 decoder)
- **Pure snap-jump filtering** (hitcircles only, `dt >= 130ms` to exclude sliders & streams) + **aim-miss inclusion** (`<= 2.5R` closest approach) to eliminate slider-flow and miss-censoring bias
- **Separates tap timing from spatial aim** using **velocity-minimum settling point extraction**
- **Unconstrained $W / H$ optimization** (solves horizontal and vertical gain $s_x, s_y$ independently instead of locking aspect ratio)
- **Auto-scans latest replays** from local `osu!lazer` storage (and reads `OpenTabletDriver` `settings.json` / `framework.ini`)
- Generates a minimal **1080×560 report card** (4-quadrant drift vectors + unconstrained recommended values + 95% bootstrap CI)

![Report Card](report_card.png)

## How the Math Works

### 1. Snap-Jump Extraction & Velocity-Minimum Settling
Using raw tap-time cursor positions mixes early/late tapping into spatial error, and including only hit objects drops large over/undershoots (miss-censoring bias).

`osu-area-fit`:
1. Keeps **pure snap-jump hitcircles** (`dt >= 130ms`, jump distance `>= 60 osu!px`) to remove slider-tracking and stream-flow bias.
2. Includes genuine **aim-misses** (closest cursor approach within `±65ms` and `<= 2.5 × radius`) so large overshoots/undershoots are not censored.
3. Computes 3-point smoothed cursor speed $v(t) = \|\Delta \mathbf{c} / \Delta t\|$ and extracts the local **velocity minimum** $\mathbf{c}_{\text{settle}}$ inside a `±45ms` window around each hit (`±35ms` for aim-misses).

### 2. 2D Affine OLS + Exact Polar Decomposition
For every consecutive jump vector $\Delta \mathbf{p}_i = \mathbf{p}_i - \mathbf{p}_{i-1}$ and spatial landing error $\mathbf{e}_i = \mathbf{c}_{\text{settle}, i} - \mathbf{p}_i$:

$$\mathbf{e}_i \approx B\,\Delta\mathbf{p}_i, \qquad M = I + B = R(\Delta\theta)\,S$$

where $R(\Delta\theta)$ is the exact 2×2 proper rotation matrix and $S = \begin{pmatrix} s_x & \gamma \\ \gamma & s_y \end{pmatrix}$ is the symmetric stretch tensor:

- **Unconstrained Horizontal & Vertical Area ($s_x, s_y$)**:
  $$W_{\text{opt}} = W_{\text{cur}} \cdot s_x, \qquad H_{\text{opt}} = H_{\text{cur}} \cdot s_y$$
- **Rotation Correction ($\Delta\theta$)**:
  $$\theta_{\text{opt}} = (\theta_{\text{cur}} + \Delta\theta) \bmod 360^\circ$$
- **Rotated Center Offset**: Screen-space mean bias is rotated into physical tablet coordinates via $R(\theta_{\text{cur}})$.
- **95% Confidence Intervals**: Non-parametric bootstrap ($B = 1000$ resamples).

## Quickstart (CLI — Auto-Scan Latest `osu!lazer` Plays)

```bash
python3 osu_area_fit.py \
  --latest 8 \
  --width 54.02 --height 30.34 --rotation 354 \
  --x-offset 52.13 --y-offset 21.44
```

- Automatically locates `osu!lazer` via `~/.local/share/osu/storage.ini` (Linux), `~/Library/Application Support/osu` (macOS), or `%APPDATA%/osu` (Windows).
- Automatically reads `OpenTabletDriver/settings.json` and `framework.ini` (`SizeFullscreen`) when available.
- Outputs terminal diagnostics, an OpenTabletDriver JSON snippet, `report_card.svg`, and `report_card.png` (via `rsvg-convert`).

## Browser Web App (GitHub Pages)

Try it at [https://nekomario28.github.io/osu-area-fit/](https://nekomario28.github.io/osu-area-fit/) (or open `docs/index.html` locally):

1. Drop one or more `.osr` replay files — beatmaps (`.osu`) are automatically fetched by MD5 via public mirror (`catboy.best` / `osu.direct`), while replay parsing stays 100% in your browser.
2. Enter your current tablet area once — it is automatically saved in `localStorage` for next time.
3. Click **Download PNG** or **Copy OTD JSON**.

## License

MIT
