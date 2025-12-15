# Harmonic Logo Generator

Create a Lissajous-based mark for the dance event brand and export web-ready assets (PNG, SVG, and favicons) from the interactive UI.



![logo](./renders/lissajous_180.png)

## Requirements
- Python 3.9+
- `make` (for convenient setup)
- Dependencies pinned in `requirements.txt`

Install with the Makefile (creates `.venv`):
```bash
make install        # create venv + install deps
make run            # launch the UI
# optional
make freeze         # write current venv pins to requirements-freeze.txt
```

## Quick start
1) From this folder, run `make run` (or activate `.venv` and run `python lissajous_harmonic_ui.py`).
2) Two windows open: **Controls** (sliders/text boxes) and **Lissajous Curve** (the render).
3) Tweak sliders or type exact values; the image updates live and saves automatically to `renders/`.

## What gets saved (in `renders/`)
- `lissajous.svg` and `lissajous.png` (solid background)
- `lissajous_transparent.png` (transparent background)
- `lissajous_{size}.png` for common icon sizes (16–512 px)
- `favicon.ico`

## Key parameters (editable in UI or `params.json`)
- `A`, `B`: frequencies for x/y.
- `DELTA`: phase offset (radians).
- `CYCLES`: `[start, end]` portion of the curve to draw.
- `N_SAMPLES`: curve resolution.
- `ROTATION_ANGLE`: rotate final figure (degrees).
- `COLORMAP`: matplotlib colormap name when not using custom colors.
- `CUSTOM_COLORS`: list of `{position, color, alpha?}` stops; supports `CRAYONS.*` named colors defined in `CRAYONS`. Optional `alpha` (0–1) controls per-stop transparency.
- `COLOR_FILTER`: `none`, `grayscale`, `deuteranopia`, `protanopia`, `tritanopia` for quick accessibility checks.
- `DRAW_REVERSE`: reverse draw order.
- `FIG_SIZE_PX`: square canvas size; also adjusts output icon generation.

`params.json` is watched: saving the file reloads values into the UI without restarting.

## Tips for the dance-event logo
- Start from `params.json` and tune `COLORMAP`/`CUSTOM_COLORS` to match the event palette.
- Use `ROTATION_ANGLE` to align the figure with your wordmark or layout.
- Increase `FIG_SIZE_PX` (e.g., 2000) before final export to maximize detail.
- Try `DRAW_REVERSE` and `LINEWIDTH_*` sliders to emphasize motion/flow.

## Troubleshooting
- If the UI windows do not appear, ensure you are running in a desktop session (matplotlib needs a GUI backend).
- If saves do not appear, check the console for permission errors and confirm `renders/` exists (it is created automatically when saving).
