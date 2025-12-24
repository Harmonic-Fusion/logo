import numpy as np
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LinearSegmentedColormap
from scipy.interpolate import interp1d  # type: ignore
import json
import os
import queue
import threading
import time
import io
import argparse
from PIL import Image
import imageio  # type: ignore
from typing import Dict, List, Tuple, Optional, Any, Union
from pydantic import BaseModel, Field

# ============================================================================
# CONSTANTS & CONFIGURATION
# ============================================================================

PARAMS_FILE = "params.json"
WATCH_INTERVAL_SEC = 1.0
WATCH_INTERVAL_MS = int(WATCH_INTERVAL_SEC * 1000)
OUTPUT_DIR = "renders"
OUTPUT_BASENAME = "lissajous"


COLOR_FILTER_MATRICES = {
    "protanopia": np.array(
        [
            [0.56667, 0.43333, 0.0],
            [0.55833, 0.44167, 0.0],
            [0.0, 0.24167, 0.75833],
        ]
    ),
    "deuteranopia": np.array(
        [
            [0.625, 0.375, 0.0],
            [0.7, 0.3, 0.0],
            [0.0, 0.3, 0.7],
        ]
    ),
    "tritanopia": np.array(
        [
            [0.95, 0.05, 0.0],
            [0.0, 0.43333, 0.56667],
            [0.0, 0.475, 0.525],
        ]
    ),
}

# ============================================================================
# DATA MODELS
# ============================================================================


class ColorStop(BaseModel):
    position: float
    color: Union[str, List[float]]  # Support hex or RGB [0-1]
    alpha: float = 1.0


class ZOrderSegment(BaseModel):
    position: float
    z: float


class LissajousParams(BaseModel):
    A: float = 2.0
    B: float = 3.0
    DELTA: float = np.pi / 4
    CYCLES: List[float] = [0.0, 1.1]
    N_SAMPLES: int = 6000
    SAMPLE_MULTIPLIER: float = 2.0
    CLIP_START: float = 0.0
    CLIP_END: float = 1.0
    ROTATION_ANGLE: float = -90.0
    COLORMAP: str = "winter"
    COLOR_FILTER: str = "none"
    DRAW_REVERSE: bool = False
    CRAYONS: Dict[str, str] = Field(default_factory=dict)
    CUSTOM_COLORS: Optional[List[ColorStop]] = None
    FIG_SIZE_PX: int = 800
    MIN_LINEWIDTH: float = 4.0
    MAX_LINEWIDTH: float = 30.0
    LINEWIDTH_EXPONENT: float = 4.0
    WEIGHT_BASE_OFFSET: float = 0.55
    WEIGHT_AMPLITUDE: float = 0.45
    WEIGHT_SIN_FREQ: float = 5.0
    WEIGHT_SIN_PHASE: float = 0.2
    WEIGHT_COS_FREQ: float = 2.0
    WEIGHT_COS_PHASE: float = -0.7
    WEIGHT_X_BLEND_MIN: float = 0.3
    WEIGHT_X_BLEND_MAX: float = 0.7
    AXIS_LIMIT: float = 1.1
    Z_ORDER_SEGMENTS: Optional[List[ZOrderSegment]] = None
    ANIMATION_SPEED: float = 1.0
    ANIMATION_FRAMES: int = 60
    WAVE_WIDTH: float = 0.15
    WAVE_BRIGHTNESS: float = 1.5
    GLOBAL_ALPHA: float = 1.0
    ENABLE_LABELS: bool = False
    ICON_SIZES_PX: List[int] = [16, 32, 64, 96, 128, 256, 512]
    FAVICON_SIZES_PX: List[int] = [16, 32, 48]
    OUTPUT_BACKGROUNDS: Dict[str, Optional[str]] = {
        "light": "#ffffff",
        "dark": "#2D2C2B",
        "transparent": None,
        "white_on_black": "#000000",
        "black_on_white": "#ffffff",
    }


class UIState:
    """Holds the mutable UI state and references to avoid globals."""

    def __init__(self, params: LissajousParams, save_gif: bool = False):
        self.params = params
        self.fig_plot: Figure = None  # type: ignore
        self.ax: plt.Axes = None  # type: ignore
        self.params_reload_queue: queue.Queue = queue.Queue()
        self.params_watcher_stop = threading.Event()
        self.save_gif = save_gif


# ============================================================================
# COLOR HELPERS
# ============================================================================


def rgb_to_hex(rgb):
    """Convert RGB [0-1] to hex string."""
    return "#{:02x}{:02x}{:02x}".format(
        int(rgb[0] * 255), int(rgb[1] * 255), int(rgb[2] * 255)
    )


def hex_to_rgb(hex_str):
    """Convert hex string to RGB [0-1]."""
    hex_str = hex_str.lstrip("#")
    return [int(hex_str[i : i + 2], 16) / 255.0 for i in (0, 2, 4)]


def resolve_color_reference(color, crayons):
    """Resolve CRAYONS.* references to hex strings when available."""
    if isinstance(color, str) and color.startswith("CRAYONS."):
        key = color.split(".", 1)[1]
        return crayons.get(key, color)
    return color


def create_custom_colormap(color_stops: List[ColorStop], crayons=None, cyclical=True):
    """Create a custom colormap from color stops."""
    crayons = crayons or {}
    resolved_stops = []
    for cs in color_stops:
        color_value = resolve_color_reference(cs.color, crayons)
        if isinstance(color_value, list):
            color_value = rgb_to_hex(color_value)
        alpha_val = max(0.0, min(1.0, float(cs.alpha)))
        resolved_stops.append(
            {"position": cs.position, "color": color_value, "alpha": alpha_val}
        )

    sorted_stops = sorted(resolved_stops, key=lambda x: x["position"])

    if cyclical and len(sorted_stops) > 0:
        first_stop = sorted_stops[0]
        last_stop = sorted_stops[-1]
        if last_stop["position"] < 0.999999:
            buffer_pos = min(0.999999, last_stop["position"] + 1e-6)
            sorted_stops.append(
                {
                    "position": buffer_pos,
                    "color": last_stop["color"],
                    "alpha": last_stop["alpha"],
                }
            )
        sorted_stops.append(
            {
                "position": 1.0,
                "color": first_stop["color"],
                "alpha": first_stop.get("alpha", 1.0),
            }
        )

    cdict: Dict[str, List[Tuple[float, float, float]]] = {
        "red": [],
        "green": [],
        "blue": [],
        "alpha": [],
    }
    for sd in sorted_stops:
        pos, color = sd["position"], sd["color"]
        alpha_val = sd["alpha"]
        try:
            rgb = hex_to_rgb(color)
        except ValueError:
            rgb = hex_to_rgb("#0000ff")
        r, g, b = rgb[0], rgb[1], rgb[2]
        cdict["red"].append((pos, r, r))
        cdict["green"].append((pos, g, g))
        cdict["blue"].append((pos, b, b))
        cdict["alpha"].append((pos, alpha_val, alpha_val))

    return LinearSegmentedColormap("custom", cdict)  # type: ignore[arg-type]


def apply_color_filter_to_cmap(cmap, filter_name):
    """Return a colormap with a color-vision filter applied."""
    filter_key = (filter_name or "none").lower()
    if filter_key == "none":
        return cmap

    colors = cmap(np.linspace(0, 1, 256))
    if filter_key == "grayscale":
        luminance = np.dot(colors[:, :3], [0.299, 0.587, 0.114])
        colors[:, :3] = luminance[:, None]
    elif filter_key in COLOR_FILTER_MATRICES:
        matrix = COLOR_FILTER_MATRICES[filter_key]
        colors[:, :3] = np.clip(colors[:, :3] @ matrix.T, 0, 1)
    else:
        return cmap

    return LinearSegmentedColormap.from_list(f"{cmap.name}_{filter_key}", colors)


# ============================================================================
# PARAMETER PERSISTENCE
# ============================================================================


def save_parameters(params: LissajousParams, filename=PARAMS_FILE):
    """Save parameters to a JSON file."""
    try:
        with open(filename, "w") as f:
            f.write(params.model_dump_json(indent=2))
    except Exception as e:
        print(f"Error saving parameters: {e}")


def load_parameters(filename=PARAMS_FILE) -> LissajousParams:
    """Load parameters from a JSON file, or return defaults."""
    if not os.path.exists(filename):
        print(f"Parameter file '{filename}' not found. Using default parameters.")
        return LissajousParams()

    try:
        with open(filename, "r") as f:
            data = json.load(f)
            return LissajousParams(**data)
    except Exception as e:
        print(f"Error loading parameters from '{filename}': {e}, using defaults")
        return LissajousParams()


# ============================================================================
# CALCULATION HELPERS
# ============================================================================


def calculate_max_x_position(params: LissajousParams):
    """Calculate the normalized position [0, 1] where x is maximum on the curve."""
    try:
        start_cycle, end_cycle = params.CYCLES[0], params.CYCLES[1]
        n_samples = 10000
        t = np.linspace(start_cycle * 2 * np.pi, end_cycle * 2 * np.pi, n_samples)
        if params.DRAW_REVERSE:
            t = t[::-1]

        x = np.sin(params.A * t + params.DELTA)
        y = np.sin(params.B * t)

        if params.ROTATION_ANGLE != 0:
            angle_rad = np.deg2rad(params.ROTATION_ANGLE)
            cos_a, sin_a = np.cos(angle_rad), np.sin(angle_rad)
            x, y = x * cos_a - y * sin_a, x * sin_a + y * cos_a

        normalized_position = np.linspace(0, 1, n_samples)
        clip_mask = (normalized_position >= params.CLIP_START) & (
            normalized_position <= params.CLIP_END
        )
        x_clipped, pos_clipped = x[clip_mask], normalized_position[clip_mask]

        return float(pos_clipped[np.argmax(x_clipped)])
    except Exception as e:
        print(f"Error calculating max x position: {e}")
        return None


def build_point_zorders(
    num_points, z_segments: Optional[List[ZOrderSegment]], params: LissajousParams
):
    """Build per-point z-order array using smooth cubic interpolation."""
    if not z_segments:
        return None

    cleaned = sorted([s.model_copy() for s in z_segments], key=lambda s: s.position)

    max_x_pos = calculate_max_x_position(params)
    if max_x_pos is not None:
        for seg in cleaned:
            if abs(seg.position - 0.261) < 0.01:
                seg.position = max_x_pos
                cleaned = sorted(cleaned, key=lambda s: s.position)
                break

    if cleaned[0].position > 0.0:
        cleaned.insert(0, ZOrderSegment(position=0.0, z=cleaned[0].z))
    if cleaned[-1].position < 1.0:
        cleaned.append(ZOrderSegment(position=1.0, z=cleaned[-1].z))

    cleaned = sorted(cleaned, key=lambda s: s.position)
    positions = np.array([s.position for s in cleaned])
    z_values = np.array([s.z for s in cleaned])
    point_positions = np.linspace(0.0, 1.0, num_points, endpoint=True)

    if len(positions) >= 4:
        interp_func = interp1d(
            positions,
            z_values,
            kind="cubic",
            bounds_error=False,
            fill_value="extrapolate",
        )
        z_orders = interp_func(point_positions)
    elif len(positions) >= 2:
        kind = "quadratic" if len(positions) >= 3 else "linear"
        interp_func = interp1d(
            positions, z_values, kind=kind, bounds_error=False, fill_value="extrapolate"
        )
        z_orders = interp_func(point_positions)
    else:
        z_orders = np.interp(point_positions, positions, z_values)

    return z_orders


# ============================================================================
# PLOT & RENDER FUNCTIONS
# ============================================================================


def get_bg_color(params: LissajousParams):
    """Get background color from params or return default dark."""
    return params.OUTPUT_BACKGROUNDS.get("dark", "#2D2C2B")


def resolve_background_color(bg_spec):
    if bg_spec is None or bg_spec == "transparent":
        return None
    return bg_spec


def convert_curve_to_color(img, target_color):
    img_array = np.array(img)
    alpha_mask = img_array[:, :, 3] > 0
    new_array = img_array.copy()
    new_array[alpha_mask, 0:3] = target_color
    return Image.fromarray(new_array, "RGBA")


def update_plot(state: UIState, wave_position=None):
    """Generate and update the Lissajous curve plot."""
    params = state.params
    ax = state.ax
    if ax is None:
        return

    ax.clear()
    bg_color = get_bg_color(params)
    ax.set_facecolor(bg_color)

    start_cycle, end_cycle = params.CYCLES[0], params.CYCLES[1]
    n_samples = int(params.N_SAMPLES)
    t = np.linspace(start_cycle * 2 * np.pi, end_cycle * 2 * np.pi, n_samples)
    if params.DRAW_REVERSE:
        t = t[::-1]

    x = np.sin(params.A * t + params.DELTA)
    y = np.sin(params.B * t)

    if params.ROTATION_ANGLE != 0:
        angle_rad = np.deg2rad(params.ROTATION_ANGLE)
        cos_a, sin_a = np.cos(angle_rad), np.sin(angle_rad)
        x, y = x * cos_a - y * sin_a, x * sin_a + y * cos_a

    normalized_position = np.linspace(0, 1, n_samples)
    clip_mask = (normalized_position >= params.CLIP_START) & (
        normalized_position <= params.CLIP_END
    )
    x_clipped, y_clipped, t_clipped = x[clip_mask], y[clip_mask], t[clip_mask]
    position_clipped = normalized_position[clip_mask]

    if params.CUSTOM_COLORS and len(params.CUSTOM_COLORS) >= 2:
        cmap = create_custom_colormap(
            params.CUSTOM_COLORS, params.CRAYONS, cyclical=True
        )
    else:
        cmap = plt.get_cmap(params.COLORMAP)

    cmap = apply_color_filter_to_cmap(cmap, params.COLOR_FILTER)
    c = position_clipped

    final_colors = cmap(c)
    if wave_position is not None:
        distances = np.abs(c - wave_position)
        distances = np.minimum(distances, 1.0 - distances)
        normalized_dist = distances / params.WAVE_WIDTH
        wave_brightness_mult = 1.0 + (params.WAVE_BRIGHTNESS - 1.0) * np.exp(
            -0.5 * (normalized_dist / 0.3) ** 2
        )
        final_colors[:, :3] = np.clip(
            final_colors[:, :3] * wave_brightness_mult[:, np.newaxis], 0, 1
        )

    if params.GLOBAL_ALPHA < 1.0:
        final_colors[:, 3] *= params.GLOBAL_ALPHA

    w_base = params.WEIGHT_BASE_OFFSET + params.WEIGHT_AMPLITUDE * np.sin(
        params.WEIGHT_SIN_FREQ * t_clipped + params.WEIGHT_SIN_PHASE
    ) * np.cos(params.WEIGHT_COS_FREQ * t_clipped + params.WEIGHT_COS_PHASE)
    x_weight = (x_clipped + 1) / 2
    w_raw = w_base * (
        params.WEIGHT_X_BLEND_MIN
        + (params.WEIGHT_X_BLEND_MAX - params.WEIGHT_X_BLEND_MIN) * x_weight
    )
    w_norm = (w_raw - w_raw.min()) / (w_raw.max() - w_raw.min())
    marker_sizes = params.MIN_LINEWIDTH**2 + (w_norm**params.LINEWIDTH_EXPONENT) * (
        params.MAX_LINEWIDTH**2 - params.MIN_LINEWIDTH**2
    )

    z_orders = build_point_zorders(len(x_clipped), params.Z_ORDER_SEGMENTS, params)

    if z_orders is None:
        ax.scatter(
            x_clipped,
            y_clipped,
            c=final_colors,
            s=marker_sizes,
            edgecolors="none",
            antialiased=True,
        )
    else:
        sort_indices = np.argsort(z_orders)
        for idx in sort_indices:
            ax.scatter(
                x_clipped[idx],
                y_clipped[idx],
                c=[tuple(final_colors[idx])],
                s=[marker_sizes[idx]],
                edgecolors="none",
                antialiased=True,
                zorder=float(z_orders[idx]),
            )

    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(-params.AXIS_LIMIT, params.AXIS_LIMIT)
    ax.set_ylim(-params.AXIS_LIMIT, params.AXIS_LIMIT)
    ax.axis("off")
    ax.figure.canvas.draw_idle()
    save_render_outputs(ax.figure, params)


def save_render_outputs(fig, params: LissajousParams):
    """Save current render to SVG/PNG variants and generate favicons/icons."""
    try:
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        save_kwargs = dict(bbox_inches="tight", pad_inches=0)
        base_path = os.path.join(OUTPUT_DIR, OUTPUT_BASENAME)

        fig.savefig(f"{base_path}.svg", format="svg", **save_kwargs)
        transparent_png = f"{base_path}_transparent.png"
        fig.savefig(transparent_png, format="png", transparent=True, **save_kwargs)

        # Resampling method handling
        try:
            resampling = Image.Resampling.LANCZOS  # type: ignore
        except AttributeError:
            resampling = Image.LANCZOS  # type: ignore

        if os.path.exists(transparent_png):
            with Image.open(transparent_png) as img:
                img = img.convert("RGBA")
            img_w, img_h = img.size

            for variant_name, bg_spec in params.OUTPUT_BACKGROUNDS.items():
                resolved_bg = resolve_background_color(bg_spec)
                variant_dir = os.path.join(OUTPUT_DIR, variant_name)
                os.makedirs(variant_dir, exist_ok=True)
                variant_base = os.path.join(variant_dir, OUTPUT_BASENAME)

                v_img = img
                if variant_name == "white_on_black":
                    v_img = convert_curve_to_color(img, (255, 255, 255))
                elif variant_name == "black_on_white":
                    v_img = convert_curve_to_color(img, (0, 0, 0))

                if resolved_bg is None:
                    v_img.save(f"{variant_base}.png", format="PNG")
                else:
                    bg_rgb = tuple(int(c * 255) for c in hex_to_rgb(resolved_bg)) + (
                        255,
                    )
                    bg_img = Image.new("RGBA", (img_w, img_h), bg_rgb)
                    bg_img.paste(v_img, (0, 0), v_img)
                    bg_img.save(f"{variant_base}.png", format="PNG")

                for size in params.ICON_SIZES_PX:
                    resized = v_img.resize((size, size), resample=resampling)
                    if resolved_bg is None:
                        resized.save(f"{variant_base}_{size}.png", format="PNG")
                    else:
                        bg_rgb = tuple(
                            int(c * 255) for c in hex_to_rgb(resolved_bg)
                        ) + (255,)
                        icon_bg = Image.new("RGBA", (size, size), bg_rgb)
                        icon_bg.paste(resized, (0, 0), resized)
                        icon_bg.save(f"{variant_base}_{size}.png", format="PNG")

                if resolved_bg is not None:
                    fav_size = max(params.FAVICON_SIZES_PX)
                    fav_res = v_img.resize((fav_size, fav_size), resample=resampling)
                    bg_rgb = tuple(int(c * 255) for c in hex_to_rgb(resolved_bg)) + (
                        255,
                    )
                    fav_bg = Image.new("RGBA", (fav_size, fav_size), bg_rgb)
                    fav_bg.paste(fav_res, (0, 0), fav_res)
                    fav_bg.save(
                        os.path.join(variant_dir, "favicon.ico"),
                        format="ICO",
                        sizes=[(s, s) for s in params.FAVICON_SIZES_PX],
                    )

            # Default favicon in root
            bg_color = get_bg_color(params)
            fav_size = max(params.FAVICON_SIZES_PX)
            fav_res = img.resize((fav_size, fav_size), resample=resampling)
            bg_rgb = tuple(int(c * 255) for c in hex_to_rgb(bg_color)) + (255,)
            root_fav_bg = Image.new("RGBA", (fav_size, fav_size), bg_rgb)
            root_fav_bg.paste(fav_res, (0, 0), fav_res)
            root_fav_bg.save(
                os.path.join(OUTPUT_DIR, "favicon.ico"),
                format="ICO",
                sizes=[(s, s) for s in params.FAVICON_SIZES_PX],
            )
    except Exception as e:
        print(f"Error saving render outputs: {e}")


# ============================================================================
# ANIMATION FUNCTIONS
# ============================================================================


def _generate_plot_on_axis(target_ax, params: LissajousParams, wave_position=None):
    """Generate plot on a given axis (helper for animation)."""
    target_ax.clear()
    bg_color = get_bg_color(params)
    target_ax.set_facecolor(bg_color)

    start_cycle, end_cycle = params.CYCLES[0], params.CYCLES[1]
    n_samples = int(params.N_SAMPLES)
    t = np.linspace(start_cycle * 2 * np.pi, end_cycle * 2 * np.pi, n_samples)
    if params.DRAW_REVERSE:
        t = t[::-1]

    x = np.sin(params.A * t + params.DELTA)
    y = np.sin(params.B * t)

    if params.ROTATION_ANGLE != 0:
        angle_rad = np.deg2rad(params.ROTATION_ANGLE)
        cos_a, sin_a = np.cos(angle_rad), np.sin(angle_rad)
        x, y = x * cos_a - y * sin_a, x * sin_a + y * cos_a

    normalized_position = np.linspace(0, 1, n_samples)
    clip_mask = (normalized_position >= params.CLIP_START) & (
        normalized_position <= params.CLIP_END
    )
    x_clipped, y_clipped, t_clipped = x[clip_mask], y[clip_mask], t[clip_mask]
    position_clipped = normalized_position[clip_mask]

    if params.CUSTOM_COLORS and len(params.CUSTOM_COLORS) >= 2:
        cmap = create_custom_colormap(
            params.CUSTOM_COLORS, params.CRAYONS, cyclical=True
        )
    else:
        cmap = plt.get_cmap(params.COLORMAP)

    cmap = apply_color_filter_to_cmap(cmap, params.COLOR_FILTER)
    c = position_clipped

    final_colors = cmap(c)
    if wave_position is not None:
        distances = np.abs(c - wave_position)
        distances = np.minimum(distances, 1.0 - distances)
        normalized_dist = distances / params.WAVE_WIDTH
        wave_mult = 1.0 + (params.WAVE_BRIGHTNESS - 1.0) * np.exp(
            -0.5 * (normalized_dist / 0.3) ** 2
        )
        final_colors[:, :3] = np.clip(
            final_colors[:, :3] * wave_mult[:, np.newaxis], 0, 1
        )

    if params.GLOBAL_ALPHA < 1.0:
        final_colors[:, 3] *= params.GLOBAL_ALPHA

    w_base = params.WEIGHT_BASE_OFFSET + params.WEIGHT_AMPLITUDE * np.sin(
        params.WEIGHT_SIN_FREQ * t_clipped + params.WEIGHT_SIN_PHASE
    ) * np.cos(params.WEIGHT_COS_FREQ * t_clipped + params.WEIGHT_COS_PHASE)
    x_weight = (x_clipped + 1) / 2
    w_raw = w_base * (
        params.WEIGHT_X_BLEND_MIN
        + (params.WEIGHT_X_BLEND_MAX - params.WEIGHT_X_BLEND_MIN) * x_weight
    )
    w_norm = (w_raw - w_raw.min()) / (w_raw.max() - w_raw.min())
    marker_sizes = params.MIN_LINEWIDTH**2 + (w_norm**params.LINEWIDTH_EXPONENT) * (
        params.MAX_LINEWIDTH**2 - params.MIN_LINEWIDTH**2
    )

    z_orders = build_point_zorders(len(x_clipped), params.Z_ORDER_SEGMENTS, params)

    if z_orders is None:
        target_ax.scatter(
            x_clipped,
            y_clipped,
            c=final_colors,
            s=marker_sizes,
            edgecolors="none",
            antialiased=True,
        )
    else:
        sort_indices = np.argsort(z_orders)
        for idx in sort_indices:
            target_ax.scatter(
                x_clipped[idx],
                y_clipped[idx],
                c=[tuple(final_colors[idx])],
                s=[marker_sizes[idx]],
                edgecolors="none",
                antialiased=True,
                zorder=float(z_orders[idx]),
            )

    target_ax.set_aspect("equal", adjustable="box")
    target_ax.set_xlim(-params.AXIS_LIMIT, params.AXIS_LIMIT)
    target_ax.set_ylim(-params.AXIS_LIMIT, params.AXIS_LIMIT)
    target_ax.axis("off")


def generate_animation_frame(params: LissajousParams, frame_num, total_frames, dpi=300):
    wave_position = frame_num / total_frames
    fig_size_px = params.FIG_SIZE_PX
    temp_fig = Figure(figsize=(fig_size_px / dpi, fig_size_px / dpi), dpi=dpi)
    bg_color = get_bg_color(params)
    temp_fig.patch.set_facecolor(bg_color)
    canvas = FigureCanvasAgg(temp_fig)
    temp_ax = temp_fig.add_subplot(111)
    _generate_plot_on_axis(temp_ax, params, wave_position)

    canvas.draw()
    buf = io.BytesIO()
    temp_fig.savefig(
        buf,
        format="png",
        bbox_inches="tight",
        pad_inches=0,
        facecolor=bg_color,
        dpi=dpi,
    )
    buf.seek(0)
    img = Image.open(buf).convert("RGBA")
    frame = np.array(img)
    buf.close()
    return frame


def export_animation_to_gif(params: LissajousParams):
    frames_count = int(params.ANIMATION_FRAMES)
    speed = params.ANIMATION_SPEED
    print(f"Generating {frames_count} frames for animation...")

    frames = []
    for i in range(frames_count):
        if i % 10 == 0:
            print(f"  Frame {i+1}/{frames_count}...")
        frames.append(generate_animation_frame(params, i, frames_count))

    duration = 1.0 / (frames_count * speed)
    output_path = os.path.join(OUTPUT_DIR, f"{OUTPUT_BASENAME}_animation.gif")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"Exporting GIF to {output_path}...")
    imageio.mimsave(output_path, frames, duration=duration, loop=0)
    print(f"Animation exported successfully!")


# ============================================================================
# PARAMETER UPDATE HANDLERS
# ============================================================================


def apply_params_to_ui(state: UIState, new_params: LissajousParams):
    """Update the plot with new parameters from file."""
    state.params = new_params
    if state.fig_plot:
        dpi = state.fig_plot.get_dpi()
        size_in = new_params.FIG_SIZE_PX / dpi
        state.fig_plot.set_size_inches(size_in, size_in, forward=True)
    update_plot(state)

    # Export GIF if requested when parameters are updated from file
    if state.save_gif:
        export_animation_to_gif(new_params)


# ============================================================================
# UI CREATION
# ============================================================================


def create_ui(state: UIState):
    """Create the plot figure."""
    params = state.params
    dpi = 300
    fig_size_px = params.FIG_SIZE_PX
    state.fig_plot = plt.figure(
        "Lissajous Curve", figsize=(fig_size_px / dpi, fig_size_px / dpi), dpi=dpi
    )
    state.ax = state.fig_plot.add_subplot(111)
    bg_color = get_bg_color(params)
    state.fig_plot.patch.set_facecolor(bg_color)
    state.ax.set_facecolor(bg_color)

    update_plot(state)


# ============================================================================
# PARAMS FILE WATCHER
# ============================================================================


def watch_params_file(state: UIState):
    last_mtime = os.path.getmtime(PARAMS_FILE) if os.path.exists(PARAMS_FILE) else None
    while not state.params_watcher_stop.is_set():
        time.sleep(WATCH_INTERVAL_SEC)
        if state.fig_plot is not None and not plt.fignum_exists(state.fig_plot.number):
            state.params_watcher_stop.set()
            break
        try:
            mtime = os.path.getmtime(PARAMS_FILE)
        except FileNotFoundError:
            mtime = None
        if mtime and (last_mtime is None or mtime > last_mtime):
            state.params_reload_queue.put(load_parameters(PARAMS_FILE))
            last_mtime = mtime


def poll_params_queue(state: UIState):
    latest = None
    try:
        while True:
            latest = state.params_reload_queue.get_nowait()
    except queue.Empty:
        pass
    if latest:
        apply_params_to_ui(state, latest)
    return True


# ============================================================================
# MAIN ENTRY POINT
# ============================================================================


def main(save_gif: bool = False):
    params = load_parameters()
    state = UIState(params, save_gif=save_gif)

    create_ui(state)

    # Export GIF on initial load if requested
    if save_gif:
        export_animation_to_gif(params)

    # Start watcher
    watcher = threading.Thread(target=watch_params_file, args=(state,), daemon=True)
    watcher.start()

    # Timer-based queue polling
    if state.fig_plot:
        timer = state.fig_plot.canvas.new_timer(interval=WATCH_INTERVAL_MS)
        timer.add_callback(poll_params_queue, state)
        timer.start()

        state.fig_plot.canvas.mpl_connect(
            "close_event", lambda e: state.params_watcher_stop.set()
        )

    if state.fig_plot:
        state.fig_plot.show()
    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Lissajous Curve Generator")
    parser.add_argument(
        "--save-gif",
        action="store_true",
        help="Export animation to GIF after loading/updating parameters",
    )
    args = parser.parse_args()

    try:
        main(save_gif=args.save_gif)
    except KeyboardInterrupt:
        print("Exiting...")
        plt.close("all")
