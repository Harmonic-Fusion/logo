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
from PIL import Image, ImageDraw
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
    position: float  # Normalized position [0, 1] relative to clipped range (CLIP_START to CLIP_END)
    color: Union[str, List[float]]  # Support hex or RGB [0-1]
    alpha: float = 1.0


class ZOrderSegment(BaseModel):
    position: float  # Normalized position [0, 1] relative to clipped range (CLIP_START to CLIP_END)
    z: float


class LissajousParams(BaseModel):
    A: float = 2.0
    B: float = 3.0
    DELTA: float = np.pi / 4
    DELTA_Y: float = 0.0
    CYCLES: List[float] = [0.0, 1.0]
    N_SAMPLES: int = 6000
    SAMPLE_MULTIPLIER: float = 2.0
    CLIP_START: float = 0.0  # Normalized start position [0, 1] relative to CYCLES range
    CLIP_END: float = 1.0  # Normalized end position [0, 1] relative to CYCLES range
    ROTATION_ANGLE: float = -90.0
    COLORMAP: str = "winter"
    COLOR_FILTER: str = "none"
    COLOR_OFFSET: float = 0.0  # Offset for color mapping [0, 1], wraps around
    DRAW_REVERSE: bool = False
    CRAYONS: Dict[str, str] = Field(default_factory=dict)
    CUSTOM_COLORS: Optional[List[ColorStop]] = None
    FIG_SIZE_PX: int = 800
    DPI: int = 300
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
    ENABLE_POINT_LABELS: bool = False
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

    def __init__(self, params: LissajousParams, save_gif: bool = False, save_renders: bool = True):
        self.params = params
        self.fig_plot: Figure = None  # type: ignore
        self.ax: plt.Axes = None  # type: ignore
        self.params_reload_queue: queue.Queue = queue.Queue()
        self.params_watcher_stop = threading.Event()
        self.save_gif = save_gif
        self.save_renders = save_renders
        # For hover labels
        self.point_data: Optional[Dict[str, np.ndarray]] = None
        self.hover_annotation: Optional[Any] = None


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
    """Create a custom colormap from color stops using high-resolution interpolation."""
    print(f"Creating custom colormap with {len(color_stops)} color stops (cyclical={cyclical})")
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

    # Extract positions and convert colors to RGB arrays
    positions = np.array([sd["position"] for sd in sorted_stops])
    rgb_list: List[List[float]] = []
    alpha_list: List[float] = []
    for sd in sorted_stops:
        try:
            rgb = hex_to_rgb(sd["color"])
        except ValueError:
            rgb = hex_to_rgb("#0000ff")
        rgb_list.append(rgb)
        alpha_list.append(sd["alpha"])
    
    rgb_colors = np.array(rgb_list)
    alpha_values = np.array(alpha_list)

    # Generate high-resolution color array (4096 samples for smooth interpolation)
    n_samples = 4096
    sample_positions = np.linspace(0.0, 1.0, n_samples)
    
    # Use cubic interpolation for smooth color transitions
    # if len(positions) >= 4:
    #     interp_kind = "cubic"
    # elif len(positions) >= 2:
    #     interp_kind = "quadratic" if len(positions) >= 3 else "linear"
    # else:
    interp_kind = "linear"
    
    # Interpolate RGB channels and alpha separately
    interp_r = interp1d(positions, rgb_colors[:, 0], kind=interp_kind, 
                       bounds_error=False, fill_value="extrapolate")
    interp_g = interp1d(positions, rgb_colors[:, 1], kind=interp_kind,
                       bounds_error=False, fill_value="extrapolate")
    interp_b = interp1d(positions, rgb_colors[:, 2], kind=interp_kind,
                       bounds_error=False, fill_value="extrapolate")
    interp_a = interp1d(positions, alpha_values, kind=interp_kind,
                       bounds_error=False, fill_value="extrapolate")
    
    r_samples = np.clip(interp_r(sample_positions), 0, 1)
    g_samples = np.clip(interp_g(sample_positions), 0, 1)
    b_samples = np.clip(interp_b(sample_positions), 0, 1)
    a_samples = np.clip(interp_a(sample_positions), 0, 1)
    
    # Combine into RGBA array
    high_res_colors = np.column_stack([r_samples, g_samples, b_samples, a_samples])
    
    # Create colormap from high-resolution color list
    return LinearSegmentedColormap.from_list("custom", high_res_colors, N=n_samples)


def apply_color_filter_to_cmap(cmap, filter_name):
    """Return a colormap with a color-vision filter applied."""
    filter_key = (filter_name or "none").lower()
    if filter_key == "none":
        return cmap
    
    print(f"Applying color filter: {filter_key}")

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
        print(f"Parameters saved successfully to '{filename}'")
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
        params = LissajousParams(**data)
        print(f"Parameters loaded successfully from '{filename}'")
        return params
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
        print(f"Calculating max x position: cycles=[{start_cycle}, {end_cycle}], samples={n_samples}")
        t = np.linspace(start_cycle * 2 * np.pi, end_cycle * 2 * np.pi, n_samples)
        if params.DRAW_REVERSE:
            t = t[::-1]

        x = np.sin(params.A * t + params.DELTA)
        y = np.sin(params.B * t + params.DELTA_Y)

        if params.ROTATION_ANGLE != 0:
            angle_rad = np.deg2rad(params.ROTATION_ANGLE)
            cos_a, sin_a = np.cos(angle_rad), np.sin(angle_rad)
            x, y = x * cos_a - y * sin_a, x * sin_a + y * cos_a

        # Convert normalized CLIP_START/CLIP_END to actual t values based on CYCLES range
        t_start = start_cycle * 2 * np.pi
        t_end = end_cycle * 2 * np.pi
        clip_t_start = t_start + params.CLIP_START * (t_end - t_start)
        clip_t_end = t_start + params.CLIP_END * (t_end - t_start)
        
        # Clip based on t values
        clip_mask = (t >= clip_t_start) & (t <= clip_t_end)
        x_clipped, t_clipped = x[clip_mask], t[clip_mask]
        
        # Normalize position for finding max
        if len(t_clipped) > 0:
            t_min, t_max = t_clipped.min(), t_clipped.max()
            if t_max > t_min:
                pos_clipped = (t_clipped - t_min) / (t_max - t_min)
            else:
                pos_clipped = np.zeros_like(t_clipped)
        else:
            pos_clipped = np.array([])
        
        if len(pos_clipped) == 0:
            print("Warning: No points after clipping in calculate_max_x_position")
            return None

        max_pos = float(pos_clipped[np.argmax(x_clipped)])
        print(f"Max x position calculated: {max_pos:.6f}")
        return max_pos
    except Exception as e:
        print(f"Error calculating max x position: {e}")
        return None


def build_point_zorders(
    num_points, z_segments: Optional[List[ZOrderSegment]], params: LissajousParams
):
    """Build per-point z-order array using smooth cubic interpolation."""
    if not z_segments:
        print(f"No z-order segments provided, using default ordering for {num_points} points")
        return None
    
    print(f"Building z-orders for {num_points} points from {len(z_segments)} segments")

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
    
    print(f"Z-order interpolation complete: min={z_orders.min():.3f}, max={z_orders.max():.3f}")

    return z_orders.round(2)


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


def add_rounded_corners(img: Image.Image, corner_radius: float) -> Image.Image:
    """Add rounded corners to an image by applying a mask.
    
    Args:
        img: PIL Image to round corners on
        corner_radius: Radius of the rounded corners (in pixels)
        
    Returns:
        Image with rounded corners applied
    """
    width, height = img.size
    # Create a mask with rounded corners
    mask = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(mask)
    # Draw a rounded rectangle filled with white
    draw.rounded_rectangle(
        [(0, 0), (width, height)],
        radius=int(corner_radius),
        fill=255
    )
    # Apply the mask to the alpha channel
    if img.mode == "RGBA":
        img.putalpha(mask)
    else:
        img = img.convert("RGBA")
        img.putalpha(mask)
    return img


def get_figsize(params: LissajousParams) -> Tuple[float, float]:
    """Calculate figure size in inches from params.
    
    Args:
        params: LissajousParams instance containing FIG_SIZE_PX and DPI
        
    Returns:
        Tuple of (width, height) in inches
    """
    size_inches = params.FIG_SIZE_PX / params.DPI
    return (size_inches, size_inches)


def update_plot(state: UIState, wave_position=None):
    """Generate and update the Lissajous curve plot."""
    params = state.params
    ax = state.ax
    if ax is None:
        print("Warning: Cannot update plot - axis is None")
        return

    print(f"Updating plot (wave_position={wave_position}, samples={params.N_SAMPLES}, A={params.A}, B={params.B})")
    ax.clear()
    # Clear hover annotation when plot is cleared
    state.hover_annotation = None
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

    # Convert normalized CLIP_START/CLIP_END to actual t values based on CYCLES range
    t_start = start_cycle * 2 * np.pi
    t_end = end_cycle * 2 * np.pi
    clip_t_start = t_start + params.CLIP_START * (t_end - t_start)
    clip_t_end = t_start + params.CLIP_END * (t_end - t_start)
    
    # Clip based on t values
    clip_mask = (t >= clip_t_start) & (t <= clip_t_end)
    x_clipped, y_clipped, t_clipped = x[clip_mask], y[clip_mask], t[clip_mask]
    
    # Normalize position_clipped to [0, 1] for color mapping
    if len(t_clipped) > 0:
        t_min, t_max = t_clipped.min(), t_clipped.max()
        if t_max > t_min:
            position_clipped = (t_clipped - t_min) / (t_max - t_min)
        else:
            position_clipped = np.zeros_like(t_clipped)
    else:
        position_clipped = np.array([])
    
    print(f"After clipping: {len(x_clipped)} points (normalized clip: [{params.CLIP_START:.4f}, {params.CLIP_END:.4f}], t range: [{clip_t_start:.4f}, {clip_t_end:.4f}] radians)")

    if params.CUSTOM_COLORS and len(params.CUSTOM_COLORS) >= 2:
        cmap = create_custom_colormap(
            params.CUSTOM_COLORS, params.CRAYONS, cyclical=True
        )
        print(f"Using custom colormap with {len(params.CUSTOM_COLORS)} color stops")
    else:
        cmap = plt.get_cmap(params.COLORMAP)
        print(f"Using built-in colormap: {params.COLORMAP}")

    cmap = apply_color_filter_to_cmap(cmap, params.COLOR_FILTER)
    # Apply color offset with wrapping
    c = (position_clipped + params.COLOR_OFFSET) % 1.0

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
    print(f"Rendering {len(x_clipped)} points with marker sizes: min={marker_sizes.min():.1f}, max={marker_sizes.max():.1f}")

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

    # Store point data for hover labels if enabled
    if params.ENABLE_POINT_LABELS:
        state.point_data = {
            "x": x_clipped.copy(),
            "y": y_clipped.copy(),
            "position": position_clipped.copy(),
            "t": t_clipped.copy(),
        }
    else:
        state.point_data = None
        if state.hover_annotation:
            state.hover_annotation.set_visible(False)
    
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(-params.AXIS_LIMIT, params.AXIS_LIMIT)
    ax.set_ylim(-params.AXIS_LIMIT, params.AXIS_LIMIT)
    ax.axis("off")
    if state.fig_plot:
        state.fig_plot.set_dpi(params.DPI)
        state.fig_plot.set_size_inches(*get_figsize(params))
    print(f"Plot updated: axis_limit={params.AXIS_LIMIT}, rotation={params.ROTATION_ANGLE}°")
    ax.figure.canvas.draw_idle()
    if state.save_renders:
        save_render_outputs(ax.figure, params)


def save_render_outputs(fig, params: LissajousParams):
    """Save current render to SVG/PNG variants and generate favicons/icons."""
    try:
        print(f"Saving render outputs to '{OUTPUT_DIR}' directory...")
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        save_kwargs = dict(bbox_inches="tight", pad_inches=0)
        base_path = os.path.join(OUTPUT_DIR, OUTPUT_BASENAME)

        fig.savefig(f"{base_path}.svg", format="svg", **save_kwargs)
        print(f"  Saved: {base_path}.svg")
        transparent_png = f"{base_path}_transparent.png"
        fig.savefig(transparent_png, format="png", transparent=True, **save_kwargs)
        print(f"  Saved: {transparent_png}")

        # Resampling method handling
        try:
            resampling = Image.Resampling.LANCZOS  # type: ignore
        except AttributeError:
            resampling = Image.LANCZOS  # type: ignore

        if os.path.exists(transparent_png):
            with Image.open(transparent_png) as img:
                img = img.convert("RGBA")
            img_w, img_h = img.size

            print(f"  Processing {len(params.OUTPUT_BACKGROUNDS)} background variants...")
            for variant_name, bg_spec in params.OUTPUT_BACKGROUNDS.items():
                resolved_bg = resolve_background_color(bg_spec)
                variant_dir = os.path.join(OUTPUT_DIR, variant_name)
                os.makedirs(variant_dir, exist_ok=True)
                variant_base = os.path.join(variant_dir, OUTPUT_BASENAME)
                print(f"    Variant: {variant_name} (bg={bg_spec})")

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

                print(f"      Generating {len(params.ICON_SIZES_PX)} icon sizes...")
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
                    # Render at higher resolution (3x) for better quality, then downscale
                    high_res_size = fav_size * 5
                    fav_res_high = v_img.resize((high_res_size, high_res_size), resample=resampling)
                    bg_rgb = tuple(int(c * 255) for c in hex_to_rgb(resolved_bg)) + (
                        255,
                    )
                    fav_bg_high = Image.new("RGBA", (high_res_size, high_res_size), bg_rgb)
                    fav_bg_high.paste(fav_res_high, (0, 0), fav_res_high)
                    # Add rounded corners to favicon background at high resolution
                    corner_radius_high = high_res_size * 0.20
                    fav_bg_high = add_rounded_corners(fav_bg_high, corner_radius_high)
                    # Downscale to final size for better quality
                    fav_bg = fav_bg_high.resize((fav_size, fav_size), resample=resampling)
                    favicon_path = os.path.join(variant_dir, "favicon.ico")
                    fav_bg.save(
                        favicon_path,
                        format="ICO",
                        sizes=[(s, s) for s in params.FAVICON_SIZES_PX],
                    )
                    print(f"      Saved favicon: {favicon_path}")

            # Default favicon in root
            bg_color = get_bg_color(params)
            fav_size = max(params.FAVICON_SIZES_PX)
            # Render at higher resolution (3x) for better quality, then downscale
            high_res_size = fav_size * 3
            fav_res_high = img.resize((high_res_size, high_res_size), resample=resampling)
            bg_rgb = tuple(int(c * 255) for c in hex_to_rgb(bg_color)) + (255,)
            root_fav_bg_high = Image.new("RGBA", (high_res_size, high_res_size), bg_rgb)
            root_fav_bg_high.paste(fav_res_high, (0, 0), fav_res_high)
            # Add rounded corners to favicon background at high resolution
            corner_radius_high = high_res_size * 0.12  # 12% of size for rounded corners
            root_fav_bg_high = add_rounded_corners(root_fav_bg_high, corner_radius_high)
            # Downscale to final size for better quality
            root_fav_bg = root_fav_bg_high.resize((fav_size, fav_size), resample=resampling)
            root_favicon_path = os.path.join(OUTPUT_DIR, "favicon.ico")
            root_fav_bg.save(
                root_favicon_path,
                format="ICO",
                sizes=[(s, s) for s in params.FAVICON_SIZES_PX],
            )
            print(f"  Saved root favicon: {root_favicon_path}")
            print(f"Render outputs saved successfully")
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

    # Convert normalized CLIP_START/CLIP_END to actual t values based on CYCLES range
    t_start = start_cycle * 2 * np.pi
    t_end = end_cycle * 2 * np.pi
    clip_t_start = t_start + params.CLIP_START * (t_end - t_start)
    clip_t_end = t_start + params.CLIP_END * (t_end - t_start)
    
    # Clip based on t values
    clip_mask = (t >= clip_t_start) & (t <= clip_t_end)
    x_clipped, y_clipped, t_clipped = x[clip_mask], y[clip_mask], t[clip_mask]
    
    # Normalize position_clipped to [0, 1] for color mapping
    if len(t_clipped) > 0:
        t_min, t_max = t_clipped.min(), t_clipped.max()
        if t_max > t_min:
            position_clipped = (t_clipped - t_min) / (t_max - t_min)
        else:
            position_clipped = np.zeros_like(t_clipped)
    else:
        position_clipped = np.array([])

    if params.CUSTOM_COLORS and len(params.CUSTOM_COLORS) >= 2:
        cmap = create_custom_colormap(
            params.CUSTOM_COLORS, params.CRAYONS, cyclical=True
        )
    else:
        cmap = plt.get_cmap(params.COLORMAP)

    cmap = apply_color_filter_to_cmap(cmap, params.COLOR_FILTER)
    # Apply color offset with wrapping
    c = (position_clipped + params.COLOR_OFFSET) % 1.0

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


def generate_animation_frame(params: LissajousParams, frame_num, total_frames):
    wave_position = frame_num / total_frames
    temp_fig = Figure(figsize=get_figsize(params), dpi=params.DPI)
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
        dpi=params.DPI,
    )
    buf.seek(0)
    img = Image.open(buf).convert("RGBA")
    frame = np.array(img)
    buf.close()
    temp_fig.clear()
    plt.close(temp_fig)
    return frame


def export_animation_to_gif(params: LissajousParams):
    frames_count = int(params.ANIMATION_FRAMES)
    speed = params.ANIMATION_SPEED
    print(f"Starting animation export: {frames_count} frames at {speed}x speed...")
    import sys

    frames = []
    try:
        for i in range(frames_count):
            if i % 10 == 0 or i == frames_count - 1:
                print(f"  Frame {i+1}/{frames_count}...", flush=True)
            try:
                frame = generate_animation_frame(params, i, frames_count)
                frames.append(frame)
            except Exception as e:
                print(f"    Error generating frame {i+1}: {e}", flush=True)
                raise

        duration = 1.0 / (frames_count * speed)
        output_path = os.path.join(OUTPUT_DIR, f"{OUTPUT_BASENAME}_animation.gif")
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        print(f"Exporting GIF to {output_path} (duration={duration:.4f}s per frame, total={duration*frames_count:.2f}s)...", flush=True)
        imageio.mimsave(output_path, frames, duration=duration, loop=0)
        file_size_mb = os.path.getsize(output_path) / 1024 / 1024
        print(f"Animation exported successfully! ({len(frames)} frames, {file_size_mb:.2f} MB)", flush=True)
    except Exception as e:
        print(f"Error during animation export: {e}", flush=True)
        import traceback
        traceback.print_exc()
        raise


# ============================================================================
# PARAMETER UPDATE HANDLERS
# ============================================================================


def apply_params_to_ui(state: UIState, new_params: LissajousParams):
    """Update the plot with new parameters from file."""
    print(f"Applying new parameters to UI (fig_size={new_params.FIG_SIZE_PX}px, dpi={new_params.DPI})")
    state.params = new_params
    if state.fig_plot:
        state.fig_plot.set_dpi(new_params.DPI)
        state.fig_plot.set_size_inches(*get_figsize(new_params), forward=True)
        print(f"  Figure size updated: {get_figsize(new_params)[0]:.2f} inches @ {new_params.DPI} DPI")
    update_plot(state)

    # Export GIF if requested when parameters are updated from file
    if state.save_gif:
        print("  GIF export requested, generating animation...")
        export_animation_to_gif(new_params)


# ============================================================================
# HOVER LABEL HANDLERS
# ============================================================================


def on_hover(event, state: UIState):
    """Handle mouse hover events to show point labels."""
    if not state.params.ENABLE_POINT_LABELS or state.point_data is None:
        return
    
    if event.inaxes != state.ax:
        if state.hover_annotation:
            state.hover_annotation.set_visible(False)
            state.fig_plot.canvas.draw_idle()
        return
    
    # Find nearest point
    x_data = state.point_data["x"]
    y_data = state.point_data["y"]
    position_data = state.point_data["position"]
    t_data = state.point_data["t"]
    
    # Calculate distances from mouse to all points
    dx = x_data - event.xdata
    dy = y_data - event.ydata
    distances = np.sqrt(dx**2 + dy**2)
    
    # Find nearest point within reasonable distance (5% of axis limit)
    threshold = state.params.AXIS_LIMIT * 0.05
    nearest_idx = np.argmin(distances)
    
    if distances[nearest_idx] < threshold:
        x_point = x_data[nearest_idx]
        y_point = y_data[nearest_idx]
        pos = position_data[nearest_idx]
        t_val = t_data[nearest_idx]
        
        # Create or update annotation
        if state.hover_annotation is None:
            state.hover_annotation = state.ax.annotate(
                "",
                xy=(x_point, y_point),
                xytext=(10, 10),
                textcoords="offset points",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8, edgecolor="black"),
                arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=0"),
                fontsize=9,
            )
        
        # Update annotation text and position
        label_text = f"pos: {pos:.3f}\nt: {t_val:.3f}\nx: {x_point:.3f}\ny: {y_point:.3f}"
        state.hover_annotation.set_text(label_text)
        state.hover_annotation.xy = (x_point, y_point)
        state.hover_annotation.set_visible(True)
    else:
        if state.hover_annotation:
            state.hover_annotation.set_visible(False)
    
    state.fig_plot.canvas.draw_idle()


# ============================================================================
# UI CREATION
# ============================================================================


def create_ui(state: UIState):
    """Create the plot figure."""
    params = state.params
    print(f"Creating UI: figure size={params.FIG_SIZE_PX}px, DPI={params.DPI}")
    state.fig_plot = plt.figure(
        "Lissajous Curve", figsize=get_figsize(params), dpi=params.DPI
    )
    state.ax = state.fig_plot.add_subplot(111)
    bg_color = get_bg_color(params)
    state.fig_plot.patch.set_facecolor(bg_color)
    state.ax.set_facecolor(bg_color)
    print(f"  Background color: {bg_color}")

    # Connect hover event handler if point labels are enabled
    if params.ENABLE_POINT_LABELS:
        state.fig_plot.canvas.mpl_connect("motion_notify_event", lambda e: on_hover(e, state))
        print("  Point hover labels enabled")

    update_plot(state)


# ============================================================================
# PARAMS FILE WATCHER
# ============================================================================


def watch_params_file(state: UIState):
    print(f"Starting parameter file watcher for '{PARAMS_FILE}' (checking every {WATCH_INTERVAL_SEC}s)")
    last_mtime = os.path.getmtime(PARAMS_FILE) if os.path.exists(PARAMS_FILE) else None
    if last_mtime:
        print(f"  Initial file mtime: {last_mtime}")
    while not state.params_watcher_stop.is_set():
        time.sleep(WATCH_INTERVAL_SEC)
        if state.fig_plot is not None and not plt.fignum_exists(state.fig_plot.number):
            print("  Figure closed, stopping parameter watcher")
            state.params_watcher_stop.set()
            break
        try:
            mtime = os.path.getmtime(PARAMS_FILE)
        except FileNotFoundError:
            mtime = None
        if mtime and (last_mtime is None or mtime > last_mtime):
            print(f"  Parameter file changed (mtime: {last_mtime} -> {mtime}), queuing reload...")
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
        print("Polling parameter queue: new parameters detected, applying...")
        apply_params_to_ui(state, latest)
    return True


# ============================================================================
# MAIN ENTRY POINT
# ============================================================================


def main(save_gif: bool = False, save_renders: bool = True):
    print("=" * 60)
    print("Lissajous Curve Generator - Starting")
    print("=" * 60)
    params = load_parameters()
    print(f"Loaded parameters: A={params.A}, B={params.B}, DELTA={params.DELTA:.4f}, DELTA_Y={params.DELTA_Y:.4f}")
    state = UIState(params, save_gif=save_gif, save_renders=save_renders)
    if save_gif:
        print("GIF export enabled")
    if not save_renders:
        print("Render saving disabled")

    create_ui(state)

    # Export GIF on initial load if requested
    if save_gif:
        export_animation_to_gif(params)

    # Start watcher
    watcher = threading.Thread(target=watch_params_file, args=(state,), daemon=True)
    watcher.start()
    print("Parameter file watcher thread started")

    # Timer-based queue polling
    if state.fig_plot:
        timer = state.fig_plot.canvas.new_timer(interval=WATCH_INTERVAL_MS)
        timer.add_callback(poll_params_queue, state)
        timer.start()
        print(f"Parameter queue polling timer started (interval={WATCH_INTERVAL_MS}ms)")

        state.fig_plot.canvas.mpl_connect(
            "close_event", lambda e: state.params_watcher_stop.set()
        )

    if state.fig_plot:
        state.fig_plot.show()
        print("Figure window opened")
    print("Entering main event loop...")
    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Lissajous Curve Generator")
    parser.add_argument(
        "--save-gif",
        action="store_true",
        help="Export animation to GIF after loading/updating parameters",
    )
    parser.add_argument(
        "--save-renders",
        action="store_true",
        default=False,
        help="Save render outputs (SVG, PNG, icons) when plot is updated (default: True)",
    )
    args = parser.parse_args()

    try:
        main(save_gif=args.save_gif, save_renders=args.save_renders)
    except KeyboardInterrupt:
        print("\nKeyboard interrupt received, exiting...")
        plt.close("all")
    except Exception as e:
        print(f"\nFatal error: {e}")
        import traceback
        traceback.print_exc()
        plt.close("all")
