import numpy as np
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.widgets import Slider, TextBox, RadioButtons, Button
from matplotlib.colors import LinearSegmentedColormap, Normalize
from scipy.interpolate import interp1d # type: ignore
import json
import os
import queue
import threading
import time
import io
from PIL import Image
import imageio # type: ignore
from typing import Dict, List, Tuple, Optional, Any, Union
from pydantic import BaseModel, Field

# ============================================================================
# CONSTANTS & CONFIGURATION
# ============================================================================

PARAMS_FILE = 'params.json'
WATCH_INTERVAL_SEC = 1.0
WATCH_INTERVAL_MS = int(WATCH_INTERVAL_SEC * 1000)
OUTPUT_DIR = 'renders'
OUTPUT_BASENAME = 'lissajous'

colormaps = ['winter', 'viridis', 'plasma', 'inferno', 'magma', 'coolwarm', 
             'rainbow', 'turbo', 'jet', 'hot', 'cool', 'spring', 'summer', 'autumn']

color_filter_options = [
    ('None', 'none'),
    ('Grayscale', 'grayscale'),
    ('Deuteranopia', 'deuteranopia'),
    ('Protanopia', 'protanopia'),
    ('Tritanopia', 'tritanopia'),
]
filter_label_to_value = {label: value for label, value in color_filter_options}
filter_value_to_index = {value: idx for idx, (_, value) in enumerate(color_filter_options)}

COLOR_FILTER_MATRICES = {
    'protanopia': np.array([
        [0.56667, 0.43333, 0.0],
        [0.55833, 0.44167, 0.0],
        [0.0,      0.24167, 0.75833],
    ]),
    'deuteranopia': np.array([
        [0.625, 0.375, 0.0],
        [0.7,   0.3,   0.0],
        [0.0,   0.3,   0.7],
    ]),
    'tritanopia': np.array([
        [0.95,  0.05,   0.0],
        [0.0,   0.43333,0.56667],
        [0.0,   0.475,  0.525],
    ]),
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
    COLORMAP: str = 'winter'
    COLOR_FILTER: str = 'none'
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
        'light': '#ffffff',
        'dark': '#2D2C2B',
        'transparent': None,
        'white_on_black': '#000000',
        'black_on_white': '#ffffff',
    }

class UIState:
    """Holds the mutable UI state and references to avoid globals."""
    def __init__(self, params: LissajousParams):
        self.params = params
        self.fig_plot: Figure = None # type: ignore
        self.ax: plt.Axes = None # type: ignore
        self.fig_controls: Figure = None # type: ignore
        self.control_panel: plt.Axes = None # type: ignore
        self.sliders: Dict[str, Slider] = {}
        self.text_boxes: Dict[str, TextBox] = {}
        self.hover_annotation: Optional[Any] = None
        self.point_data: Dict[str, Optional[np.ndarray]] = {
            'x': None, 'y': None, 'colors': None,
            'z_orders': None, 'positions': None
        }
        self.suppress_callbacks = False
        self.params_reload_queue: queue.Queue = queue.Queue()
        self.params_watcher_stop = threading.Event()

        # UI Elements references to keep them alive
        self.reverse_radio: RadioButtons = None # type: ignore
        self.color_filter_radio: RadioButtons = None # type: ignore
        self.enable_labels_radio: RadioButtons = None # type: ignore
        self.export_button: Button = None # type: ignore

# ============================================================================
# COLOR HELPERS
# ============================================================================

def rgb_to_hex(rgb):
    """Convert RGB [0-1] to hex string."""
    return '#{:02x}{:02x}{:02x}'.format(int(rgb[0]*255), int(rgb[1]*255), int(rgb[2]*255))

def hex_to_rgb(hex_str):
    """Convert hex string to RGB [0-1]."""
    hex_str = hex_str.lstrip('#')
    return [int(hex_str[i:i+2], 16)/255.0 for i in (0, 2, 4)]

def resolve_color_reference(color, crayons):
    """Resolve CRAYONS.* references to hex strings when available."""
    if isinstance(color, str) and color.startswith('CRAYONS.'):
        key = color.split('.', 1)[1]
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
        resolved_stops.append({'position': cs.position, 'color': color_value, 'alpha': alpha_val})

    sorted_stops = sorted(resolved_stops, key=lambda x: x['position'])
    
    if cyclical and len(sorted_stops) > 0:
        first_stop = sorted_stops[0]
        last_stop = sorted_stops[-1]
        if last_stop['position'] < 0.999999:
            buffer_pos = min(0.999999, last_stop['position'] + 1e-6)
            sorted_stops.append({
                'position': buffer_pos,
                'color': last_stop['color'],
                'alpha': last_stop['alpha'],
            })
        sorted_stops.append({
            'position': 1.0,
            'color': first_stop['color'],
            'alpha': first_stop.get('alpha', 1.0),
        })
    
    cdict: Dict[str, List[Tuple[float, float, float]]] = {'red': [], 'green': [], 'blue': [], 'alpha': []}
    for sd in sorted_stops:
        pos, color = sd['position'], sd['color']
        alpha_val = sd['alpha']
        try:
            rgb = hex_to_rgb(color)
        except ValueError:
            rgb = hex_to_rgb("#0000ff")
        r, g, b = rgb[0], rgb[1], rgb[2]
        cdict['red'].append((pos, r, r))
        cdict['green'].append((pos, g, g))
        cdict['blue'].append((pos, b, b))
        cdict['alpha'].append((pos, alpha_val, alpha_val))
    
    return LinearSegmentedColormap('custom', cdict)  # type: ignore[arg-type]

def apply_color_filter_to_cmap(cmap, filter_name):
    """Return a colormap with a color-vision filter applied."""
    filter_key = (filter_name or 'none').lower()
    if filter_key == 'none':
        return cmap
    
    colors = cmap(np.linspace(0, 1, 256))
    if filter_key == 'grayscale':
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
        with open(filename, 'w') as f:
            f.write(params.model_dump_json(indent=2))
    except Exception as e:
        print(f"Error saving parameters: {e}")

def load_parameters(filename=PARAMS_FILE) -> LissajousParams:
    """Load parameters from a JSON file, or return defaults."""
    if not os.path.exists(filename):
        print(f"Parameter file '{filename}' not found. Using default parameters.")
        return LissajousParams()

    try:
        with open(filename, 'r') as f:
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
        t = np.linspace(start_cycle * 2*np.pi, end_cycle * 2*np.pi, n_samples)
        if params.DRAW_REVERSE:
            t = t[::-1]
        
        x = np.sin(params.A * t + params.DELTA)
        y = np.sin(params.B * t)

        if params.ROTATION_ANGLE != 0:
            angle_rad = np.deg2rad(params.ROTATION_ANGLE)
            cos_a, sin_a = np.cos(angle_rad), np.sin(angle_rad)
            x, y = x * cos_a - y * sin_a, x * sin_a + y * cos_a

        normalized_position = np.linspace(0, 1, n_samples)
        clip_mask = (normalized_position >= params.CLIP_START) & (normalized_position <= params.CLIP_END)
        x_clipped, pos_clipped = x[clip_mask], normalized_position[clip_mask]

        return float(pos_clipped[np.argmax(x_clipped)])
    except Exception as e:
        print(f"Error calculating max x position: {e}")
        return None

def build_point_zorders(num_points, z_segments: Optional[List[ZOrderSegment]], params: LissajousParams):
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
        interp_func = interp1d(positions, z_values, kind='cubic', bounds_error=False, fill_value='extrapolate')
        z_orders = interp_func(point_positions)
    elif len(positions) >= 2:
        kind = 'quadratic' if len(positions) >= 3 else 'linear'
        interp_func = interp1d(positions, z_values, kind=kind, bounds_error=False, fill_value='extrapolate')
        z_orders = interp_func(point_positions)
    else:
        z_orders = np.interp(point_positions, positions, z_values)
    
    return z_orders

# ============================================================================
# PLOT & RENDER FUNCTIONS
# ============================================================================

def get_bg_color(params: LissajousParams):
    """Get background color from params or return default dark."""
    return params.OUTPUT_BACKGROUNDS.get('dark', '#2D2C2B')

def resolve_background_color(bg_spec):
    if bg_spec is None or bg_spec == 'transparent':
        return None
    return bg_spec

def convert_curve_to_color(img, target_color):
    img_array = np.array(img)
    alpha_mask = img_array[:, :, 3] > 0
    new_array = img_array.copy()
    new_array[alpha_mask, 0:3] = target_color
    return Image.fromarray(new_array, 'RGBA')

def update_plot(state: UIState, wave_position=None):
    """Generate and update the Lissajous curve plot."""
    params = state.params
    ax = state.ax
    if ax is None: return

    ax.clear()
    bg_color = get_bg_color(params)
    ax.set_facecolor(bg_color)

    start_cycle, end_cycle = params.CYCLES[0], params.CYCLES[1]
    n_samples = int(params.N_SAMPLES)
    t = np.linspace(start_cycle * 2*np.pi, end_cycle * 2*np.pi, n_samples)
    if params.DRAW_REVERSE:
        t = t[::-1]
    
    x = np.sin(params.A * t + params.DELTA)
    y = np.sin(params.B * t)

    if params.ROTATION_ANGLE != 0:
        angle_rad = np.deg2rad(params.ROTATION_ANGLE)
        cos_a, sin_a = np.cos(angle_rad), np.sin(angle_rad)
        x, y = x * cos_a - y * sin_a, x * sin_a + y * cos_a

    normalized_position = np.linspace(0, 1, n_samples)
    clip_mask = (normalized_position >= params.CLIP_START) & (normalized_position <= params.CLIP_END)
    x_clipped, y_clipped, t_clipped = x[clip_mask], y[clip_mask], t[clip_mask]
    position_clipped = normalized_position[clip_mask]
    
    if params.CUSTOM_COLORS and len(params.CUSTOM_COLORS) >= 2:
        cmap = create_custom_colormap(params.CUSTOM_COLORS, params.CRAYONS, cyclical=True)
    else:
        cmap = plt.get_cmap(params.COLORMAP)
    
    cmap = apply_color_filter_to_cmap(cmap, params.COLOR_FILTER)
    c = position_clipped
    
    final_colors = cmap(c)
    if wave_position is not None:
        distances = np.abs(c - wave_position)
        distances = np.minimum(distances, 1.0 - distances)
        normalized_dist = distances / params.WAVE_WIDTH
        wave_brightness_mult = 1.0 + (params.WAVE_BRIGHTNESS - 1.0) * np.exp(-0.5 * (normalized_dist / 0.3) ** 2)
        final_colors[:, :3] = np.clip(final_colors[:, :3] * wave_brightness_mult[:, np.newaxis], 0, 1)

    if params.GLOBAL_ALPHA < 1.0:
        final_colors[:, 3] *= params.GLOBAL_ALPHA

    w_base = (params.WEIGHT_BASE_OFFSET +
              params.WEIGHT_AMPLITUDE * np.sin(params.WEIGHT_SIN_FREQ * t_clipped + params.WEIGHT_SIN_PHASE) *
              np.cos(params.WEIGHT_COS_FREQ * t_clipped + params.WEIGHT_COS_PHASE))
    x_weight = (x_clipped + 1) / 2
    w_raw = w_base * (params.WEIGHT_X_BLEND_MIN + (params.WEIGHT_X_BLEND_MAX - params.WEIGHT_X_BLEND_MIN) * x_weight)
    w_norm = (w_raw - w_raw.min()) / (w_raw.max() - w_raw.min())
    marker_sizes = (params.MIN_LINEWIDTH**2 + (w_norm**params.LINEWIDTH_EXPONENT) * (params.MAX_LINEWIDTH**2 - params.MIN_LINEWIDTH**2))

    z_orders = build_point_zorders(len(x_clipped), params.Z_ORDER_SEGMENTS, params)

    if params.ENABLE_LABELS:
        state.point_data.update({
            'x': x_clipped, 'y': y_clipped, 'colors': final_colors,
            'z_orders': z_orders if z_orders is not None else np.zeros(len(x_clipped)),
            'positions': position_clipped
        })
    else:
        state.point_data.update({k: None for k in state.point_data})

    if z_orders is None:
        ax.scatter(x_clipped, y_clipped, c=final_colors, s=marker_sizes, edgecolors='none', antialiased=True)
    else:
        sort_indices = np.argsort(z_orders)
        for idx in sort_indices:
            ax.scatter(x_clipped[idx], y_clipped[idx], c=[tuple(final_colors[idx])], s=[marker_sizes[idx]], edgecolors='none', antialiased=True, zorder=float(z_orders[idx]))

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
        save_kwargs = dict(bbox_inches='tight', pad_inches=0)
        base_path = os.path.join(OUTPUT_DIR, OUTPUT_BASENAME)

        fig.savefig(f"{base_path}.svg", format='svg', **save_kwargs)
        transparent_png = f"{base_path}_transparent.png"
        fig.savefig(transparent_png, format='png', transparent=True, **save_kwargs)

        # Resampling method handling
        try:
            resampling = Image.Resampling.LANCZOS # type: ignore
        except AttributeError:
            resampling = Image.LANCZOS # type: ignore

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
                if variant_name == 'white_on_black':
                    v_img = convert_curve_to_color(img, (255, 255, 255))
                elif variant_name == 'black_on_white':
                    v_img = convert_curve_to_color(img, (0, 0, 0))
                        
                if resolved_bg is None:
                    v_img.save(f"{variant_base}.png", format='PNG')
                else:
                    bg_rgb = tuple(int(c * 255) for c in hex_to_rgb(resolved_bg)) + (255,)
                    bg_img = Image.new("RGBA", (img_w, img_h), bg_rgb)
                    bg_img.paste(v_img, (0, 0), v_img)
                    bg_img.save(f"{variant_base}.png", format='PNG')

                for size in params.ICON_SIZES_PX:
                    resized = v_img.resize((size, size), resample=resampling)
                    if resolved_bg is None:
                        resized.save(f"{variant_base}_{size}.png", format='PNG')
                    else:
                        bg_rgb = tuple(int(c * 255) for c in hex_to_rgb(resolved_bg)) + (255,)
                        icon_bg = Image.new("RGBA", (size, size), bg_rgb)
                        icon_bg.paste(resized, (0, 0), resized)
                        icon_bg.save(f"{variant_base}_{size}.png", format='PNG')

                if resolved_bg is not None:
                    fav_size = max(params.FAVICON_SIZES_PX)
                    fav_res = v_img.resize((fav_size, fav_size), resample=resampling)
                    bg_rgb = tuple(int(c * 255) for c in hex_to_rgb(resolved_bg)) + (255,)
                    fav_bg = Image.new("RGBA", (fav_size, fav_size), bg_rgb)
                    fav_bg.paste(fav_res, (0, 0), fav_res)
                    fav_bg.save(os.path.join(variant_dir, "favicon.ico"), format='ICO', sizes=[(s, s) for s in params.FAVICON_SIZES_PX])

            # Default favicon in root
            bg_color = get_bg_color(params)
            fav_size = max(params.FAVICON_SIZES_PX)
            fav_res = img.resize((fav_size, fav_size), resample=resampling)
            bg_rgb = tuple(int(c * 255) for c in hex_to_rgb(bg_color)) + (255,)
            root_fav_bg = Image.new("RGBA", (fav_size, fav_size), bg_rgb)
            root_fav_bg.paste(fav_res, (0, 0), fav_res)
            root_fav_bg.save(os.path.join(OUTPUT_DIR, "favicon.ico"), format='ICO', sizes=[(s, s) for s in params.FAVICON_SIZES_PX])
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
    t = np.linspace(start_cycle * 2*np.pi, end_cycle * 2*np.pi, n_samples)
    if params.DRAW_REVERSE:
        t = t[::-1]
    
    x = np.sin(params.A * t + params.DELTA)
    y = np.sin(params.B * t)

    if params.ROTATION_ANGLE != 0:
        angle_rad = np.deg2rad(params.ROTATION_ANGLE)
        cos_a, sin_a = np.cos(angle_rad), np.sin(angle_rad)
        x, y = x * cos_a - y * sin_a, x * sin_a + y * cos_a

    normalized_position = np.linspace(0, 1, n_samples)
    clip_mask = (normalized_position >= params.CLIP_START) & (normalized_position <= params.CLIP_END)
    x_clipped, y_clipped, t_clipped = x[clip_mask], y[clip_mask], t[clip_mask]
    position_clipped = normalized_position[clip_mask]
    
    if params.CUSTOM_COLORS and len(params.CUSTOM_COLORS) >= 2:
        cmap = create_custom_colormap(params.CUSTOM_COLORS, params.CRAYONS, cyclical=True)
    else:
        cmap = plt.get_cmap(params.COLORMAP)
    
    cmap = apply_color_filter_to_cmap(cmap, params.COLOR_FILTER)
    c = position_clipped
    
    final_colors = cmap(c)
    if wave_position is not None:
        distances = np.abs(c - wave_position)
        distances = np.minimum(distances, 1.0 - distances)
        normalized_dist = distances / params.WAVE_WIDTH
        wave_mult = 1.0 + (params.WAVE_BRIGHTNESS - 1.0) * np.exp(-0.5 * (normalized_dist / 0.3) ** 2)
        final_colors[:, :3] = np.clip(final_colors[:, :3] * wave_mult[:, np.newaxis], 0, 1)

    if params.GLOBAL_ALPHA < 1.0:
        final_colors[:, 3] *= params.GLOBAL_ALPHA

    w_base = (params.WEIGHT_BASE_OFFSET +
              params.WEIGHT_AMPLITUDE * np.sin(params.WEIGHT_SIN_FREQ * t_clipped + params.WEIGHT_SIN_PHASE) *
              np.cos(params.WEIGHT_COS_FREQ * t_clipped + params.WEIGHT_COS_PHASE))
    x_weight = (x_clipped + 1) / 2
    w_raw = w_base * (params.WEIGHT_X_BLEND_MIN + (params.WEIGHT_X_BLEND_MAX - params.WEIGHT_X_BLEND_MIN) * x_weight)
    w_norm = (w_raw - w_raw.min()) / (w_raw.max() - w_raw.min())
    marker_sizes = (params.MIN_LINEWIDTH**2 + (w_norm**params.LINEWIDTH_EXPONENT) * (params.MAX_LINEWIDTH**2 - params.MIN_LINEWIDTH**2))

    z_orders = build_point_zorders(len(x_clipped), params.Z_ORDER_SEGMENTS, params)

    if z_orders is None:
        target_ax.scatter(x_clipped, y_clipped, c=final_colors, s=marker_sizes, edgecolors='none', antialiased=True)
    else:
        sort_indices = np.argsort(z_orders)
        for idx in sort_indices:
            target_ax.scatter(x_clipped[idx], y_clipped[idx], c=[tuple(final_colors[idx])], s=[marker_sizes[idx]], edgecolors='none', antialiased=True, zorder=float(z_orders[idx]))
    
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
    temp_fig.savefig(buf, format='png', bbox_inches='tight', pad_inches=0, facecolor=bg_color, dpi=dpi)
    buf.seek(0)
    img = Image.open(buf).convert('RGBA')
    frame = np.array(img)
    buf.close()
    return frame

def export_animation_to_gif(params: LissajousParams):
    frames_count = int(params.ANIMATION_FRAMES)
    speed = params.ANIMATION_SPEED
    print(f"Generating {frames_count} frames for animation...")
    
    frames = []
    for i in range(frames_count):
        if i % 10 == 0: print(f"  Frame {i+1}/{frames_count}...")
        frames.append(generate_animation_frame(params, i, frames_count))

    duration = 1.0 / (frames_count * speed)
    output_path = os.path.join(OUTPUT_DIR, f"{OUTPUT_BASENAME}_animation.gif")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"Exporting GIF to {output_path}...")
    imageio.mimsave(output_path, frames, duration=duration, loop=0)
    print(f"Animation exported successfully!")

# ============================================================================
# UI INTERACTION HANDLERS
# ============================================================================

def on_hover(event, state: UIState):
    """Handle mouse hover events to show point information labels."""
    ax = state.ax
    if ax is None or event.inaxes != ax or not state.params.ENABLE_LABELS:
        if state.hover_annotation is not None:
            state.hover_annotation.set_visible(False)
            if ax is not None: ax.figure.canvas.draw_idle()
        return
    
    pd = state.point_data
    if pd['x'] is None or pd['y'] is None or pd['colors'] is None or pd['positions'] is None or event.xdata is None or event.ydata is None:
        return
    
    distances = np.sqrt((pd['x'] - event.xdata)**2 + (pd['y'] - event.ydata)**2)
    threshold = state.params.AXIS_LIMIT * 2 * 0.02
    min_idx = np.argmin(distances)

    if distances[min_idx] > threshold:
        if state.hover_annotation is not None:
            state.hover_annotation.set_visible(False)
            ax.figure.canvas.draw_idle()
        return
    
    x_val, y_val = pd['x'][min_idx], pd['y'][min_idx]
    c_rgba = pd['colors'][min_idx]
    c_hex = '#{:02x}{:02x}{:02x}'.format(int(c_rgba[0]*255), int(c_rgba[1]*255), int(c_rgba[2]*255))

    label_text = (f"Position: {pd['positions'][min_idx]:.2%}\n"
                  f"Color: {c_hex}\n"
                  f"RGBA: ({c_rgba[0]:.3f}, {c_rgba[1]:.3f}, {c_rgba[2]:.3f}, {c_rgba[3]:.3f})\n"
                  f"Z-order: {pd['z_orders'][min_idx]:.3f}" if pd['z_orders'] is not None else ""
        f"X: {x_val:.4f}\n"
                  f"Y: {y_val:.4f}")

    if state.hover_annotation is None:
        state.hover_annotation = ax.annotate(label_text, xy=(x_val, y_val), xytext=(10, 10), textcoords='offset points',
            bbox=dict(boxstyle='round,pad=0.5', facecolor='white', alpha=0.9, edgecolor='black'),
                                             fontsize=8, zorder=1000)
    else:
        state.hover_annotation.xy = (x_val, y_val)
        state.hover_annotation.set_text(label_text)
        state.hover_annotation.set_visible(True)
    ax.figure.canvas.draw_idle()

def update_from_slider(name, val, state: UIState):
    if state.suppress_callbacks: return

    if name in ['CYCLES_START', 'CYCLES_END']:
        start = state.sliders['CYCLES_START'].val
        end = state.sliders['CYCLES_END'].val
        state.params.CYCLES = [start, end]
    else:
        setattr(state.params, name, state.sliders[name].val)

    val_to_set = getattr(state.params, name) if name not in ['CYCLES_START', 'CYCLES_END'] else (state.params.CYCLES[0] if name == 'CYCLES_START' else state.params.CYCLES[1])
    set_textbox_value(state, name, val_to_set)

    if name == 'FIG_SIZE_PX':
        if state.fig_plot:
            dpi = state.fig_plot.get_dpi()
            size_in = state.params.FIG_SIZE_PX / dpi
            state.fig_plot.set_size_inches(size_in, size_in, forward=True)

    update_plot(state)
    save_parameters(state.params)

def update_from_textbox(name, text, state: UIState):
    if state.suppress_callbacks: return
    try:
        value = float(text)
        slider = state.sliders[name]
        value = max(slider.valmin, min(slider.valmax, value))

        if name == 'CYCLES_START': state.params.CYCLES[0] = value
        elif name == 'CYCLES_END': state.params.CYCLES[1] = value
        else: setattr(state.params, name, value)

        slider.set_val(value)
        if name == 'FIG_SIZE_PX':
            if state.fig_plot:
                dpi = state.fig_plot.get_dpi()
                size_in = state.params.FIG_SIZE_PX / dpi
                state.fig_plot.set_size_inches(size_in, size_in, forward=True)
        update_plot(state)
        save_parameters(state.params)
    except ValueError:
        val_to_revert = getattr(state.params, name) if name not in ['CYCLES_START', 'CYCLES_END'] else (state.params.CYCLES[0] if name == 'CYCLES_START' else state.params.CYCLES[1])
        set_textbox_value(state, name, val_to_revert)

def set_textbox_value(state: UIState, name, value):
    tb = state.text_boxes[name]
    if name in ['A', 'B', 'N_SAMPLES', 'ROTATION_ANGLE', 'FIG_SIZE_PX']: tb.set_val(str(int(value)))
    elif name in ['CYCLES_START', 'CYCLES_END', 'MIN_LINEWIDTH', 'MAX_LINEWIDTH', 'LINEWIDTH_EXPONENT', 'WEIGHT_SIN_FREQ', 'WEIGHT_COS_FREQ']: tb.set_val(f"{value:.2f}")
    elif name == 'DELTA': tb.set_val(f"{value:.4f}")
    else: tb.set_val(f"{value:.3f}")

def apply_params_to_ui(state: UIState, new_params: LissajousParams):
    state.suppress_callbacks = True
    state.params = new_params
    for name, slider in state.sliders.items():
        if name == 'CYCLES_START': slider.set_val(new_params.CYCLES[0])
        elif name == 'CYCLES_END': slider.set_val(new_params.CYCLES[1])
        elif hasattr(new_params, name): slider.set_val(getattr(new_params, name))

    for name in state.text_boxes:
        val = getattr(new_params, name) if name not in ['CYCLES_START', 'CYCLES_END'] else (new_params.CYCLES[0] if name == 'CYCLES_START' else new_params.CYCLES[1])
        set_textbox_value(state, name, val)

    if state.reverse_radio: state.reverse_radio.set_active(1 if new_params.DRAW_REVERSE else 0)
    if state.color_filter_radio: state.color_filter_radio.set_active(filter_value_to_index.get(new_params.COLOR_FILTER.lower(), 0))
    if state.enable_labels_radio: state.enable_labels_radio.set_active(1 if new_params.ENABLE_LABELS else 0)
    state.suppress_callbacks = False
    update_plot(state)

# ============================================================================
# UI CREATION
# ============================================================================

def create_ui(state: UIState):
    params = state.params
    dpi = 300
    fig_size_px = params.FIG_SIZE_PX
    state.fig_plot = plt.figure("Lissajous Curve", figsize=(fig_size_px / dpi, fig_size_px / dpi), dpi=dpi)
    state.ax = state.fig_plot.add_subplot(111)
    bg_color = get_bg_color(params)
    state.fig_plot.patch.set_facecolor(bg_color)
    state.ax.set_facecolor(bg_color)

    update_plot(state)
    state.fig_plot.canvas.mpl_connect('motion_notify_event', lambda e: on_hover(e, state))

    state.fig_controls = plt.figure("Controls", figsize=(10, 20))
    state.control_panel = state.fig_controls.add_subplot(111)
    state.control_panel.axis('off')

    # Radios
    rax = plt.axes((0.05, 0.95, 0.15, 0.03), figure=state.fig_controls)
    state.reverse_radio = RadioButtons(rax, ('Forward', 'Reverse'))
    state.reverse_radio.set_active(1 if params.DRAW_REVERSE else 0)
    def on_reverse_clicked(L):
        if not state.suppress_callbacks:
            params.DRAW_REVERSE = (L == 'Reverse')
            update_plot(state)
    save_parameters(params)
    state.reverse_radio.on_clicked(on_reverse_clicked)

    cfax = plt.axes((0.05, 0.90, 0.18, 0.04), figure=state.fig_controls)
    state.color_filter_radio = RadioButtons(cfax, [label for label, _ in color_filter_options])
    state.color_filter_radio.set_active(filter_value_to_index.get(params.COLOR_FILTER.lower(), 0))
    def on_filter_clicked(L):
        if not state.suppress_callbacks:
            params.COLOR_FILTER = filter_label_to_value.get(L, 'none')
            update_plot(state)
    save_parameters(params)
    state.color_filter_radio.on_clicked(on_filter_clicked)

    elax = plt.axes((0.05, 0.85, 0.15, 0.03), figure=state.fig_controls)
    state.enable_labels_radio = RadioButtons(elax, ('Labels Off', 'Labels On'))
    state.enable_labels_radio.set_active(1 if params.ENABLE_LABELS else 0)
    def on_labels_clicked(L):
        if not state.suppress_callbacks:
            params.ENABLE_LABELS = (L == 'Labels On')
            update_plot(state)
    save_parameters(params)
    state.enable_labels_radio.on_clicked(on_labels_clicked)

    # Sliders and Textboxes
    row_count = [0.0]
    top_start = 0.98
    spacing = 0.025

    def add_row(name, label, vmin, vmax, vinit, fmt='%.2f', tfmt='%.3f'):
        y = top_start - row_count[0] * spacing
        s_ax = plt.axes([0.25, y, 0.35, 0.015], figure=state.fig_controls)
        slider = Slider(s_ax, label, vmin, vmax, valinit=vinit, valfmt=fmt)
        state.sliders[name] = slider

        t_ax = plt.axes([0.62, y, 0.12, 0.02], figure=state.fig_controls)
        t_init = str(int(vinit)) if tfmt == '%.0f' else (tfmt % vinit)
        textbox = TextBox(t_ax, '', initial=t_init)
        state.text_boxes[name] = textbox

        slider.on_changed(lambda v: update_from_slider(name, v, state))
        textbox.on_submit(lambda t: update_from_textbox(name, t, state))
        row_count[0] += 1

    state.control_panel.text(0.5, top_start, 'LISSAJOUS CURVE', ha='center', fontsize=11, fontweight='bold', transform=state.control_panel.transAxes)
    row_count[0] += 1.5
    add_row('A', 'A (freq x)', 1, 10, params.A, '%.0f', '%.1f')
    add_row('B', 'B (freq y)', 1, 10, params.B, '%.0f', '%.1f')
    add_row('DELTA', 'Delta (phase)', 0, 2*np.pi, params.DELTA, '%.2f', '%.4f')
    add_row('CYCLES_START', 'Cycles start', -0.1, 1.1, params.CYCLES[0], '%.2f', '%.3f')
    add_row('CYCLES_END', 'Cycles end', -0.1, 1.1, params.CYCLES[1], '%.2f', '%.3f')

    row_count[0] += 0.5
    state.control_panel.text(0.5, top_start - row_count[0] * spacing, 'SAMPLING & ROTATION', ha='center', fontsize=11, fontweight='bold', transform=state.control_panel.transAxes)
    row_count[0] += 1.5
    add_row('N_SAMPLES', 'Samples', 1000, 10000, params.N_SAMPLES, '%.0f', '%.0f')
    add_row('ROTATION_ANGLE', 'Rotation (°)', -180, 180, params.ROTATION_ANGLE, '%.0f', '%.1f')

    row_count[0] += 0.5
    state.control_panel.text(0.5, top_start - row_count[0] * spacing, 'LINE WIDTH', ha='center', fontsize=11, fontweight='bold', transform=state.control_panel.transAxes)
    row_count[0] += 1.5
    add_row('MIN_LINEWIDTH', 'Min width', 1, 20, params.MIN_LINEWIDTH, '%.1f', '%.2f')
    add_row('MAX_LINEWIDTH', 'Max width', 10, 50, params.MAX_LINEWIDTH, '%.1f', '%.2f')
    add_row('LINEWIDTH_EXPONENT', 'Exponent', 1, 8, params.LINEWIDTH_EXPONENT, '%.1f', '%.2f')

    row_count[0] += 0.5
    state.control_panel.text(0.5, top_start - row_count[0] * spacing, 'WEIGHT PARAMETERS', ha='center', fontsize=11, fontweight='bold', transform=state.control_panel.transAxes)
    row_count[0] += 1.5
    add_row('WEIGHT_BASE_OFFSET', 'Base offset', 0, 1, params.WEIGHT_BASE_OFFSET)
    add_row('WEIGHT_AMPLITUDE', 'Amplitude', 0, 1, params.WEIGHT_AMPLITUDE)
    add_row('WEIGHT_SIN_FREQ', 'Sin frequency', 0, 10, params.WEIGHT_SIN_FREQ, '%.1f', '%.2f')
    add_row('WEIGHT_SIN_PHASE', 'Sin phase', -np.pi, np.pi, params.WEIGHT_SIN_PHASE)
    add_row('WEIGHT_COS_FREQ', 'Cos frequency', 0, 10, params.WEIGHT_COS_FREQ, '%.1f', '%.2f')
    add_row('WEIGHT_COS_PHASE', 'Cos phase', -np.pi, np.pi, params.WEIGHT_COS_PHASE)
    add_row('WEIGHT_X_BLEND_MIN', 'X blend min', 0, 1, params.WEIGHT_X_BLEND_MIN)
    add_row('WEIGHT_X_BLEND_MAX', 'X blend max', 0, 1, params.WEIGHT_X_BLEND_MAX)

    row_count[0] += 0.5
    state.control_panel.text(0.5, top_start - row_count[0] * spacing, 'DISPLAY', ha='center', fontsize=11, fontweight='bold', transform=state.control_panel.transAxes)
    row_count[0] += 1.5
    add_row('AXIS_LIMIT', 'Axis limit', 0.5, 2.0, params.AXIS_LIMIT)
    add_row('FIG_SIZE_PX', 'Size (px)', 200, 2000, params.FIG_SIZE_PX, '%.0f', '%.0f')

    row_count[0] += 0.5
    state.control_panel.text(0.5, top_start - row_count[0] * spacing, 'ANIMATION', ha='center', fontsize=11, fontweight='bold', transform=state.control_panel.transAxes)
    row_count[0] += 1.5
    add_row('ANIMATION_SPEED', 'Speed', 0.1, 5.0, params.ANIMATION_SPEED, '%.2f', '%.2f')
    add_row('ANIMATION_FRAMES', 'Frames', 10, 200, params.ANIMATION_FRAMES, '%.0f', '%.0f')
    add_row('WAVE_WIDTH', 'Wave width', 0.05, 0.5, params.WAVE_WIDTH, '%.2f', '%.3f')
    add_row('WAVE_BRIGHTNESS', 'Wave brightness', 1.0, 3.0, params.WAVE_BRIGHTNESS, '%.2f', '%.2f')

    row_count[0] += 1.5
    e_ax = plt.axes((0.25, top_start - row_count[0] * spacing - 0.02, 0.5, 0.04), figure=state.fig_controls)
    state.export_button = Button(e_ax, 'Export Animation to GIF', color='lightblue', hovercolor='lightcyan')
    state.export_button.on_clicked(lambda e: export_animation_to_gif(params))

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
        except FileNotFoundError: mtime = None
        if mtime and (last_mtime is None or mtime > last_mtime):
            state.params_reload_queue.put(load_parameters(PARAMS_FILE))
            last_mtime = mtime

def poll_params_queue(state: UIState):
    latest = None
    try:
        while True: latest = state.params_reload_queue.get_nowait()
    except queue.Empty: pass
    if latest: apply_params_to_ui(state, latest)
    return True

# ============================================================================
# MAIN ENTRY POINT
# ============================================================================

def main():
    params = load_parameters()
    state = UIState(params)

    create_ui(state)

    # Start watcher
    watcher = threading.Thread(target=watch_params_file, args=(state,), daemon=True)
    watcher.start()

    # Timer-based queue polling
    if state.fig_plot:
        timer = state.fig_plot.canvas.new_timer(interval=WATCH_INTERVAL_MS)
        timer.add_callback(poll_params_queue, state)
        timer.start()

        state.fig_plot.canvas.mpl_connect('close_event', lambda e: state.params_watcher_stop.set())

    if state.fig_controls:
        state.fig_controls.show()
    if state.fig_plot:
        state.fig_plot.show()
    plt.show()

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
            print("Exiting...")
            plt.close("all")
