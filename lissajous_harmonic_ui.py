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
from typing import Dict, List, Tuple

# ============================================================================
# DEFAULT PARAMETERS
# ============================================================================

default_params = {
    'A': 2,
    'B': 3,
    'DELTA': np.pi / 4,
    'CYCLES': [0.0, 1.1],
    'N_SAMPLES': 6000,
    'SAMPLE_MULTIPLIER': 2.0,
    'CLIP_START': 0.0,
    'CLIP_END': 1.0,
    'ROTATION_ANGLE': -90,
    'COLORMAP': 'winter',
    'COLOR_FILTER': 'none',  # Post-processing filter for colors
    'DRAW_REVERSE': False,
    'CRAYONS': {},  # Named color references usable inside CUSTOM_COLORS
    'CUSTOM_COLORS': None,  # If set, use custom colors; otherwise use COLORMAP
    'FIG_SIZE_PX': 800,  # Square figure size in pixels
    'MIN_LINEWIDTH': 4,
    'MAX_LINEWIDTH': 30,
    'LINEWIDTH_EXPONENT': 4,
    'WEIGHT_BASE_OFFSET': 0.55,
    'WEIGHT_AMPLITUDE': 0.45,
    'WEIGHT_SIN_FREQ': 5,
    'WEIGHT_SIN_PHASE': 0.2,
    'WEIGHT_COS_FREQ': 2,
    'WEIGHT_COS_PHASE': -0.7,
    'WEIGHT_X_BLEND_MIN': 0.3,
    'WEIGHT_X_BLEND_MAX': 0.7,
    'AXIS_LIMIT': 1.1,
    # Optional per-point z-order definition (list of {'position': float, 'z': float})
    'Z_ORDER_SEGMENTS': None,
    # Animation parameters
    'ANIMATION_SPEED': 1.0,  # Speed multiplier (1.0 = normal speed)
    'ANIMATION_FRAMES': 60,  # Number of frames in animation
    'WAVE_WIDTH': 0.15,  # Width of the brightness wave (0-1, fraction of curve)
    'WAVE_BRIGHTNESS': 1.5,  # Brightness multiplier at wave peak
    'GLOBAL_ALPHA': 1.0,  # Global alpha multiplier for all colors (0-1)
    'ENABLE_LABELS': False,  # Enable hover labels showing point information
    # Output generation settings
    'ICON_SIZES_PX': [16, 32, 64, 96, 128, 256, 512],
    'FAVICON_SIZES_PX': [16, 32, 48],
    'OUTPUT_BACKGROUNDS': {
        'light': '#ffffff',
        'dark': '#2D2C2B',
        'transparent': None,
        'white_on_black': '#000000',
        'black_on_white': '#ffffff',
    },
}

# Available colormaps
colormaps = ['winter', 'viridis', 'plasma', 'inferno', 'magma', 'coolwarm', 
             'rainbow', 'turbo', 'jet', 'hot', 'cool', 'spring', 'summer', 'autumn']

# Available color filters (label, value)
color_filter_options = [
    ('None', 'none'),
    ('Grayscale', 'grayscale'),
    ('Deuteranopia', 'deuteranopia'),
    ('Protanopia', 'protanopia'),
    ('Tritanopia', 'tritanopia'),
]
filter_label_to_value = {label: value for label, value in color_filter_options}
filter_value_to_index = {value: idx for idx, (_, value) in enumerate(color_filter_options)}

# Parameter file path
PARAMS_FILE = 'params.json'
WATCH_INTERVAL_SEC = 1.0
WATCH_INTERVAL_MS = int(WATCH_INTERVAL_SEC * 1000)
suppress_callbacks = False
params_watcher_stop = threading.Event()
params_reload_queue: queue.Queue[dict] = queue.Queue()
# Output render settings
OUTPUT_DIR = 'renders'
OUTPUT_BASENAME = 'lissajous'
# Background color helper function (uses dark background from OUTPUT_BACKGROUNDS)
def get_bg_color(params=None):
    """Get background color from params OUTPUT_BACKGROUNDS or return default dark."""
    if params is not None:
        output_bg = params.get('OUTPUT_BACKGROUNDS', default_params['OUTPUT_BACKGROUNDS'])
        return output_bg.get('dark', '#2D2C2B')
    return default_params['OUTPUT_BACKGROUNDS'].get('dark', '#2D2C2B')

def resolve_background_color(bg_spec, params=None):
    """Resolve background color specification to actual color or None for transparent.
    
    Args:
        bg_spec: Background specification - can be:
            - Hex color string (e.g., '#000000')
            - 'transparent' - returns None
            - None - returns None (for transparent)
        params: Optional parameter dictionary (not currently used, kept for compatibility)
    
    Returns:
        Hex color string or None for transparent
    """
    if bg_spec is None or bg_spec == 'transparent':
        return None
    else:
        # Assume it's a hex color string
        return bg_spec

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

def deep_copy_color_stops(stops):
    """Deep copy color stops and convert colors to hex strings."""
    if stops is None:
        return None
    result = []
    for s in stops:
        # Position
        try:
            pos = float(s.get('position', 0.0))
        except (TypeError, ValueError):
            pos = 0.0
        pos = max(0.0, min(1.0, pos))

        # Color
        color = s.get('color', '#0000ff')
        # Convert legacy RGB arrays to hex
        if isinstance(color, list):
            color = rgb_to_hex(color)
        # Ensure it's a string (hex format)
        elif not isinstance(color, str):
            color = '#0000ff'  # Default to blue
        # Optional alpha support (clamped 0-1)
        try:
            alpha = float(s.get('alpha', 1.0))
        except (TypeError, ValueError):
            alpha = 1.0
        alpha = max(0.0, min(1.0, alpha))

        result.append({'position': pos, 'color': color, 'alpha': alpha})
    return result


def deep_copy_z_segments(z_segments):
    """Deep copy z-order segments while enforcing numeric fields."""
    if z_segments is None:
        return None
    result = []
    for seg in z_segments:
        try:
            pos = float(seg.get('position', 0.0))
        except (TypeError, ValueError):
            pos = 0.0
        try:
            z_val = float(seg.get('z', 0.0))
        except (TypeError, ValueError):
            z_val = 0.0
        # Clamp position into [0, 1] to avoid surprises
        pos = max(0.0, min(1.0, pos))
        result.append({'position': pos, 'z': z_val})
    return result

# ============================================================================
# PARAMETER PERSISTENCE
# ============================================================================

def normalize_cycles(params):
    """Ensure cycles are stored as [start, end] list and provide helpers."""
    cycles_value = params.get('CYCLES', default_params['CYCLES'])
    if isinstance(cycles_value, (int, float, np.integer, np.floating)):
        start_cycle, end_cycle = 0.0, float(cycles_value)
    elif isinstance(cycles_value, (list, tuple)) and len(cycles_value) >= 2:
        start_cycle, end_cycle = float(cycles_value[0]), float(cycles_value[1])
    else:
        start_cycle, end_cycle = default_params['CYCLES']
    params['CYCLES'] = [start_cycle, end_cycle]
    # Helper entries for UI controls (not persisted)
    params['CYCLES_START'] = start_cycle
    params['CYCLES_END'] = end_cycle
    return params

def save_parameters(params, filename=PARAMS_FILE):
    """Save parameters to a JSON file."""
    # Keep CYCLES normalized and avoid persisting helper keys
    normalize_cycles(params)
    # Convert numpy types to native Python types for JSON serialization
    params_to_save = {}
    for key, value in params.items():
        if key in ['CYCLES_START', 'CYCLES_END']:
            continue
        if isinstance(value, (np.integer, np.floating)):
            params_to_save[key] = float(value)
        elif isinstance(value, np.ndarray):
            params_to_save[key] = value.tolist()
        elif key == 'CUSTOM_COLORS' and value is not None:
            params_to_save[key] = deep_copy_color_stops(value)
        elif key == 'Z_ORDER_SEGMENTS' and value is not None:
            params_to_save[key] = deep_copy_z_segments(value)
        else:
            params_to_save[key] = value
    
    try:
        with open(filename, 'w') as f:
            json.dump(params_to_save, f, indent=2)
    except Exception as e:
        print(f"Error saving parameters: {e}")

def load_parameters(filename=PARAMS_FILE):
    """Load parameters from a JSON file, or return defaults if file doesn't exist."""
    if not os.path.exists(filename):
        print(f"Parameter file '{filename}' not found. Using default parameters.")
        return normalize_cycles(default_params.copy())
    
    try:
        with open(filename, 'r') as f:
            loaded_params = json.load(f)
        # Merge with defaults to ensure all keys exist
        params = default_params.copy()
        params.update(loaded_params)
        # Convert legacy RGB arrays to hex strings if CUSTOM_COLORS exists
        if 'CUSTOM_COLORS' in params and params['CUSTOM_COLORS'] is not None:
            params['CUSTOM_COLORS'] = deep_copy_color_stops(params['CUSTOM_COLORS'])
        # Normalize z-order segments if provided
        if 'Z_ORDER_SEGMENTS' in params and params['Z_ORDER_SEGMENTS'] is not None:
            params['Z_ORDER_SEGMENTS'] = deep_copy_z_segments(params['Z_ORDER_SEGMENTS'])
        normalize_cycles(params)
        print(f"Loaded parameters from '{filename}'")
        return params
    except Exception as e:
        print(f"Error loading parameters from '{filename}': {e}, using defaults")
        return normalize_cycles(default_params.copy())

# ============================================================================
# CUSTOM COLORMAP CREATION
# ============================================================================

def create_custom_colormap(color_stops, crayons=None, cyclical=True):
    """
    Create a custom colormap from color stops.
    
    Args:
        color_stops: List of dicts with 'position' (0-1), 'color' (hex string),
                     and optional 'alpha' (0-1)
        crayons: Optional dict of named colors for CRAYONS.* references
        cyclical: If True, ensure start and end colors match
    
    Returns:
        LinearSegmentedColormap
    """
    crayons = crayons or {}

    # Resolve CRAYONS references and legacy RGB arrays without mutating inputs
    resolved_stops = []
    for stop in color_stops:
        color_value = resolve_color_reference(stop['color'], crayons)
        if isinstance(color_value, list):
            color_value = rgb_to_hex(color_value)
        alpha_val = stop.get('alpha', 1.0)
        try:
            alpha_val = float(alpha_val)
        except (TypeError, ValueError):
            alpha_val = 1.0
        alpha_val = max(0.0, min(1.0, alpha_val))
        resolved_stops.append({'position': stop['position'], 'color': color_value, 'alpha': alpha_val})

    # Sort by position
    sorted_stops = sorted(resolved_stops, key=lambda x: x['position'])
    
    # Ensure cyclical: keep user's last stop and append a small buffer
    # plus a closing stop that returns to the first color.
    if cyclical and len(sorted_stops) > 0:
        last_stop = sorted_stops[-1]
        # Add a tiny buffer after the last custom stop so it is preserved
        if last_stop['position'] < 0.999999:
            buffer_pos = min(0.999999, last_stop['position'] + 1e-6)
            sorted_stops.append({
                'position': buffer_pos,
                'color': last_stop['color'],
                'alpha': last_stop['alpha'],
            })
        # Append the wraparound stop using the first color
        sorted_stops.append({
            'position': 1.0,
            'color': sorted_stops[0]['color'],
            'alpha': sorted_stops[0].get('alpha', 1.0),
        })
    
    # Create colormap - convert hex to RGB
    cdict: Dict[str, List[Tuple[float, float, float]]] = {'red': [], 'green': [], 'blue': [], 'alpha': []}
    for stop in sorted_stops:
        pos, color = stop['position'], stop['color']
        alpha_val = max(0.0, min(1.0, stop.get('alpha', 1.0)))
        # Handle both hex strings and legacy RGB arrays
        if isinstance(color, str):
            try:
                rgb = hex_to_rgb(color)
            except ValueError:
                rgb = hex_to_rgb('#0000ff')
        else:
            # Legacy format - convert RGB [0-1] array
            rgb = color if len(color) >= 3 else [0, 0, 1]
        r, g, b = rgb[0], rgb[1], rgb[2]
        cdict['red'].append((pos, r, r))
        cdict['green'].append((pos, g, g))
        cdict['blue'].append((pos, b, b))
        cdict['alpha'].append((pos, alpha_val, alpha_val))
    
    return LinearSegmentedColormap('custom', cdict)

# ============================================================================
# COLOR FILTERS
# ============================================================================

COLOR_FILTER_MATRICES = {
    # Matrices approximate common color-vision deficiencies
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

def apply_color_filter_to_cmap(cmap, filter_name):
    """
    Return a colormap with a color-vision filter applied.
    
    Args:
        cmap: Matplotlib colormap instance
        filter_name: One of the values from color_filter_options
    """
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


def calculate_max_x_position(params):
    """
    Calculate the normalized position [0, 1] where x is maximum on the curve.
    
    Args:
        params: Parameter dictionary
    
    Returns:
        float: Normalized position where x is maximum, or None if calculation fails
    """
    try:
        # Generate uniform time array
        cycles_value = params.get('CYCLES', default_params['CYCLES'])
        if isinstance(cycles_value, (list, tuple)) and len(cycles_value) >= 2:
            start_cycle, end_cycle = cycles_value[0], cycles_value[1]
        else:
            start_cycle, end_cycle = 0.0, float(cycles_value)
        
        # Use high resolution for accurate max finding
        n_samples = 10000
        t = np.linspace(start_cycle * 2*np.pi, end_cycle * 2*np.pi, n_samples)
        if params.get('DRAW_REVERSE'):
            t = t[::-1]
        
        # Generate Lissajous curve
        x = np.sin(params['A'] * t + params['DELTA'])
        y = np.sin(params['B'] * t)
        
        # Apply rotation
        if params['ROTATION_ANGLE'] != 0:
            angle_rad = np.deg2rad(params['ROTATION_ANGLE'])
            cos_a = np.cos(angle_rad)
            sin_a = np.sin(angle_rad)
            x_rotated = x * cos_a - y * sin_a
            y_rotated = x * sin_a + y * cos_a
            x, y = x_rotated, y_rotated
        
        # Normalized position based on time (uniform in parameter space)
        normalized_position = np.linspace(0, 1, n_samples)
        
        # Clip points to normalized position [CLIP_START, CLIP_END]
        clip_start = params.get('CLIP_START', default_params['CLIP_START'])
        clip_end = params.get('CLIP_END', default_params['CLIP_END'])
        clip_mask = (normalized_position >= clip_start) & (normalized_position <= clip_end)
        x_clipped = x[clip_mask]
        position_clipped = normalized_position[clip_mask]
        
        # Find index where x is maximum
        max_idx = np.argmax(x_clipped)
        max_x_position = position_clipped[max_idx]
        
        return float(max_x_position)
    except Exception as e:
        print(f"Error calculating max x position: {e}")
        return None

def build_point_zorders(num_points, z_segments, params=None):
    """
    Build per-point z-order array using smooth cubic interpolation between control points.
    
    Args:
        num_points: Number of points in the curve
        z_segments: List of dicts with 'position' (0-1) and 'z'
        params: Optional parameter dictionary for calculating max x position
    
    Returns:
        ndarray of z-order values (length num_points) or None if unused.
    """
    if not z_segments:
        return None
    # Prepare sorted, clamped segments
    cleaned = deep_copy_z_segments(z_segments)
    cleaned = sorted(cleaned, key=lambda s: s['position'])
    if not cleaned:
        return None
    
    # If params provided and there's a segment near 0.261, try to calculate exact max x position
    if params is not None:
        max_x_pos = calculate_max_x_position(params)
        if max_x_pos is not None:
            # Find segment closest to 0.261 and update it to exact max x position
            for seg in cleaned:
                if abs(seg['position'] - 0.261) < 0.01:  # Within 1% of 0.261
                    old_pos = seg['position']
                    seg['position'] = max_x_pos
                    print(f"Updated z-order position from {old_pos:.6f} to calculated max x position {max_x_pos:.6f}")
                    # Re-sort after updating position
                    cleaned = sorted(cleaned, key=lambda s: s['position'])
                    break
    
    # Ensure coverage of [0, 1]
    if cleaned[0]['position'] > 0.0:
        cleaned.insert(0, {'position': 0.0, 'z': cleaned[0]['z']})
    if cleaned[-1]['position'] < 1.0:
        cleaned.append({'position': 1.0, 'z': cleaned[-1]['z']})
    
    # Final sort to ensure monotonicity
    cleaned = sorted(cleaned, key=lambda s: s['position'])
    positions = np.array([s['position'] for s in cleaned])
    z_values = np.array([s['z'] for s in cleaned])
    point_positions = np.linspace(0.0, 1.0, num_points, endpoint=True)
    
    # Use cubic interpolation for smoother z-order transitions
    positions_sorted = positions
    z_values_sorted = z_values
    
    # Use cubic interpolation for smooth transitions
    if len(positions_sorted) >= 4:
        # Cubic interpolation requires at least 4 points
        interp_func = interp1d(positions_sorted, z_values_sorted, kind='cubic', 
                              bounds_error=False, fill_value='extrapolate')
        z_orders = interp_func(point_positions)
    elif len(positions_sorted) >= 2:
        # Fall back to quadratic if we have 3 points, linear if 2
        kind = 'quadratic' if len(positions_sorted) >= 3 else 'linear'
        interp_func = interp1d(positions_sorted, z_values_sorted, kind=kind, 
                              bounds_error=False, fill_value='extrapolate')
        z_orders = interp_func(point_positions)
    else:
        # Fall back to simple linear interpolation
        z_orders = np.interp(point_positions, positions_sorted, z_values_sorted)
    
    return z_orders

# ============================================================================
# ARC-LENGTH PARAMETERIZATION
# ============================================================================

def arc_length_parameterize(x_high, y_high, t_high, target_n_samples):
    """
    Resample curve to have evenly spaced points along arc length.
    
    Args:
        x_high: High-resolution x coordinates
        y_high: High-resolution y coordinates
        t_high: High-resolution time values (for weight calculations)
        target_n_samples: Number of evenly-spaced samples to produce
    
    Returns:
        Tuple of (x_even, y_even, t_even) with evenly spaced arc-length samples
    """
    # Compute cumulative arc length
    dx = np.diff(x_high)
    dy = np.diff(y_high)
    segment_lengths = np.sqrt(dx**2 + dy**2)
    cumulative_length = np.concatenate([[0], np.cumsum(segment_lengths)])
    total_length = cumulative_length[-1]
    
    # Handle edge case where curve has zero length
    if total_length == 0 or target_n_samples <= 1:
        return x_high[:target_n_samples], y_high[:target_n_samples], t_high[:target_n_samples]
    
    # Create evenly spaced arc length positions
    even_arc_lengths = np.linspace(0, total_length, target_n_samples)
    
    # Interpolate x, y, and t at these evenly spaced arc length positions
    # Use cumulative_length as the independent variable
    x_even = np.interp(even_arc_lengths, cumulative_length, x_high)
    y_even = np.interp(even_arc_lengths, cumulative_length, y_high)
    t_even = np.interp(even_arc_lengths, cumulative_length, t_high)
    
    return x_even, y_even, t_even

# ============================================================================
# PLOT UPDATE FUNCTION
# ============================================================================

def update_plot(params, wave_position=None):
    """Generate and update the Lissajous curve plot with given parameters.
    
    Args:
        params: Parameter dictionary
        wave_position: Optional position along curve [0, 1] for wave brightness effect
    """
    # Clear the axis
    ax.clear()
    ax.set_facecolor(get_bg_color(params))
        
    # Generate uniform time array
    cycles_value = params.get('CYCLES', default_params['CYCLES'])
    if isinstance(cycles_value, (list, tuple)) and len(cycles_value) >= 2:
        start_cycle, end_cycle = cycles_value[0], cycles_value[1]
    else:
        start_cycle, end_cycle = 0.0, float(cycles_value)
    
    # Use N_SAMPLES directly for number of points
    n_samples = int(params['N_SAMPLES'])
    
    # Generate uniform time array
    t = np.linspace(start_cycle * 2*np.pi, end_cycle * 2*np.pi, n_samples)
    if params.get('DRAW_REVERSE'):
        t = t[::-1]
    
    # Generate Lissajous curve
    x = np.sin(params['A'] * t + params['DELTA'])
    y = np.sin(params['B'] * t)
    
    # Apply rotation
    if params['ROTATION_ANGLE'] != 0:
        angle_rad = np.deg2rad(params['ROTATION_ANGLE'])
        cos_a = np.cos(angle_rad)
        sin_a = np.sin(angle_rad)
        x_rotated = x * cos_a - y * sin_a
        y_rotated = x * sin_a + y * cos_a
        x, y = x_rotated, y_rotated
    
    # Normalized position based on time (uniform in parameter space)
    normalized_position = np.linspace(0, 1, n_samples)
    
    # Clip points to normalized position [CLIP_START, CLIP_END]
    clip_start = params.get('CLIP_START', default_params['CLIP_START'])
    clip_end = params.get('CLIP_END', default_params['CLIP_END'])
    clip_mask = (normalized_position >= clip_start) & (normalized_position <= clip_end)
    x_clipped = x[clip_mask]
    y_clipped = y[clip_mask]
    t_clipped = t[clip_mask]
    position_clipped = normalized_position[clip_mask]
    
    # Get colormap (custom or built-in)
    if params.get('CUSTOM_COLORS') and len(params.get('CUSTOM_COLORS', [])) >= 2:
        cmap = create_custom_colormap(
            params['CUSTOM_COLORS'],
            params.get('CRAYONS', {}),
            cyclical=True
        )
    else:
        cmap = plt.get_cmap(params['COLORMAP'])
    
    # Apply optional post-processing color filter
    cmap = apply_color_filter_to_cmap(cmap, params.get('COLOR_FILTER', 'none'))
    
    # Color progression (by normalized position) - clipped to [0, 1]
    c = position_clipped
    
    # Apply wave brightness effect if wave_position is provided
    wave_brightness_mult = None
    if wave_position is not None:
        wave_width = params.get('WAVE_WIDTH', default_params['WAVE_WIDTH'])
        wave_brightness = params.get('WAVE_BRIGHTNESS', default_params['WAVE_BRIGHTNESS'])
        
        # Calculate distance from each point to wave position
        # Use normalized position along curve [0, 1] (already computed as c)
        distances = np.abs(c - wave_position)
        
        # Handle wraparound for cyclical curves
        distances = np.minimum(distances, 1.0 - distances)
        
        # Create Gaussian-like brightness curve
        # Normalize distance by wave width
        normalized_dist = distances / wave_width
        # Gaussian falloff: exp(-0.5 * (x/sigma)^2), where sigma controls width
        wave_brightness_mult = 1.0 + (wave_brightness - 1.0) * np.exp(-0.5 * (normalized_dist / 0.3) ** 2)
    
    color_norm = Normalize(vmin=0.0, vmax=1.0)
    
    # Stroke weight calculation for points
    w_base = (params['WEIGHT_BASE_OFFSET'] + 
              params['WEIGHT_AMPLITUDE'] * np.sin(params['WEIGHT_SIN_FREQ'] * t_clipped + params['WEIGHT_SIN_PHASE']) * 
              np.cos(params['WEIGHT_COS_FREQ'] * t_clipped + params['WEIGHT_COS_PHASE']))
    
    # Normalize x to [0, 1] and blend with base weight
    x_weight = (x_clipped + 1) / 2  # maps [-1, 1] to [0, 1]
    w_raw = w_base * (params['WEIGHT_X_BLEND_MIN'] + 
                      (params['WEIGHT_X_BLEND_MAX'] - params['WEIGHT_X_BLEND_MIN']) * x_weight)
    w_norm = (w_raw - w_raw.min()) / (w_raw.max() - w_raw.min())
    # Map normalized weight directly to marker sizes using MIN_LINEWIDTH and MAX_LINEWIDTH
    # Scatter plot uses sizes in points^2, so we map MIN_LINEWIDTH^2 to MAX_LINEWIDTH^2
    min_marker_size = params['MIN_LINEWIDTH'] ** 2
    max_marker_size = params['MAX_LINEWIDTH'] ** 2
    marker_sizes = (min_marker_size + 
                    (w_norm**params['LINEWIDTH_EXPONENT']) * 
                    (max_marker_size - min_marker_size))
    
    # Optional per-point z-order layering
    z_orders = build_point_zorders(len(x_clipped), params.get('Z_ORDER_SEGMENTS'), params)
    
    # Get global alpha multiplier
    global_alpha = params.get('GLOBAL_ALPHA', default_params['GLOBAL_ALPHA'])
    global_alpha = max(0.0, min(1.0, float(global_alpha)))
    
    # If wave brightness is applied, we need to use colors directly instead of colormap
    if wave_brightness_mult is not None:
        # Get base colors from colormap
        base_colors = cmap(c)
        # Apply brightness modulation
        brightened_colors = base_colors.copy()
        brightened_colors[:, :3] = np.clip(base_colors[:, :3] * wave_brightness_mult[:, np.newaxis], 0, 1)
        # Apply global alpha
        brightened_colors[:, 3] = brightened_colors[:, 3] * global_alpha
        final_colors = brightened_colors
    else:
        # Standard colormap-based rendering
        # Get colors from colormap and apply global alpha
        base_colors = cmap(c)
        if global_alpha < 1.0:
            base_colors = base_colors.copy()
            base_colors[:, 3] = base_colors[:, 3] * global_alpha
        final_colors = base_colors
    
    # Store point data for hover labels (if enabled)
    global point_data
    if params.get('ENABLE_LABELS', False):
        point_data['x'] = x_clipped.copy()
        point_data['y'] = y_clipped.copy()
        point_data['colors'] = final_colors.copy()
        if z_orders is not None:
            point_data['z_orders'] = z_orders.copy()
        else:
            point_data['z_orders'] = np.zeros(len(x_clipped))
        point_data['positions'] = position_clipped.copy()
    else:
        point_data['x'] = None
        point_data['y'] = None
        point_data['colors'] = None
        point_data['z_orders'] = None
        point_data['positions'] = None
    
    # Map properties directly to each point
    if z_orders is None:
        # All points have same z-order, draw in one call
        colors_list = [tuple(row) for row in final_colors]
        ax.scatter(x_clipped, y_clipped, c=colors_list, s=marker_sizes, 
                  edgecolors='none', antialiased=True)
    else:
        # Draw each point individually with its own z-order
        # Sort by z-order to ensure proper layering
        sort_indices = np.argsort(z_orders)
        for idx in sort_indices:
            ax.scatter(x_clipped[idx], y_clipped[idx], 
                      c=[tuple(final_colors[idx])], 
                      s=[marker_sizes[idx]], 
                      edgecolors='none', antialiased=True, 
                      zorder=z_orders[idx])
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(-params['AXIS_LIMIT'], params['AXIS_LIMIT'])
    ax.set_ylim(-params['AXIS_LIMIT'], params['AXIS_LIMIT'])
    ax.axis("off")
    
    # Set figure size
    ax.figure.set_size_inches(4, 4)

    # Update the plot figure specifically
    ax.figure.canvas.draw_idle()
    # Regenerate all export images (SVG, PNG, icons, favicons) when parameters change
    save_render_outputs(ax.figure, params)


def convert_curve_to_color(img, target_color):
    """Convert all non-transparent pixels in the image to a target color.
    
    Args:
        img: PIL Image in RGBA mode
        target_color: Tuple (R, G, B) with values 0-255
    
    Returns:
        New PIL Image with curve converted to target color
    """
    img_array = np.array(img)
    # Create a mask for non-transparent pixels (alpha > 0)
    alpha_mask = img_array[:, :, 3] > 0
    # Create new image array
    new_array = img_array.copy()
    # Set RGB channels to target color for non-transparent pixels
    new_array[alpha_mask, 0] = target_color[0]  # R
    new_array[alpha_mask, 1] = target_color[1]  # G
    new_array[alpha_mask, 2] = target_color[2]  # B
    # Keep original alpha channel
    return Image.fromarray(new_array, 'RGBA')

def save_render_outputs(fig, params=None):
    """Save current render to SVG/PNG variants and generate favicons/icons."""
    try:
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        save_kwargs = dict(bbox_inches='tight', pad_inches=0)
        base_path = os.path.join(OUTPUT_DIR, OUTPUT_BASENAME)
        bg_color = get_bg_color(params)
        # Standard SVG - keep in root
        fig.savefig(f"{base_path}.svg", format='svg', **save_kwargs)
        # Transparent PNG variant - used as base for generating variants (temporary file)
        transparent_png = f"{base_path}_transparent.png"
        fig.savefig(transparent_png, format='png', transparent=True, **save_kwargs)
        
        # Generate PNG variants with different backgrounds
        if os.path.exists(transparent_png):
            try:
                with Image.open(transparent_png) as img:
                    img = img.convert("RGBA")
                    img_width, img_height = img.size
                    
                    # Get settings from params
                    output_backgrounds = params.get('OUTPUT_BACKGROUNDS', default_params['OUTPUT_BACKGROUNDS']) if params else default_params['OUTPUT_BACKGROUNDS']
                    icon_sizes = params.get('ICON_SIZES_PX', default_params['ICON_SIZES_PX']) if params else default_params['ICON_SIZES_PX']
                    favicon_sizes = params.get('FAVICON_SIZES_PX', default_params['FAVICON_SIZES_PX']) if params else default_params['FAVICON_SIZES_PX']
                    
                    # Generate output variants with different backgrounds in separate folders
                    for variant_name, bg_spec in output_backgrounds.items():
                        resolved_bg = resolve_background_color(bg_spec, params)
                        
                        # Create folder for this variant
                        variant_dir = os.path.join(OUTPUT_DIR, variant_name)
                        os.makedirs(variant_dir, exist_ok=True)
                        variant_base_path = os.path.join(variant_dir, OUTPUT_BASENAME)
                        
                        # Handle special color conversion variants
                        variant_img_to_use = img
                        if variant_name == 'white_on_black':
                            # Convert curve to white
                            variant_img_to_use = convert_curve_to_color(img, (255, 255, 255))
                        elif variant_name == 'black_on_white':
                            # Convert curve to black
                            variant_img_to_use = convert_curve_to_color(img, (0, 0, 0))
                        
                        if resolved_bg is None:
                            # For transparent, save PNG without background
                            variant_path = f"{variant_base_path}.png"
                            variant_img_to_use.save(variant_path, format='PNG')
                        else:
                            # Convert background color hex to RGB tuple for PIL
                            bg_rgb = hex_to_rgb(resolved_bg)
                            bg_color_rgba = tuple(int(c * 255) for c in bg_rgb) + (255,)
                            # Create a new image with the specified background
                            variant_img = Image.new("RGBA", (img_width, img_height), bg_color_rgba)
                            # Composite the (possibly converted) transparent image onto the background
                            variant_img.paste(variant_img_to_use, (0, 0), variant_img_to_use)
                            variant_path = f"{variant_base_path}.png"
                            variant_img.save(variant_path, format='PNG')
                        
                        # Generate icons for this variant
                        for size in icon_sizes:
                            icon_path = f"{variant_base_path}_{size}.png"
                            if resolved_bg is None:
                                # For transparent, save without background
                                resized = variant_img_to_use.resize((size, size), resample=Image.LANCZOS)
                                resized.save(icon_path, format='PNG')
                            else:
                                # Resize the (possibly converted) image
                                resized = variant_img_to_use.resize((size, size), resample=Image.LANCZOS)
                                # Convert background color hex to RGB tuple for PIL
                                bg_rgb = hex_to_rgb(resolved_bg)
                                bg_color_rgba = tuple(int(c * 255) for c in bg_rgb) + (255,)
                                # Create a new image with the specified background
                                icon_with_bg = Image.new("RGBA", (size, size), bg_color_rgba)
                                # Composite the resized image onto the background
                                icon_with_bg.paste(resized, (0, 0), resized)
                                icon_with_bg.save(icon_path, format='PNG')
                        
                        # Generate favicon.ico for this variant (for all non-transparent variants)
                        if resolved_bg is not None:
                            favicon_path = os.path.join(variant_dir, "favicon.ico")
                            favicon_base_size = max(favicon_sizes)
                            favicon_resized = variant_img_to_use.resize((favicon_base_size, favicon_base_size), resample=Image.LANCZOS)
                            bg_rgb = hex_to_rgb(resolved_bg)
                            bg_color_rgba = tuple(int(c * 255) for c in bg_rgb) + (255,)
                            favicon_with_bg = Image.new("RGBA", (favicon_base_size, favicon_base_size), bg_color_rgba)
                            favicon_with_bg.paste(favicon_resized, (0, 0), favicon_resized)
                            favicon_with_bg.save(favicon_path, format='ICO', sizes=[(s, s) for s in favicon_sizes])
                    
                    # Generate default favicon.ico in root
                    favicon_path = os.path.join(OUTPUT_DIR, "favicon.ico")
                    favicon_base_size = max(favicon_sizes)
                    favicon_resized = img.resize((favicon_base_size, favicon_base_size), resample=Image.LANCZOS)
                    bg_rgb = hex_to_rgb(bg_color)
                    bg_color_rgba = tuple(int(c * 255) for c in bg_rgb) + (255,)
                    favicon_with_bg = Image.new("RGBA", (favicon_base_size, favicon_base_size), bg_color_rgba)
                    favicon_with_bg.paste(favicon_resized, (0, 0), favicon_resized)
                    favicon_with_bg.save(favicon_path, format='ICO', sizes=[(s, s) for s in favicon_sizes])
            except Exception as icon_err:
                print(f"Error generating icons/variants: {icon_err}")
    except Exception as e:
        print(f"Error saving render outputs: {e}")

# ============================================================================
# ANIMATION FUNCTIONS
# ============================================================================

def generate_animation_frame(params, frame_num, total_frames):
    """Generate a single animation frame with wave brightness effect.
    
    Args:
        params: Parameter dictionary
        frame_num: Current frame number (0 to total_frames-1)
        total_frames: Total number of frames
    
    Returns:
        numpy array of the frame image (RGBA)
    """
    # Calculate wave position along curve [0, 1]
    wave_position = frame_num / total_frames
    
    # Create a temporary figure with non-interactive backend to avoid GUI conflicts
    dpi = fig_plot.get_dpi()
    fig_size_px = params.get('FIG_SIZE_PX', default_params['FIG_SIZE_PX'])
    temp_fig = Figure(figsize=(fig_size_px / dpi, fig_size_px / dpi), dpi=dpi)
    bg_color = get_bg_color(params)
    temp_fig.patch.set_facecolor(bg_color)
    # Attach non-interactive canvas (won't create GUI windows)
    canvas = FigureCanvasAgg(temp_fig)
    temp_ax = temp_fig.add_subplot(111)
    temp_ax.set_facecolor(bg_color)
    
    # Generate the plot with wave effect
    _generate_plot_on_axis(temp_ax, params, wave_position)
    
    # Convert figure to numpy array using BytesIO buffer
    canvas.draw()
    buf = io.BytesIO()
    temp_fig.savefig(buf, format='png', bbox_inches='tight', pad_inches=0, 
                     facecolor=bg_color, dpi=dpi)
    buf.seek(0)
    
    # Load image from buffer using PIL
    img = Image.open(buf)
    img = img.convert('RGBA')
    frame = np.array(img)
    
    # Clean up
    buf.close()
    # No need to close - non-interactive figure doesn't create windows
    return frame

def _generate_plot_on_axis(target_ax, params, wave_position=None):
    """Generate plot on a given axis (helper for animation)."""
    target_ax.clear()
    target_ax.set_facecolor(get_bg_color(params))
    
    # Generate uniform time array
    cycles_value = params.get('CYCLES', default_params['CYCLES'])
    if isinstance(cycles_value, (list, tuple)) and len(cycles_value) >= 2:
        start_cycle, end_cycle = cycles_value[0], cycles_value[1]
    else:
        start_cycle, end_cycle = 0.0, float(cycles_value)
    
    # Use N_SAMPLES directly for number of points
    n_samples = int(params['N_SAMPLES'])
    
    # Generate uniform time array
    t = np.linspace(start_cycle * 2*np.pi, end_cycle * 2*np.pi, n_samples)
    if params.get('DRAW_REVERSE'):
        t = t[::-1]
    
    # Generate Lissajous curve
    x = np.sin(params['A'] * t + params['DELTA'])
    y = np.sin(params['B'] * t)
    
    # Apply rotation
    if params['ROTATION_ANGLE'] != 0:
        angle_rad = np.deg2rad(params['ROTATION_ANGLE'])
        cos_a = np.cos(angle_rad)
        sin_a = np.sin(angle_rad)
        x_rotated = x * cos_a - y * sin_a
        y_rotated = x * sin_a + y * cos_a
        x, y = x_rotated, y_rotated
    
    # Normalized position based on time (uniform in parameter space)
    normalized_position = np.linspace(0, 1, n_samples)
    
    # Clip points to normalized position [CLIP_START, CLIP_END]
    clip_start = params.get('CLIP_START', default_params['CLIP_START'])
    clip_end = params.get('CLIP_END', default_params['CLIP_END'])
    clip_mask = (normalized_position >= clip_start) & (normalized_position <= clip_end)
    x_clipped = x[clip_mask]
    y_clipped = y[clip_mask]
    t_clipped = t[clip_mask]
    position_clipped = normalized_position[clip_mask]
    
    # Get colormap
    if params.get('CUSTOM_COLORS') and len(params.get('CUSTOM_COLORS', [])) >= 2:
        cmap = create_custom_colormap(
            params['CUSTOM_COLORS'],
            params.get('CRAYONS', {}),
            cyclical=True
        )
    else:
        cmap = plt.get_cmap(params['COLORMAP'])
    
    cmap = apply_color_filter_to_cmap(cmap, params.get('COLOR_FILTER', 'none'))
    
    # Color progression (by normalized position) - clipped to [0, 1]
    c = position_clipped
    
    # Wave brightness effect
    wave_brightness_mult = None
    if wave_position is not None:
        wave_width = params.get('WAVE_WIDTH', default_params['WAVE_WIDTH'])
        wave_brightness = params.get('WAVE_BRIGHTNESS', default_params['WAVE_BRIGHTNESS'])
        # Use normalized position along curve [0, 1] (already computed as c)
        distances = np.abs(c - wave_position)
        distances = np.minimum(distances, 1.0 - distances)
        normalized_dist = distances / wave_width
        wave_brightness_mult = 1.0 + (wave_brightness - 1.0) * np.exp(-0.5 * (normalized_dist / 0.3) ** 2)
    
    color_norm = Normalize(vmin=0.0, vmax=1.0)
    
    # Stroke weight calculation for points
    w_base = (params['WEIGHT_BASE_OFFSET'] + 
              params['WEIGHT_AMPLITUDE'] * np.sin(params['WEIGHT_SIN_FREQ'] * t_clipped + params['WEIGHT_SIN_PHASE']) * 
              np.cos(params['WEIGHT_COS_FREQ'] * t_clipped + params['WEIGHT_COS_PHASE']))
    x_weight = (x_clipped + 1) / 2
    w_raw = w_base * (params['WEIGHT_X_BLEND_MIN'] + 
                      (params['WEIGHT_X_BLEND_MAX'] - params['WEIGHT_X_BLEND_MIN']) * x_weight)
    w_norm = (w_raw - w_raw.min()) / (w_raw.max() - w_raw.min())
    # Map normalized weight directly to marker sizes using MIN_LINEWIDTH and MAX_LINEWIDTH
    # Scatter plot uses sizes in points^2, so we map MIN_LINEWIDTH^2 to MAX_LINEWIDTH^2
    min_marker_size = params['MIN_LINEWIDTH'] ** 2
    max_marker_size = params['MAX_LINEWIDTH'] ** 2
    marker_sizes = (min_marker_size + 
                    (w_norm**params['LINEWIDTH_EXPONENT']) * 
                    (max_marker_size - min_marker_size))
    
    # Z-order handling
    z_orders = build_point_zorders(len(x_clipped), params.get('Z_ORDER_SEGMENTS'), params)
    
    # Get global alpha multiplier
    global_alpha = params.get('GLOBAL_ALPHA', default_params['GLOBAL_ALPHA'])
    global_alpha = max(0.0, min(1.0, float(global_alpha)))
    
    if wave_brightness_mult is not None:
        base_colors = cmap(c)
        brightened_colors = base_colors.copy()
        brightened_colors[:, :3] = np.clip(base_colors[:, :3] * wave_brightness_mult[:, np.newaxis], 0, 1)
        # Apply global alpha
        brightened_colors[:, 3] = brightened_colors[:, 3] * global_alpha
        
        # Map properties directly to each point
        if z_orders is None:
            # All points have same z-order, draw in one call
            colors_list = [tuple(row) for row in brightened_colors]
            target_ax.scatter(x_clipped, y_clipped, c=colors_list, s=marker_sizes, 
                            edgecolors='none', antialiased=True)
        else:
            # Draw each point individually with its own z-order
            # Sort by z-order to ensure proper layering
            sort_indices = np.argsort(z_orders)
            for idx in sort_indices:
                target_ax.scatter(x_clipped[idx], y_clipped[idx], 
                                c=[tuple(brightened_colors[idx])], 
                                s=[marker_sizes[idx]], 
                                edgecolors='none', antialiased=True, 
                                zorder=z_orders[idx])
    else:
        # Get colors from colormap and apply global alpha
        base_colors = cmap(c)
        if global_alpha < 1.0:
            base_colors = base_colors.copy()
            base_colors[:, 3] = base_colors[:, 3] * global_alpha
        
        # Map properties directly to each point
        if z_orders is None:
            # All points have same z-order, draw in one call
            colors_list = [tuple(row) for row in base_colors]
            target_ax.scatter(x_clipped, y_clipped, c=colors_list, s=marker_sizes, 
                            edgecolors='none', antialiased=True)
        else:
            # Draw each point individually with its own z-order
            # Sort by z-order to ensure proper layering
            sort_indices = np.argsort(z_orders)
            for idx in sort_indices:
                target_ax.scatter(x_clipped[idx], y_clipped[idx], 
                                c=[tuple(base_colors[idx])], 
                                s=[marker_sizes[idx]], 
                                edgecolors='none', antialiased=True, 
                                zorder=z_orders[idx])
    
    target_ax.set_aspect("equal", adjustable="box")
    target_ax.set_xlim(-params['AXIS_LIMIT'], params['AXIS_LIMIT'])
    target_ax.set_ylim(-params['AXIS_LIMIT'], params['AXIS_LIMIT'])
    target_ax.axis("off")

def export_animation_to_gif(params):
    """Export animation as GIF with wave brightness effect.
    
    Args:
        params: Parameter dictionary with animation settings
    """
    frames_count = int(params.get('ANIMATION_FRAMES', default_params['ANIMATION_FRAMES']))
    speed = params.get('ANIMATION_SPEED', default_params['ANIMATION_SPEED'])
    
    print(f"Generating {frames_count} frames for animation...")
    
    frames = []
    for i in range(frames_count):
        if i % 10 == 0:
            print(f"  Frame {i+1}/{frames_count}...")
        frame = generate_animation_frame(params, i, frames_count)
        frames.append(frame)
    
    # Calculate duration per frame (in seconds)
    # Speed of 1.0 means 1 cycle per second, so duration = 1.0 / frames
    # Higher speed = shorter duration
    duration = 1.0 / (frames_count * speed)
    
    # Save GIF
    output_path = os.path.join(OUTPUT_DIR, f"{OUTPUT_BASENAME}_animation.gif")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    print(f"Exporting GIF to {output_path}...")
    imageio.mimsave(output_path, frames, duration=duration, loop=0)
    print(f"Animation exported successfully!")

# ============================================================================
# HOVER LABEL HANDLER
# ============================================================================

def on_hover(event):
    """Handle mouse hover events to show point information labels."""
    global hover_annotation
    
    # Only handle events in the main plot axis
    if event.inaxes != ax:
        if hover_annotation is not None:
            hover_annotation.set_visible(False)
            ax.figure.canvas.draw_idle()
        return
    
    # Check if labels are enabled
    if not params.get('ENABLE_LABELS', False):
        if hover_annotation is not None:
            hover_annotation.set_visible(False)
            ax.figure.canvas.draw_idle()
        return
    
    # Check if point data is available
    if (point_data['x'] is None or point_data['y'] is None or 
        point_data['colors'] is None or point_data['positions'] is None):
        if hover_annotation is not None:
            hover_annotation.set_visible(False)
            ax.figure.canvas.draw_idle()
        return
    
    # Check if mouse is in data coordinates
    if event.xdata is None or event.ydata is None:
        if hover_annotation is not None:
            hover_annotation.set_visible(False)
            ax.figure.canvas.draw_idle()
        return
    
    # Find nearest point
    x_data = point_data['x']
    y_data = point_data['y']
    
    # Calculate distances from mouse to all points
    distances = np.sqrt((x_data - event.xdata)**2 + (y_data - event.ydata)**2)
    
    # Convert distance to data coordinates threshold (small threshold for hover)
    # Use a threshold based on axis limits
    axis_range = params.get('AXIS_LIMIT', 1.1) * 2
    threshold = axis_range * 0.02  # 2% of axis range
    
    min_idx = np.argmin(distances)
    min_distance = distances[min_idx]
    
    if min_distance > threshold:
        # Mouse too far from any point, hide annotation
        if hover_annotation is not None:
            hover_annotation.set_visible(False)
            ax.figure.canvas.draw_idle()
        return
    
    # Get point information
    pos = point_data['positions'][min_idx]
    x_val = x_data[min_idx]
    y_val = y_data[min_idx]
    color_rgba = point_data['colors'][min_idx]
    z_val = point_data['z_orders'][min_idx] if point_data['z_orders'] is not None else 0.0
    
    # Format color as hex
    color_hex = '#{:02x}{:02x}{:02x}'.format(
        int(color_rgba[0] * 255),
        int(color_rgba[1] * 255),
        int(color_rgba[2] * 255)
    )
    
    # Format RGBA values
    rgba_str = f"({color_rgba[0]:.3f}, {color_rgba[1]:.3f}, {color_rgba[2]:.3f}, {color_rgba[3]:.3f})"
    
    # Create label text
    label_text = (
        f"Position: {pos:.2%}\n"
        f"Color: {color_hex}\n"
        f"RGBA: {rgba_str}\n"
        f"Z-order: {z_val:.3f}\n"
        f"X: {x_val:.4f}\n"
        f"Y: {y_val:.4f}"
    )
    
    # Create or update annotation
    if hover_annotation is None:
        hover_annotation = ax.annotate(
            label_text,
            xy=(x_val, y_val),
            xytext=(10, 10),
            textcoords='offset points',
            bbox=dict(boxstyle='round,pad=0.5', facecolor='white', alpha=0.9, edgecolor='black'),
            fontsize=8,
            zorder=1000
        )
    else:
        hover_annotation.xy = (x_val, y_val)
        hover_annotation.set_text(label_text)
        hover_annotation.set_visible(True)
    
    ax.figure.canvas.draw_idle()

# ============================================================================
# MAIN PLOT WINDOW
# ============================================================================

# Parameters container (shared between windows)
# Try to load from file, otherwise use defaults
params = load_parameters()

# Global storage for point data (for hover labels)
point_data = {
    'x': None,
    'y': None,
    'colors': None,
    'z_orders': None,
    'positions': None,
}
hover_annotation = None

# Create main plot figure using pixel size (square)
_fig_dpi = 300
fig_size_px = params.get('FIG_SIZE_PX', default_params['FIG_SIZE_PX'])
fig_plot = plt.figure("Lissajous Curve",
                     figsize=(fig_size_px / _fig_dpi, fig_size_px / _fig_dpi),
                     dpi=_fig_dpi)
ax = fig_plot.add_subplot(111)
bg_color_init = get_bg_color(params)
fig_plot.patch.set_facecolor(bg_color_init)
ax.set_facecolor(bg_color_init)

# Create initial plot
update_plot(params)

# Connect hover handler for labels
fig_plot.canvas.mpl_connect('motion_notify_event', on_hover)

# ============================================================================
# CONTROL WINDOW
# ============================================================================

# Create separate control window (taller for single column)
fig_controls = plt.figure("Controls", figsize=(10, 20))
control_panel = fig_controls.add_subplot(111)
control_panel.axis('off')

# Radio for drawing direction (left margin)
reverse_ax = plt.axes((0.05, 0.95, 0.15, 0.03), figure=fig_controls)
reverse_radio = RadioButtons(reverse_ax, ('Forward', 'Reverse'))
reverse_radio.set_active(1 if params.get('DRAW_REVERSE') else 0)

# Radio for color filters (accessibility tools)
color_filter_ax = plt.axes((0.05, 0.90, 0.18, 0.04), figure=fig_controls)
color_filter_labels = [label for label, _ in color_filter_options]
color_filter_radio = RadioButtons(color_filter_ax, color_filter_labels)
color_filter_radio.set_active(filter_value_to_index.get(params.get('COLOR_FILTER', 'none').lower(), 0))

# Radio for enabling hover labels
enable_labels_ax = plt.axes((0.05, 0.85, 0.15, 0.03), figure=fig_controls)
enable_labels_radio = RadioButtons(enable_labels_ax, ('Labels Off', 'Labels On'))
enable_labels_radio.set_active(1 if params.get('ENABLE_LABELS', False) else 0)

# Slider and textbox parameters
slider_width = 0.35
slider_height = 0.015
textbox_width = 0.12
textbox_height = 0.02
slider_spacing = 0.025
left_margin = 0.25  # Moved right to make room for labels
slider_left = left_margin
textbox_left = left_margin + slider_width + 0.02
top_start = 0.98

sliders = {}
text_boxes: dict[str, TextBox] = {}

def set_textbox_value(name, value):
    """Helper to format and set textbox value consistently."""
    if name in ['A', 'B', 'N_SAMPLES', 'ROTATION_ANGLE', 'FIG_SIZE_PX']:
        text_boxes[name].set_val(str(int(value)))
    elif name in ['CYCLES_START', 'CYCLES_END', 'MIN_LINEWIDTH', 'MAX_LINEWIDTH', 'LINEWIDTH_EXPONENT', 
                  'WEIGHT_SIN_FREQ', 'WEIGHT_COS_FREQ']:
        text_boxes[name].set_val(f"{value:.2f}")
    elif name == 'DELTA':
        text_boxes[name].set_val(f"{value:.4f}")
    else:
        text_boxes[name].set_val(f"{value:.3f}")

def create_slider_and_textbox(name, label, valmin, valmax, valinit, row, fmt='%.2f', textbox_fmt='%.3f'):
    """Helper to create both a slider and textbox for a parameter."""
    y_pos = top_start - row * slider_spacing
    
    # Create slider
    ax_slider = plt.axes([slider_left, y_pos, slider_width, slider_height], figure=fig_controls)
    slider = Slider(ax_slider, label, valmin, valmax, valinit=valinit, valfmt=fmt)
    sliders[name] = slider
    
    # Create textbox
    ax_textbox = plt.axes([textbox_left, y_pos, textbox_width, textbox_height], figure=fig_controls)
    # Format the initial value properly
    try:
        if textbox_fmt == '%.0f':
            initial_text = str(int(valinit))
        else:
            # Use old-style % formatting
            initial_text = textbox_fmt % float(valinit)
    except (ValueError, TypeError):
        initial_text = str(valinit)
    textbox = TextBox(ax_textbox, '', initial=initial_text)
    text_boxes[name] = textbox
    
    return slider, textbox

row = 0.0

# Section: Lissajous Curve
control_panel.text(0.5, top_start - row * slider_spacing, 'LISSAJOUS CURVE', 
                   ha='center', fontsize=11, fontweight='bold', transform=control_panel.transAxes)
row += 1.5
create_slider_and_textbox('A', 'A (freq x)', 1, 10, params['A'], row, '%.0f', '%.1f')
row += 1
create_slider_and_textbox('B', 'B (freq y)', 1, 10, params['B'], row, '%.0f', '%.1f')
row += 1
create_slider_and_textbox('DELTA', 'Delta (phase)', 0, 2*np.pi, params['DELTA'], row, '%.2f', '%.4f')
row += 1
create_slider_and_textbox('CYCLES_START', 'Cycles start', -0.1, 1.1, params['CYCLES'][0], row, '%.2f', '%.3f')
row += 1
create_slider_and_textbox('CYCLES_END', 'Cycles end', -0.1, 1.1, params['CYCLES'][1], row, '%.2f', '%.3f')
row += 1.5

# Section: Sampling & Rotation
control_panel.text(0.5, top_start - row * slider_spacing, 'SAMPLING & ROTATION', 
                   ha='center', fontsize=11, fontweight='bold', transform=control_panel.transAxes)
row += 1.5
create_slider_and_textbox('N_SAMPLES', 'Samples', 1000, 10000, params['N_SAMPLES'], row, '%.0f', '%.0f')
row += 1
create_slider_and_textbox('ROTATION_ANGLE', 'Rotation (°)', -180, 180, params['ROTATION_ANGLE'], row, '%.0f', '%.1f')
row += 1.5

# Section: Line Width
control_panel.text(0.5, top_start - row * slider_spacing, 'LINE WIDTH', 
                   ha='center', fontsize=11, fontweight='bold', transform=control_panel.transAxes)
row += 1.5
create_slider_and_textbox('MIN_LINEWIDTH', 'Min width', 1, 20, params['MIN_LINEWIDTH'], row, '%.1f', '%.2f')
row += 1
create_slider_and_textbox('MAX_LINEWIDTH', 'Max width', 10, 50, params['MAX_LINEWIDTH'], row, '%.1f', '%.2f')
row += 1
create_slider_and_textbox('LINEWIDTH_EXPONENT', 'Exponent', 1, 8, params['LINEWIDTH_EXPONENT'], row, '%.1f', '%.2f')
row += 1.5

# Section: Weight Parameters
control_panel.text(0.5, top_start - row * slider_spacing, 'WEIGHT PARAMETERS', 
                   ha='center', fontsize=11, fontweight='bold', transform=control_panel.transAxes)
row += 1.5
create_slider_and_textbox('WEIGHT_BASE_OFFSET', 'Base offset', 0, 1, params['WEIGHT_BASE_OFFSET'], row)
row += 1
create_slider_and_textbox('WEIGHT_AMPLITUDE', 'Amplitude', 0, 1, params['WEIGHT_AMPLITUDE'], row)
row += 1
create_slider_and_textbox('WEIGHT_SIN_FREQ', 'Sin frequency', 0, 10, params['WEIGHT_SIN_FREQ'], row, '%.1f', '%.2f')
row += 1
create_slider_and_textbox('WEIGHT_SIN_PHASE', 'Sin phase', -np.pi, np.pi, params['WEIGHT_SIN_PHASE'], row)
row += 1
create_slider_and_textbox('WEIGHT_COS_FREQ', 'Cos frequency', 0, 10, params['WEIGHT_COS_FREQ'], row, '%.1f', '%.2f')
row += 1
create_slider_and_textbox('WEIGHT_COS_PHASE', 'Cos phase', -np.pi, np.pi, params['WEIGHT_COS_PHASE'], row)
row += 1
create_slider_and_textbox('WEIGHT_X_BLEND_MIN', 'X blend min', 0, 1, params['WEIGHT_X_BLEND_MIN'], row)
row += 1
create_slider_and_textbox('WEIGHT_X_BLEND_MAX', 'X blend max', 0, 1, params['WEIGHT_X_BLEND_MAX'], row)
row += 1.5

# Section: Display
control_panel.text(0.5, top_start - row * slider_spacing, 'DISPLAY', 
                   ha='center', fontsize=11, fontweight='bold', transform=control_panel.transAxes)
row += 1.5
create_slider_and_textbox('AXIS_LIMIT', 'Axis limit', 0.5, 2.0, params['AXIS_LIMIT'], row)
row += 1
create_slider_and_textbox('FIG_SIZE_PX', 'Size (px)', 200, 2000, params['FIG_SIZE_PX'], row, '%.0f', '%.0f')
row += 1.5

# Section: Animation
control_panel.text(0.5, top_start - row * slider_spacing, 'ANIMATION', 
                   ha='center', fontsize=11, fontweight='bold', transform=control_panel.transAxes)
row += 1.5
create_slider_and_textbox('ANIMATION_SPEED', 'Speed', 0.1, 5.0, params.get('ANIMATION_SPEED', default_params['ANIMATION_SPEED']), row, '%.2f', '%.2f')
row += 1
create_slider_and_textbox('ANIMATION_FRAMES', 'Frames', 10, 200, params.get('ANIMATION_FRAMES', default_params['ANIMATION_FRAMES']), row, '%.0f', '%.0f')
row += 1
create_slider_and_textbox('WAVE_WIDTH', 'Wave width', 0.05, 0.5, params.get('WAVE_WIDTH', default_params['WAVE_WIDTH']), row, '%.2f', '%.3f')
row += 1
create_slider_and_textbox('WAVE_BRIGHTNESS', 'Wave brightness', 1.0, 3.0, params.get('WAVE_BRIGHTNESS', default_params['WAVE_BRIGHTNESS']), row, '%.2f', '%.2f')
row += 1.5

# Export GIF button
export_button_ax = plt.axes((0.25, top_start - row * slider_spacing - 0.02, 0.5, 0.04), figure=fig_controls)
export_button = Button(export_button_ax, 'Export Animation to GIF', color='lightblue', hovercolor='lightcyan')

# ============================================================================
# UPDATE CALLBACKS
# ============================================================================

def update_from_slider(name, val=None):
    """Update parameter from slider and sync textbox."""
    global suppress_callbacks
    if suppress_callbacks:
        return
    if name in ['CYCLES_START', 'CYCLES_END']:
        params[name] = sliders[name].val
        params['CYCLES'] = [
            params.get('CYCLES_START', params['CYCLES'][0]),
            params.get('CYCLES_END', params['CYCLES'][1])
        ]
    else:
        params[name] = sliders[name].val
    set_textbox_value(name, params[name])
    if name == 'FIG_SIZE_PX':
        # Resize figure (square) based on pixel size and current dpi
        dpi = fig_plot.get_dpi()
        size_in = params['FIG_SIZE_PX'] / dpi
        fig_plot.set_size_inches(size_in, size_in, forward=True)
    update_plot(params)
    save_parameters(params)  # Save to file on change

def update_from_textbox(name, text):
    """Update parameter from textbox and sync slider."""
    global suppress_callbacks
    if suppress_callbacks:
        return
    try:
        value = float(text)
        # Clamp to slider range
        slider = sliders[name]
        value = max(slider.valmin, min(slider.valmax, value))
        params[name] = value
        if name in ['CYCLES_START', 'CYCLES_END']:
            params['CYCLES'] = [
                params.get('CYCLES_START', params['CYCLES'][0]),
                params.get('CYCLES_END', params['CYCLES'][1])
            ]
        # Update slider
        slider.set_val(value)
        if name == 'FIG_SIZE_PX':
            dpi = fig_plot.get_dpi()
            size_in = params['FIG_SIZE_PX'] / dpi
            fig_plot.set_size_inches(size_in, size_in, forward=True)
        update_plot(params)
        save_parameters(params)  # Save to file on change
    except ValueError:
        # Invalid input, revert to current value
        set_textbox_value(name, params[name])

def update_colormap(label):
    """Update colormap from radio buttons."""
    if suppress_callbacks:
        return
    params['COLORMAP'] = label
    update_plot(params)
    save_parameters(params)  # Save to file on change

def update_color_filter(label):
    """Apply post-processing color filter."""
    if suppress_callbacks:
        return
    params['COLOR_FILTER'] = filter_label_to_value.get(label, 'none')
    update_plot(params)
    save_parameters(params)

def update_direction(label):
    """Toggle drawing direction forward/reverse."""
    if suppress_callbacks:
        return
    params['DRAW_REVERSE'] = label == 'Reverse'
    update_plot(params)
    save_parameters(params)

def update_enable_labels(label):
    """Toggle hover labels on/off."""
    if suppress_callbacks:
        return
    params['ENABLE_LABELS'] = label == 'Labels On'
    update_plot(params)
    save_parameters(params)

def apply_params_to_ui(new_params):
    """Apply newly loaded params to sliders/textboxes and refresh plot."""
    global suppress_callbacks
    suppress_callbacks = True
    params.clear()
    params.update(new_params)
    for name, slider in sliders.items():
        if name in params:
            slider.set_val(params[name])
    for name in text_boxes:
        if name in params:
            set_textbox_value(name, params[name])
    reverse_radio.set_active(1 if params.get('DRAW_REVERSE') else 0)
    color_filter_radio.set_active(
        filter_value_to_index.get(params.get('COLOR_FILTER', 'none').lower(), 0)
    )
    enable_labels_radio.set_active(1 if params.get('ENABLE_LABELS', False) else 0)
    # dpi = fig_plot.get_dpi()
    # size_in = params.get('FIG_SIZE_PX', default_params['FIG_SIZE_PX']) / dpi
    # fig_plot.set_size_inches(size_in, size_in, forward=True)
    suppress_callbacks = False
    update_plot(params)


def make_slider_changed(name: str):
    return lambda val: update_from_slider(name, val)

# Connect all sliders
for name, slider in sliders.items():
    slider.on_changed(make_slider_changed(name))

def make_textbox_submit(name: str):
    return lambda text: update_from_textbox(name, text)

# Connect all textboxes
for name, textbox in text_boxes.items():
    textbox.on_submit(make_textbox_submit(name)) # type: ignore

# Connect colormap radio buttons
# colormap_radio.on_clicked(update_colormap)
reverse_radio.on_clicked(update_direction)
color_filter_radio.on_clicked(update_color_filter)
enable_labels_radio.on_clicked(update_enable_labels)

# Export button callback
def on_export_button_clicked(event):
    """Handle export animation button click."""
    export_animation_to_gif(params)

export_button.on_clicked(on_export_button_clicked)

# ============================================================================
# PARAMS FILE WATCHER
# ============================================================================

def watch_params_file():
    """Background watcher to enqueue reloads when the JSON file changes."""
    last_mtime = os.path.getmtime(PARAMS_FILE) if os.path.exists(PARAMS_FILE) else None
    while not params_watcher_stop.is_set():
        time.sleep(WATCH_INTERVAL_SEC)
        if not plt.fignum_exists(fig_plot.number):
            params_watcher_stop.set()
            break
        try:
            current_mtime = os.path.getmtime(PARAMS_FILE)
        except FileNotFoundError:
            current_mtime = None
        if current_mtime is None:
            last_mtime = None
            continue
        if last_mtime is None or current_mtime > last_mtime:
            new_params = load_parameters(PARAMS_FILE)
            params_reload_queue.put(new_params)
            last_mtime = current_mtime

def start_params_watcher():
    """Start the daemon watcher thread."""
    watcher_thread = threading.Thread(target=watch_params_file, name="ParamsWatcher", daemon=True)
    watcher_thread.start()
    return watcher_thread

def poll_params_queue(_event=None):
    """Poll queued parameter updates and apply them on the main thread."""
    # Drain queue to keep latest change only
    latest_params = None
    try:
        while True:
            latest_params = params_reload_queue.get_nowait()
    except queue.Empty:
        pass
    if latest_params is not None:
        apply_params_to_ui(latest_params)
    return True  # Keep timer alive

def handle_close(_event):
    """Signal the watcher thread to stop when windows close."""
    params_watcher_stop.set()

# Register close handlers so watcher exits cleanly
fig_plot.canvas.mpl_connect('close_event', handle_close)
# fig_controls.canvas.mpl_connect('close_event', handle_close)

# ============================================================================
# COLOR HELPER FUNCTIONS
# ============================================================================

try:
    # Start watcher and timer-based poller (UI updates stay on main thread)
    start_params_watcher()
    poll_timer = fig_plot.canvas.new_timer(interval=WATCH_INTERVAL_MS)
    poll_timer.add_callback(poll_params_queue)
    poll_timer.start()
    # Show controls window first, then the main figure
    fig_controls.show()
    fig_plot.show()
    plt.show()
except KeyboardInterrupt:
    print("Keyboard interrupt. Exiting...")
    plt.close('all')
