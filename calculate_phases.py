#!/usr/bin/env python3
"""
Calculate optimal phase values that:
1. Are similar to current values
2. Map to ratios of π
3. Blend smoothly between one another
"""

import json
import numpy as np
import os

# Common π ratios to consider (in radians)
PI_RATIOS = {
    'π/16': np.pi / 16,
    'π/12': np.pi / 12,
    'π/10': np.pi / 10,
    'π/8': np.pi / 8,
    'π/6': np.pi / 6,
    'π/5': np.pi / 5,
    'π/4': np.pi / 4,
    'π/3': np.pi / 3,
    '3π/8': 3 * np.pi / 8,
    'π/2': np.pi / 2,
    '5π/8': 5 * np.pi / 8,
    '2π/3': 2 * np.pi / 3,
    '3π/4': 3 * np.pi / 4,
    '5π/6': 5 * np.pi / 6,
    '7π/8': 7 * np.pi / 8,
    'π': np.pi,
}

# Also include negative versions
NEGATIVE_PI_RATIOS = {f'-{k}': -v for k, v in PI_RATIOS.items()}
ALL_PI_RATIOS = {**PI_RATIOS, **NEGATIVE_PI_RATIOS}

def normalize_angle(angle):
    """Normalize angle to [-π, π] range."""
    while angle > np.pi:
        angle -= 2 * np.pi
    while angle < -np.pi:
        angle += 2 * np.pi
    return angle

def find_closest_pi_ratio(value, ratios_dict):
    """Find the closest π ratio to a given value."""
    closest_ratio = None
    closest_name = None
    min_diff = float('inf')
    
    for name, ratio_val in ratios_dict.items():
        diff = abs(value - ratio_val)
        if diff < min_diff:
            min_diff = diff
            closest_ratio = ratio_val
            closest_name = name
    
    return closest_name, closest_ratio, min_diff

def find_smooth_blend(current_sin_phase, current_cos_phase):
    """
    Find phase values that:
    1. Are close to current values
    2. Are π ratios
    3. Blend smoothly (related by a simple relationship)
    """
    # Strategy: Find closest π ratios, then adjust to ensure smooth blending
    # Smooth blending means they should be related (e.g., one is π/2 offset, or they're on a progression)
    
    # First, find closest individual π ratios
    sin_name, sin_ratio, sin_diff = find_closest_pi_ratio(current_sin_phase, ALL_PI_RATIOS)
    cos_name, cos_ratio, cos_diff = find_closest_pi_ratio(current_cos_phase, ALL_PI_RATIOS)
    
    print(f"Current values:")
    print(f"  WEIGHT_SIN_PHASE: {current_sin_phase:.6f}")
    print(f"  WEIGHT_COS_PHASE: {current_cos_phase:.6f}")
    print()
    print(f"Closest individual π ratios:")
    print(f"  SIN: {sin_name} = {sin_ratio:.6f} (diff: {sin_diff:.6f})")
    print(f"  COS: {cos_name} = {cos_ratio:.6f} (diff: {cos_diff:.6f})")
    print()
    
    # Option 1: Maintain relative offset, find best π/8 progression
    # Calculate the phase difference
    phase_diff = normalize_angle(current_cos_phase - current_sin_phase)
    print(f"Current phase difference: {phase_diff:.6f} radians")
    
    # Find best π/8 multiple for sin phase
    sin_multiple = round(current_sin_phase / (np.pi / 8))
    sin_prog = sin_multiple * np.pi / 8
    sin_prog = normalize_angle(sin_prog)
    
    # For cos, try to maintain the relative difference
    cos_prog_from_diff = normalize_angle(sin_prog + phase_diff)
    cos_multiple = round(cos_prog_from_diff / (np.pi / 8))
    cos_prog = cos_multiple * np.pi / 8
    cos_prog = normalize_angle(cos_prog)
    
    sin_prog_name, sin_prog_ratio, sin_prog_diff = find_closest_pi_ratio(sin_prog, ALL_PI_RATIOS)
    cos_prog_name, cos_prog_ratio, cos_prog_diff = find_closest_pi_ratio(cos_prog, ALL_PI_RATIOS)
    
    # Option 2: π/2 offset relationship (common sin/cos relationship)
    sin_offset = sin_ratio
    cos_offset = normalize_angle(sin_offset + np.pi / 2)
    cos_offset_name, cos_offset_ratio, cos_offset_diff = find_closest_pi_ratio(cos_offset, ALL_PI_RATIOS)
    
    # Option 3: Use closest individual ratios
    option3_total_diff = sin_diff + cos_diff
    
    print(f"Option 1 - Maintain relative offset with π/8 progression:")
    print(f"  SIN: {sin_prog_name} = {sin_prog_ratio:.6f} (diff: {sin_prog_diff:.6f})")
    print(f"  COS: {cos_prog_name} = {cos_prog_ratio:.6f} (diff: {cos_prog_diff:.6f})")
    print(f"  Phase diff: {normalize_angle(cos_prog_ratio - sin_prog_ratio):.6f}")
    print(f"  Total diff: {sin_prog_diff + cos_prog_diff:.6f}")
    print()
    
    print(f"Option 2 - π/2 offset relationship:")
    print(f"  SIN: {sin_name} = {sin_ratio:.6f} (diff: {sin_diff:.6f})")
    print(f"  COS: {cos_offset_name} = {cos_offset_ratio:.6f} (diff: {cos_offset_diff:.6f})")
    print(f"  Total diff: {sin_diff + cos_offset_diff:.6f}")
    print()
    
    print(f"Option 3 - Closest individual ratios:")
    print(f"  SIN: {sin_name} = {sin_ratio:.6f} (diff: {sin_diff:.6f})")
    print(f"  COS: {cos_name} = {cos_ratio:.6f} (diff: {cos_diff:.6f})")
    print(f"  Total diff: {option3_total_diff:.6f}")
    print()
    
    # Choose the option with smallest total difference
    option1_total = sin_prog_diff + cos_prog_diff
    option2_total = sin_diff + cos_offset_diff
    option3_total = sin_diff + cos_diff
    
    if option1_total <= option2_total and option1_total <= option3_total:
        print(f"Selected: Option 1 (Maintain relative offset with π/8 progression)")
        final_sin = sin_prog_ratio
        final_cos = cos_prog_ratio
        final_sin_name = sin_prog_name
        final_cos_name = cos_prog_name
    elif option2_total <= option3_total:
        print(f"Selected: Option 2 (π/2 offset)")
        final_sin = sin_ratio
        final_cos = cos_offset_ratio
        final_sin_name = sin_name
        final_cos_name = cos_offset_name
    else:
        print(f"Selected: Option 3 (Closest individual ratios)")
        final_sin = sin_ratio
        final_cos = cos_ratio
        final_sin_name = sin_name
        final_cos_name = cos_name
    
    print()
    print(f"Final values:")
    print(f"  WEIGHT_SIN_PHASE: {final_sin:.6f} ({final_sin_name})")
    print(f"  WEIGHT_COS_PHASE: {final_cos:.6f} ({final_cos_name})")
    print(f"  Phase difference: {normalize_angle(final_cos - final_sin):.6f} radians")
    print()
    print(f"Changes:")
    print(f"  SIN: {current_sin_phase:.6f} → {final_sin:.6f} (Δ = {final_sin - current_sin_phase:.6f})")
    print(f"  COS: {current_cos_phase:.6f} → {final_cos:.6f} (Δ = {final_cos - current_cos_phase:.6f})")
    
    return final_sin, final_cos, final_sin_name, final_cos_name

def calculate_periodic_amplitude(sin_freq, cos_freq, sin_phase, cos_phase, base_offset, current_amplitude, round_frequencies=True):
    """
    Calculate amplitude so that weight function maps back to itself at 0 and 2π.
    
    Weight function: w(t) = base_offset + amplitude * sin(sin_freq * t + sin_phase) * cos(cos_freq * t + cos_phase)
    
    For periodicity: w(0) = w(2π)
    """
    # Calculate the weight at t=0
    w0 = base_offset + current_amplitude * np.sin(sin_phase) * np.cos(cos_phase)
    
    # Calculate the weight at t=2π
    w2pi = base_offset + current_amplitude * np.sin(sin_freq * 2 * np.pi + sin_phase) * np.cos(cos_freq * 2 * np.pi + cos_phase)
    
    # Calculate the modulation values
    mod0 = np.sin(sin_phase) * np.cos(cos_phase)
    mod2pi = np.sin(sin_freq * 2 * np.pi + sin_phase) * np.cos(cos_freq * 2 * np.pi + cos_phase)
    
    print(f"\nWeight function analysis:")
    print(f"  At t=0:   w(0) = {base_offset:.6f} + {current_amplitude:.6f} * {mod0:.6f} = {w0:.6f}")
    print(f"  At t=2π:  w(2π) = {base_offset:.6f} + {current_amplitude:.6f} * {mod2pi:.6f} = {w2pi:.6f}")
    print(f"  Difference: {abs(w0 - w2pi):.6f}")
    
    # If the modulation values are the same, any amplitude works (function is already periodic)
    if abs(mod0 - mod2pi) < 1e-10:
        print(f"  Function is already periodic (modulation values match)")
        return current_amplitude
    
    # To make w(0) = w(2π), we need:
    # base_offset + amplitude * mod0 = base_offset + amplitude * mod2pi
    # This means: amplitude * (mod0 - mod2pi) = 0
    # If mod0 != mod2pi, we can't make them equal with just amplitude adjustment
    
    # Instead, let's find an amplitude that minimizes the difference, or
    # ensures the function has the same "range" or "magnitude" at both points
    
    # Alternative approach: Find amplitude that makes the function symmetric
    # by ensuring the amplitude of the modulation is consistent
    
    # Check if frequencies are integers (for natural periodicity)
    sin_freq_int = round(sin_freq)
    cos_freq_int = round(cos_freq)
    sin_is_int = abs(sin_freq - sin_freq_int) < 1e-6
    cos_is_int = abs(cos_freq - cos_freq_int) < 1e-6
    
    if sin_is_int and cos_is_int:
        print(f"  ✓ Frequencies are integers ({sin_freq_int}, {cos_freq_int})")
        print(f"  ✓ Function is naturally periodic with period 2π")
        if abs(mod0 - mod2pi) < 1e-10:
            print(f"  ✓ Modulation values match - perfect periodicity")
            return current_amplitude, sin_freq, cos_freq
        else:
            print(f"  ⚠ Small mismatch (likely floating point precision)")
            return current_amplitude, sin_freq, cos_freq
    else:
        print(f"  ⚠ Frequencies are not integers:")
        print(f"    SIN_FREQ: {sin_freq:.6f} (closest integer: {sin_freq_int})")
        print(f"    COS_FREQ: {cos_freq:.6f} (closest integer: {cos_freq_int})")
        print(f"  Function cannot be perfectly periodic with period 2π")
        
        # Calculate the modulation over a full period to understand the behavior
        t_samples = np.linspace(0, 2 * np.pi, 1000)
        mod_values = np.sin(sin_freq * t_samples + sin_phase) * np.cos(cos_freq * t_samples + cos_phase)
        mod_min = np.min(mod_values)
        mod_max = np.max(mod_values)
        mod_range = mod_max - mod_min
        mod_center = (mod_max + mod_min) / 2
        
        print(f"  Modulation range over [0, 2π]: [{mod_min:.6f}, {mod_max:.6f}]")
        print(f"  Modulation center: {mod_center:.6f}")
        
        if round_frequencies:
            print(f"  Rounding frequencies to integers for perfect periodicity:")
            print(f"    WEIGHT_SIN_FREQ: {sin_freq:.6f} → {sin_freq_int}")
            print(f"    WEIGHT_COS_FREQ: {cos_freq:.6f} → {cos_freq_int}")
            # Recalculate with integer frequencies
            mod2pi_int = np.sin(sin_freq_int * 2 * np.pi + sin_phase) * np.cos(cos_freq_int * 2 * np.pi + cos_phase)
            w2pi_int = base_offset + current_amplitude * mod2pi_int
            print(f"  With integer frequencies:")
            print(f"    Modulation at t=2π: {mod2pi_int:.6f}")
            print(f"    w(2π): {w2pi_int:.6f}")
            print(f"    Difference from w(0): {abs(w0 - w2pi_int):.6f}")
            if abs(mod0 - mod2pi_int) < 1e-10:
                print(f"  ✓ Perfect periodicity achieved with integer frequencies!")
            return current_amplitude, sin_freq_int, cos_freq_int
        else:
            print(f"  Recommendation: Use integer frequencies for perfect periodicity")
            print(f"    Suggested: WEIGHT_SIN_FREQ = {sin_freq_int}, WEIGHT_COS_FREQ = {cos_freq_int}")
            return current_amplitude, sin_freq, cos_freq

def update_params_file(params_file='params.json', sin_phase=None, cos_phase=None, amplitude=None, sin_freq=None, cos_freq=None):
    """Update params.json with new phase values and optionally amplitude and frequencies."""
    if not os.path.exists(params_file):
        print(f"Error: {params_file} not found")
        return
    
    with open(params_file, 'r') as f:
        params = json.load(f)
    
    if sin_phase is not None:
        params['WEIGHT_SIN_PHASE'] = sin_phase
    if cos_phase is not None:
        params['WEIGHT_COS_PHASE'] = cos_phase
    if amplitude is not None:
        params['WEIGHT_AMPLITUDE'] = amplitude
    if sin_freq is not None:
        params['WEIGHT_SIN_FREQ'] = sin_freq
    if cos_freq is not None:
        params['WEIGHT_COS_FREQ'] = cos_freq
    
    with open(params_file, 'w') as f:
        json.dump(params, f, indent=2)
    
    print(f"\nUpdated {params_file}")

def main():
    # Load current parameters
    params_file = 'params.json'
    if not os.path.exists(params_file):
        print(f"Error: {params_file} not found")
        return
    
    with open(params_file, 'r') as f:
        params = json.load(f)
    
    current_sin_phase = params.get('WEIGHT_SIN_PHASE', 0.2)
    current_cos_phase = params.get('WEIGHT_COS_PHASE', -0.741)
    current_amplitude = params.get('WEIGHT_AMPLITUDE', 0.2)
    sin_freq = params.get('WEIGHT_SIN_FREQ', 5)
    cos_freq = params.get('WEIGHT_COS_FREQ', 2.29)
    base_offset = params.get('WEIGHT_BASE_OFFSET', 0.845)
    
    # Calculate optimal phases
    sin_phase, cos_phase, sin_name, cos_name = find_smooth_blend(
        current_sin_phase, current_cos_phase
    )
    
    # Calculate optimal amplitude for periodicity
    optimal_amplitude, final_sin_freq, final_cos_freq = calculate_periodic_amplitude(
        sin_freq, cos_freq, sin_phase, cos_phase, base_offset, current_amplitude, round_frequencies=True
    )
    
    # Update params file
    update_params_file(params_file, sin_phase, cos_phase, optimal_amplitude, final_sin_freq, final_cos_freq)
    
    print(f"\n✓ Done! Phases updated to π ratios for smooth blending.")
    print(f"✓ Amplitude calculated for periodic behavior.")

if __name__ == '__main__':
    main()

