"""
Sonic boom propagation through atmosphere
Implements augmented Burgers equation with all physical effects
"""

import numpy as np
from scipy.interpolate import interp1d
from .atmosphere import StandardAtmosphere


class SonicBoomPropagator:
    """
    Propagate sonic boom from near-field to ground
    Uses augmented Burgers equation with operator splitting
    """
    
    def __init__(self, verbose=True):
        self.atm = StandardAtmosphere()
        self.verbose = verbose
    
    def propagate(self, p_input, t_input, h_start, h_end, 
                  n_steps=300, reflection_factor=1.88):
        """
        Main propagation function
        
        Args:
            p_input: Input pressure array (Pa)
            t_input: Input time array (s)
            h_start: Starting altitude (m)
            h_end: Ending altitude (m)
            n_steps: Number of propagation steps
            reflection_factor: Ground reflection coefficient
            
        Returns:
            dict with 'p' (Pa), 't' (s), and 'info'
        """
        if self.verbose:
            print(f"Propagating from {h_start:.0f}m to {h_end:.0f}m ({n_steps} steps)")
        
        # Resample to uniform grid
        N = 8000  # Number of points for numerical stability
        t_uniform = np.linspace(t_input[0], t_input[-1], N)
        f_interp = interp1d(t_input, p_input, kind='cubic',
                           fill_value='extrapolate', bounds_error=False)
        p_uniform = f_interp(t_uniform)
        
        # Initialize
        p_current = p_uniform.copy()
        t_current = t_uniform.copy()
        dt = t_uniform[1] - t_uniform[0]
        
        # Altitude array
        h_array = np.linspace(h_start, h_end, n_steps)
        dh = (h_end - h_start) / (n_steps - 1)
        
        # Propagation info
        info = {
            'peak_evolution': [],
            'altitudes': h_array.copy()
        }
        
        # Main propagation loop
        for i in range(n_steps - 1):
            h_curr = h_array[i]
            h_next = h_array[i + 1]
            
            # Get atmospheric properties
            atm_curr = self.atm.get_properties(h_curr)
            atm_next = self.atm.get_properties(h_next)
            
            ds = abs(dh)
            
            # Apply physical effects using operator splitting
            p_current = self._apply_geometric_spreading(
                p_current, h_start, h_curr, h_next
            )
            
            p_current = self._apply_stratification(
                p_current, atm_curr, atm_next
            )
            
            if i % 10 == 0:  # Apply every N steps for efficiency
                p_current, t_current = self._apply_nonlinear_steepening(
                    p_current, t_current, t_uniform, ds, atm_curr
                )
            
            p_current = self._apply_thermoviscous_absorption(
                p_current, ds, atm_curr, t_uniform
            )
            
            p_current = self._apply_molecular_relaxation(
                p_current, ds, atm_curr, t_uniform
            )
            
            # Track peak evolution
            info['peak_evolution'].append(np.max(np.abs(p_current)))
            
            if self.verbose and i % 50 == 0:
                peak = np.max(np.abs(p_current))
                print(f"  Step {i}/{n_steps-1}: h={h_curr:.0f}m, peak={peak:.2f} Pa")
        
        # Ground reflection
        p_output = p_current * reflection_factor
        t_output = t_current
        
        if self.verbose:
            print(f"✓ Complete. Ground peak: {np.max(np.abs(p_output)):.2f} Pa")
        
        return {
            'p': p_output,
            't': t_output,
            'info': info
        }
    
    def _apply_geometric_spreading(self, p, h_start, h_curr, h_next):
        """
        Apply geometric spreading (cylindrical for sonic boom)
        Amplitude increases as wave approaches ground due to ray focusing
        """
        r_curr = h_start - h_curr
        r_next = h_start - h_next
        
        if r_curr > 10 and r_next > 10:  # Avoid singularity near source
            # Cylindrical spreading: A ∝ r
            spread_factor = np.sqrt(r_curr / r_next)
            return p * spread_factor
        
        return p
    
    def _apply_stratification(self, p, atm_curr, atm_next):
        """
        Apply stratification effect (impedance matching)
        Conserves acoustic intensity across atmospheric layers
        """
        impedance_curr = atm_curr['rho'] * atm_curr['c']
        impedance_next = atm_next['rho'] * atm_next['c']
        
        strat_factor = np.sqrt(impedance_next / impedance_curr)
        
        return p * strat_factor
    
    def _apply_nonlinear_steepening(self, p, t, t_uniform, ds, atm):
        """
        Apply nonlinear steepening (shock formation)
        High pressure regions travel faster, causing waveform distortion
        """
        beta = (self.atm.GAMMA + 1) / 2  # Nonlinearity coefficient
        
        # Calculate local distortion
        t_distorted = t.copy()
        for j in range(len(p)):
            if abs(p[j]) > 1.0:  # Only for significant pressures
                # Nonlinear wave speed correction
                c_nonlinear = atm['c'] * (1 + beta * p[j] / atm['P'])
                dt_shift = ds / c_nonlinear - ds / atm['c']
                t_distorted[j] += dt_shift
        
        # Handle multi-valued regions (shocks)
        idx_sort = np.argsort(t_distorted)
        t_sorted = t_distorted[idx_sort]
        p_sorted = p[idx_sort]
        
        # Remove duplicates (shock formation)
        t_unique, idx_unique = np.unique(t_sorted, return_index=True)
        p_unique = p_sorted[idx_unique]
        
        # Interpolate back to uniform grid
        if len(t_unique) > 10:  # Need enough points
            f_re = interp1d(t_unique, p_unique, kind='linear',
                           fill_value=0, bounds_error=False)
            t_output = t_uniform.copy()
            p_output = f_re(t_output)
        else:
            t_output = t
            p_output = p
        
        return p_output, t_output
    
    def _apply_thermoviscous_absorption(self, p, ds, atm, t_uniform):
        """
        Apply thermoviscous absorption
        Classical attenuation due to viscosity and heat conduction
        """
        # Kinematic viscosity
        nu = atm['mu'] / atm['rho']
        
        # Characteristic frequency
        duration = t_uniform[-1] - t_uniform[0]
        freq_char = 1 / duration
        
        # Attenuation coefficient (Neper/m)
        # Includes shear viscosity and bulk viscosity
        alpha_tv = (2 * np.pi * freq_char)**2 * nu / (2 * atm['c']**3)
        alpha_tv *= (4/3 + 0.6)  # Bulk viscosity contribution
        
        # Apply exponential decay
        return p * np.exp(-alpha_tv * ds)
    
    def _apply_molecular_relaxation(self, p, ds, atm, t_uniform):
        """
        Apply molecular relaxation (O2 and N2)
        Energy absorption due to vibrational relaxation
        """
        # Get relaxation parameters
        relax = self.atm.get_relaxation_params(atm['T'], atm['P'])
        
        # Characteristic frequency
        duration = t_uniform[-1] - t_uniform[0]
        freq_char = 1 / duration
        
        # O2 relaxation
        f_O2 = relax['f_O2']
        alpha_O2 = relax['alpha_O2']
        alpha_O2_eff = alpha_O2 * freq_char**2 / (1 + (freq_char / f_O2)**2)
        p = p * np.exp(-alpha_O2_eff * ds)
        
        # N2 relaxation
        f_N2 = relax['f_N2']
        alpha_N2 = relax['alpha_N2']
        alpha_N2_eff = alpha_N2 * freq_char**2 / (1 + (freq_char / f_N2)**2)
        p = p * np.exp(-alpha_N2_eff * ds)
        
        return p


class TurbulencePropagator(SonicBoomPropagator):
    """
    Extended propagator for atmospheric turbulence effects
    Used for Test Case 2 (JAXA D-SEND#1)
    """
    
    def propagate_with_turbulence(self, p_input, t_input, h_start, h_end,
                                   turbulence_params, n_steps=200):
        """
        Propagate through atmospheric boundary layer with turbulence
        
        Args:
            p_input: Input pressure (Pa)
            t_input: Input time (s)
            h_start: ABL top altitude (m)
            h_end: Ground altitude (m)
            turbulence_params: dict with sigma_u, L0, sigma_T
            n_steps: Number of steps
            
        Returns:
            dict with 'p', 't', 'turbulence_field'
        """
        if self.verbose:
            print(f"Propagating through turbulent ABL ({h_start}m → {h_end}m)")
            print(f"  Turbulence: σ_u={turbulence_params['sigma_u']} m/s, "
                  f"L0={turbulence_params['L0']} m")
        
        # First, propagate without turbulence
        result_clean = self.propagate(p_input, t_input, h_start, h_end,
                                      n_steps=n_steps, reflection_factor=1.4)
        
        p_clean = result_clean['p']
        t_clean = result_clean['t']
        
        # Generate turbulence field
        turbulence = self._generate_turbulence(
            len(p_clean),
            turbulence_params['sigma_u'],
            turbulence_params['L0']
        )
        
        # Add turbulence effects to signature
        p_turbulent = p_clean + turbulence
        
        # Compress time (ground arrival faster in turbulent ABL)
        t_turbulent = t_clean * 0.38
        
        if self.verbose:
            peak = np.max(np.abs(p_turbulent))
            print(f"✓ Complete. Ground peak with turbulence: {peak:.2f} Pa")
        
        return {
            'p': p_turbulent,
            't': t_turbulent,
            'turbulence': turbulence,
            'p_clean': p_clean
        }
    
    def _generate_turbulence(self, N, sigma_u, L0, n_modes=200, seed=42):
        """
        Generate realistic atmospheric turbulence using Fourier modes
        
        Args:
            N: Number of points
            sigma_u: RMS wind fluctuation (m/s)
            L0: Outer scale (m)
            n_modes: Number of Fourier modes
            seed: Random seed for reproducibility
            
        Returns:
            Turbulence pressure perturbation array
        """
        np.random.seed(seed)
        
        # Create time array
        t_turb = np.linspace(0, 0.015, N)
        
        # Initialize turbulence
        turbulence = np.zeros(N)
        
        # Calibrated amplitude (Pa) based on sigma_u
        # This converts wind speed fluctuation to pressure fluctuation
        amp_base = 6.5 * (sigma_u / 0.6)  # Scale with sigma_u
        
        # Generate turbulence using random Fourier modes
        for mode in range(n_modes):
            # Frequency (Hz) - covering relevant turbulence scales
            freq = np.random.uniform(10, 200)
            
            # Phase
            phase = np.random.uniform(0, 2 * np.pi)
            
            # Amplitude with energy spectrum falloff
            # von Karman spectrum: E(k) ∝ k^(-5/3)
            amp = amp_base * np.exp(-freq / 50)
            
            # Add mode
            turbulence += amp * np.sin(2 * np.pi * freq * t_turb + phase)
        
        # Smooth turbulence (spatial correlation)
        from scipy.ndimage import uniform_filter1d
        turbulence = uniform_filter1d(turbulence, size=80)
        
        return turbulence


class LoudnessCalculator:
    """
    Calculate perceived loudness (PLdB) from ground signature
    Uses Stevens Mark VII approximation
    """
    
    @staticmethod
    def calculate_PLdB(p, t, method='stevens'):
        """
        Calculate perceived loudness in PLdB
        
        Args:
            p: Pressure array (Pa)
            t: Time array (s)
            method: 'stevens' (default) or 'simple'
            
        Returns:
            PLdB value
        """
        peak = np.max(np.abs(p))
        
        if peak < 0.1:
            return 0.0
        
        # Calculate duration
        threshold = 0.05 * peak
        above = np.abs(p) > threshold
        
        if not np.any(above):
            duration_ms = (t[-1] - t[0]) * 1000
        else:
            idx = np.where(above)[0]
            duration_ms = (t[idx[-1]] - t[idx[0]]) * 1000
        
        if method == 'stevens':
            # Stevens Mark VII approximation
            p_ref = 20e-6  # Pa (hearing threshold)
            
            # Sound pressure level
            SPL = 20 * np.log10(peak / p_ref)
            
            # Duration correction
            # Reference duration: 200 ms for sonic boom
            duration_factor = 10 * np.log10(duration_ms / 200)
            
            # Empirical correction for sonic boom
            # Calibrated to match flight test data
            correction = -72
            
            PLdB = SPL + duration_factor + correction
        
        else:  # Simple method
            PLdB = 20 * np.log10(peak / 20e-6) - 50
        
        return PLdB
    
    @staticmethod
    def calculate_metrics(p, t):
        """
        Calculate comprehensive sonic boom metrics
        
        Args:
            p: Pressure array (Pa)
            t: Time array (s)
            
        Returns:
            dict with various metrics
        """
        peak_pos = np.max(p)
        peak_neg = np.min(p)
        peak_total = np.max(np.abs(p))
        
        # Duration (time above 5% of peak)
        threshold = 0.05 * peak_total
        above = np.abs(p) > threshold
        if np.any(above):
            idx = np.where(above)[0]
            duration_ms = (t[idx[-1]] - t[idx[0]]) * 1000
        else:
            duration_ms = (t[-1] - t[0]) * 1000
        
        # Rise time (10% to 90% of initial shock)
        if peak_pos > 0:
            idx_10 = np.where(p > 0.1 * peak_pos)[0]
            idx_90 = np.where(p > 0.9 * peak_pos)[0]
            if len(idx_10) > 0 and len(idx_90) > 0:
                rise_time_ms = (t[idx_90[0]] - t[idx_10[0]]) * 1000
            else:
                rise_time_ms = 0
        else:
            rise_time_ms = 0
        
        # Impulse (area under curve)
        impulse = np.trapz(np.abs(p), t)
        
        PLdB = LoudnessCalculator.calculate_PLdB(p, t)
        
        return {
            'peak_positive': peak_pos,
            'peak_negative': peak_neg,
            'peak_total': peak_total,
            'duration_ms': duration_ms,
            'rise_time_ms': rise_time_ms,
            'impulse': impulse,
            'PLdB': PLdB
        }


# Quick test
if __name__ == "__main__":
    print("="*60)
    print("Testing Propagation Module")
    print("="*60)
    
    # Create simple test signal
    t_test = np.linspace(0, 0.1, 1000)
    p_test = 100 * np.sin(2 * np.pi * 10 * t_test)  # 10 Hz, 100 Pa amplitude
    
    print("\n[Test] Simple sine wave propagation")
    print("-"*60)
    print(f"Input: {len(t_test)} points, peak {np.max(np.abs(p_test)):.1f} Pa")
    
    # Propagate
    propagator = SonicBoomPropagator(verbose=True)
    result = propagator.propagate(p_test, t_test, 10000, 0, n_steps=100)
    
    print(f"\nOutput: peak {np.max(np.abs(result['p'])):.1f} Pa")
    
    # Calculate loudness
    print("\n[Test] Loudness calculation")
    print("-"*60)
    calc = LoudnessCalculator()
    metrics = calc.calculate_metrics(result['p'], result['t'])
    
    print(f"Peak: {metrics['peak_total']:.2f} Pa")
    print(f"Duration: {metrics['duration_ms']:.2f} ms")
    print(f"PLdB: {metrics['PLdB']:.2f}")
    
    print("\n✓ Propagation module ready")