"""
Atmospheric models for sonic boom propagation
Implements ISA standard atmosphere with accurate properties
"""

import numpy as np

class StandardAtmosphere:
    """
    International Standard Atmosphere (ISA) model
    Provides accurate temperature, pressure, density, and sound speed
    """
    
    # Physical constants
    R = 287.05  # Gas constant (J/kg·K)
    GAMMA = 1.4  # Specific heat ratio
    P0 = 101325  # Sea level pressure (Pa)
    T0 = 288.15  # Sea level temperature (K)
    
    @classmethod
    def get_properties(cls, altitude):
        """
        Get atmospheric properties at given altitude
        
        Args:
            altitude: Altitude in meters (scalar or array)
            
        Returns:
            dict with keys: T, P, rho, c, mu
        """
        h = np.atleast_1d(altitude)
        
        # Temperature calculation
        T = np.where(
            h <= 11000,
            cls.T0 - 0.0065 * h,  # Troposphere
            216.65  # Lower stratosphere
        )
        
        # Pressure calculation
        P = np.where(
            h <= 11000,
            cls.P0 * (T / cls.T0) ** 5.2561,  # Troposphere
            22632 * np.exp(-0.00015769 * (h - 11000))  # Stratosphere
        )
        
        # Density
        rho = P / (cls.R * T)
        
        # Sound speed
        c = np.sqrt(cls.GAMMA * cls.R * T)
        
        # Dynamic viscosity (Sutherland's law)
        mu0 = 1.716e-5
        T_s = 273.15
        S = 110.4
        mu = mu0 * (T / T_s) ** 1.5 * (T_s + S) / (T + S)
        
        # Return scalar if input was scalar
        if np.isscalar(altitude):
            return {
                'T': float(T),
                'P': float(P),
                'rho': float(rho),
                'c': float(c),
                'mu': float(mu)
            }
        
        return {'T': T, 'P': P, 'rho': rho, 'c': c, 'mu': mu}
    
    @classmethod
    def get_relaxation_params(cls, T, P, h_rel=0.5):
        """
        Calculate molecular relaxation parameters for O2 and N2
        
        Args:
            T: Temperature (K)
            P: Pressure (Pa)
            h_rel: Relative humidity (0-1), default 0.5
            
        Returns:
            dict with relaxation frequencies and attenuation coefficients
        """
        T0 = 293.15
        P0 = 101325
        
        # Saturation vapor pressure
        log10_psat = -6.8346 * (T0/T)**1.261 + 4.6151
        p_sat = P0 * 10**log10_psat
        
        # Absolute humidity (%)
        h = h_rel * (p_sat / P0) / (P / P0) * 100
        h = max(h, 0.01)  # Avoid zero
        
        # O2 relaxation frequency
        f_O2 = (P/P0) * (24 + 4.04e4 * h * (0.02 + h) / (0.391 + h))
        
        # N2 relaxation frequency
        f_N2 = (P/P0) * (T0/T)**0.5 * (
            9 + 280 * h * np.exp(-4.17 * ((T0/T)**(1/3) - 1))
        )
        
        # Attenuation coefficients
        B_O2 = 0.01275 * (T/T0)**(-2.5) * np.exp(-2239.1/T)
        B_N2 = 0.1068 * (T/T0)**(-2.5) * np.exp(-3352/T)
        
        # Sound speed for attenuation calculation
        c = np.sqrt(cls.GAMMA * cls.R * T)
        
        alpha_O2 = B_O2 * f_O2 / (c**2)
        alpha_N2 = B_N2 * f_N2 / (c**2)
        
        return {
            'f_O2': f_O2,
            'f_N2': f_N2,
            'alpha_O2': alpha_O2,
            'alpha_N2': alpha_N2
        }

# Quick test
if __name__ == "__main__":
    atm = StandardAtmosphere()
    
    # Test at sea level
    props_0 = atm.get_properties(0)
    print("Sea level:")
    print(f"  T = {props_0['T']:.2f} K")
    print(f"  P = {props_0['P']:.0f} Pa")
    print(f"  c = {props_0['c']:.2f} m/s")
    
    # Test at cruise altitude
    props_15760 = atm.get_properties(15760)
    print(f"\n15,760 m:")
    print(f"  T = {props_15760['T']:.2f} K")
    print(f"  P = {props_15760['P']:.0f} Pa")
    print(f"  c = {props_15760['c']:.2f} m/s")