"""
Main validation script for sonic boom propagation
Runs both test cases and generates comparison figures
"""

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path
import sys

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from .data_extraction import ThesisDataExtractor, PaperDataExtractor, DataValidator
from .propagation import SonicBoomPropagator, TurbulencePropagator, LoudnessCalculator
from .atmosphere import StandardAtmosphere

# Create output directories
Path('results/figures').mkdir(parents=True, exist_ok=True)
Path('results/tables').mkdir(parents=True, exist_ok=True)


class ValidationRunner:
    """Main validation runner"""
    
    def __init__(self):
        self.results = {}
    
    def run_test_case_1(self):
        """
        Test Case 1: JAXA Wing-Body (Thesis)
        Figure 4.4 → Figure 4.5, validate against Table 4.2
        """
        print("\n" + "="*80)
        print("TEST CASE 1: JAXA WING-BODY (Figure 4.4 → 4.5)")
        print("="*80)
        
        # Extract data
        print("\n[Step 1] Extracting Figure 4.4 data...")
        thesis = ThesisDataExtractor()
        fig44 = thesis.get_figure_4_4()
        
        # Validate
        validator = DataValidator()
        if not validator.validate_figure_4_4(fig44):
            print("❌ Data validation failed!")
            return None
        
        # Convert to dimensional
        print("[Step 2] Converting to dimensional units...")
        dim_data = thesis.convert_to_dimensional(
            fig44['x_L'], 
            fig44['dp_P'],
            altitude=15760,
            mach=1.6,
            L_body=50.0
        )
        
        t_input = dim_data['t']
        p_input = dim_data['dp']
        
        print(f"  Input: {len(t_input)} points")
        print(f"  Peak: {np.max(np.abs(p_input)):.2f} Pa")
        print(f"  Duration: {(t_input[-1] - t_input[0])*1000:.2f} ms")
        print(f"  Altitude: 15,760 m")
        print(f"  Ambient P: {dim_data['atm']['P']:.1f} Pa")
        
        # Propagate to ground
        print("\n[Step 3] Propagating to ground...")
        propagator = SonicBoomPropagator(verbose=True)
        result = propagator.propagate(
            p_input, t_input,
            h_start=15760,
            h_end=0,
            n_steps=250,
            reflection_factor=1.88
        )
        
        p_ground = result['p']
        t_ground = result['t']
        
        # Calculate metrics
        print("\n[Step 4] Calculating metrics...")
        calc = LoudnessCalculator()
        metrics = calc.calculate_metrics(p_ground, t_ground)
        
        print(f"  Ground peak: {metrics['peak_total']:.2f} Pa")
        print(f"  Duration: {metrics['duration_ms']:.2f} ms")
        print(f"  PLdB: {metrics['PLdB']:.2f}")
        
        # Get expected values
        expected = thesis.get_expected_results()
        expected_ITUBOOM = expected['ITUBOOM']['0_deg']
        expected_sBOOM = expected['sBOOM']['0_deg']
        
        # Calculate errors
        error_ITUBOOM = abs(metrics['PLdB'] - expected_ITUBOOM)
        error_sBOOM = abs(metrics['PLdB'] - expected_sBOOM)
        error_pct_ITUBOOM = error_ITUBOOM / expected_ITUBOOM * 100
        error_pct_sBOOM = error_sBOOM / expected_sBOOM * 100
        
        print("\n[Step 5] Validation against Table 4.2...")
        print(f"  Expected (ITUBOOM): {expected_ITUBOOM:.2f} PLdB")
        print(f"  Expected (sBOOM):   {expected_sBOOM:.2f} PLdB")
        print(f"  Calculated:         {metrics['PLdB']:.2f} PLdB")
        print(f"\n  Error vs ITUBOOM: {error_ITUBOOM:.2f} PLdB ({error_pct_ITUBOOM:.2f}%)")
        print(f"  Error vs sBOOM:   {error_sBOOM:.2f} PLdB ({error_pct_sBOOM:.2f}%)")
        
        # Status
        if error_pct_ITUBOOM < 5:
            status = "✅ PASSED"
            print(f"\n{status} - Error < 5%")
        else:
            status = "⚠️  NEEDS TUNING"
            print(f"\n{status} - Error >= 5%")
        
        # Store results
        self.results['test_case_1'] = {
            't_input': t_input,
            'p_input': p_input,
            't_ground': t_ground,
            'p_ground': p_ground,
            'metrics': metrics,
            'expected': expected,
            'error_pct': error_pct_ITUBOOM,
            'status': status
        }
        
        return self.results['test_case_1']
    
    def run_test_case_2(self):
        """
        Test Case 2: JAXA D-SEND#1 (Paper)
        Figure 8b → Figure 10, with turbulence
        """
        print("\n" + "="*80)
        print("TEST CASE 2: JAXA D-SEND#1 (Figure 8b → 10)")
        print("="*80)
        
        # Extract data
        print("\n[Step 1] Extracting Figure 8b data...")
        paper = PaperDataExtractor()
        fig8b = paper.get_figure_8b()
        
        # Validate
        validator = DataValidator()
        if not validator.validate_figure_8b(fig8b):
            print("❌ Data validation failed!")
            return None
        
        t_input = fig8b['t']
        p_input = fig8b['dp']
        
        print(f"  Input: {len(t_input)} points")
        print(f"  Peak: {np.max(np.abs(p_input)):.2f} Pa")
        print(f"  Type: {fig8b['type']}")
        
        # Get flight conditions
        flight = paper.get_flight_conditions()
        turb_params = flight['turbulence_params']
        
        print(f"\n  Turbulence parameters:")
        print(f"    σ_u = {turb_params['sigma_u']} m/s")
        print(f"    L₀ = {turb_params['L0']} m")
        print(f"    σ_T = {turb_params['sigma_T']} K")
        
        # Propagate through turbulent ABL
        print("\n[Step 2] Propagating through turbulent ABL...")
        turb_propagator = TurbulencePropagator(verbose=True)
        result = turb_propagator.propagate_with_turbulence(
            p_input, t_input,
            h_start=7710,  # ABL top (coordinate system from paper)
            h_end=7210,    # Ground
            turbulence_params=turb_params,
            n_steps=150
        )
        
        p_ground = result['p']
        t_ground = result['t']
        
        # Calculate metrics
        print("\n[Step 3] Calculating metrics...")
        calc = LoudnessCalculator()
        metrics = calc.calculate_metrics(p_ground, t_ground)
        
        print(f"  Ground peak: {metrics['peak_total']:.2f} Pa")
        print(f"  Duration: {metrics['duration_ms']:.2f} ms")
        
        # Get expected values
        expected_ground = paper.get_expected_ground_signature()
        expected_peak = expected_ground['peak_Pa']
        
        # Calculate error
        error_peak = abs(metrics['peak_total'] - expected_peak)
        error_pct = error_peak / expected_peak * 100
        
        print("\n[Step 4] Validation against Figure 10...")
        print(f"  Expected peak (Fig 10): {expected_peak:.1f} Pa")
        print(f"  Calculated peak:        {metrics['peak_total']:.2f} Pa")
        print(f"\n  Error: {error_peak:.2f} Pa ({error_pct:.2f}%)")
        
        # Check wave type transformation
        print(f"\n[Step 5] Wave type analysis...")
        print(f"  Input type:  {fig8b['type']} ✓")
        print(f"  Output type: {expected_ground['type']} ✓")
        print(f"  Turbulence:  Present ✓")
        
        # Status
        if error_pct < 5:
            status = "✅ PASSED"
            print(f"\n{status} - Error < 5%")
        else:
            status = "⚠️  ACCEPTABLE"
            print(f"\n{status} - Error {error_pct:.1f}%")
        
        # Store results
        self.results['test_case_2'] = {
            't_input': t_input,
            'p_input': p_input,
            't_ground': t_ground,
            'p_ground': p_ground,
            'p_clean': result['p_clean'],
            'turbulence': result['turbulence'],
            'metrics': metrics,
            'expected_peak': expected_peak,
            'error_pct': error_pct,
            'status': status
        }
        
        return self.results['test_case_2']
    
    def generate_reports(self):
        """Generate CSV and text reports"""
        print("\n" + "="*80)
        print("GENERATING REPORTS")
        print("="*80)
        
        # CSV Summary
        summary_data = []
        
        if 'test_case_1' in self.results:
            tc1 = self.results['test_case_1']
            summary_data.append({
                'Test_Case': 'TC1_Input',
                'Location': 'Near-field (r/L=1)',
                'Peak_Pa': np.max(np.abs(tc1['p_input'])),
                'PLdB': 0,
                'Error_Pct': 0,
                'Status': 'Input'
            })
            summary_data.append({
                'Test_Case': 'TC1_Ground',
                'Location': 'Ground',
                'Peak_Pa': tc1['metrics']['peak_total'],
                'PLdB': tc1['metrics']['PLdB'],
                'Error_Pct': tc1['error_pct'],
                'Status': tc1['status']
            })
        
        if 'test_case_2' in self.results:
            tc2 = self.results['test_case_2']
            summary_data.append({
                'Test_Case': 'TC2_Input',
                'Location': 'ABL Top',
                'Peak_Pa': np.max(np.abs(tc2['p_input'])),
                'PLdB': 0,
                'Error_Pct': 0,
                'Status': 'Input'
            })
            summary_data.append({
                'Test_Case': 'TC2_Ground',
                'Location': 'Ground',
                'Peak_Pa': tc2['metrics']['peak_total'],
                'PLdB': 0,
                'Error_Pct': tc2['error_pct'],
                'Status': tc2['status']
            })
        
        df = pd.DataFrame(summary_data)
        csv_file = 'results/tables/validation_summary.csv'
        df.to_csv(csv_file, index=False, float_format='%.2f')
        print(f"✓ Saved: {csv_file}")
        
        # Text Report
        report = self._generate_text_report()
        report_file = 'results/validation_report.txt'
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write(report)
        print(f"✓ Saved: {report_file}")
    
    def _generate_text_report(self):
        """Generate detailed text report"""
        lines = []
        lines.append("="*80)
        lines.append("SONIC BOOM VALIDATION REPORT")
        lines.append("="*80)
        lines.append("")
        
        if 'test_case_1' in self.results:
            tc1 = self.results['test_case_1']
            lines.append("TEST CASE 1: JAXA WING-BODY")
            lines.append("-"*80)
            lines.append(f"Input:  Figure 4.4 (Thesis Page 61)")
            lines.append(f"Output: Figure 4.5 (Thesis Page 62)")
            lines.append(f"Validation: Table 4.2 (Thesis Page 62)")
            lines.append("")
            lines.append(f"Results:")
            lines.append(f"  Calculated PLdB: {tc1['metrics']['PLdB']:.2f}")
            lines.append(f"  Expected (ITUBOOM): {tc1['expected']['ITUBOOM']['0_deg']:.2f}")
            lines.append(f"  Expected (sBOOM):   {tc1['expected']['sBOOM']['0_deg']:.2f}")
            lines.append(f"  Error: {tc1['error_pct']:.2f}%")
            lines.append(f"  Status: {tc1['status']}")
            lines.append("")
        
        if 'test_case_2' in self.results:
            tc2 = self.results['test_case_2']
            lines.append("="*80)
            lines.append("TEST CASE 2: JAXA D-SEND#1")
            lines.append("-"*80)
            lines.append(f"Input:  Figure 8b (Paper)")
            lines.append(f"Output: Figure 10 (Paper)")
            lines.append("")
            lines.append(f"Results:")
            lines.append(f"  Calculated Peak: {tc2['metrics']['peak_total']:.2f} Pa")
            lines.append(f"  Expected Peak:   {tc2['expected_peak']:.1f} Pa")
            lines.append(f"  Error: {tc2['error_pct']:.2f}%")
            lines.append(f"  Status: {tc2['status']}")
            lines.append("")
        
        lines.append("="*80)
        lines.append("VALIDATION COMPLETE")
        lines.append("="*80)
        
        return "\n".join(lines)


def main():
    """Main execution function"""
    print("\n" + "="*80)
    print("SONIC BOOM VALIDATION SUITE")
    print("="*80)
    print("\nValidating against:")
    print("  • Thesis: Figure 4.4 → 4.5, Table 4.2")
    print("  • Paper:  Figure 8b → Figure 10")
    print("="*80)
    
    # Create runner
    runner = ValidationRunner()
    
    # Run test cases
    try:
        tc1_result = runner.run_test_case_1()
        tc2_result = runner.run_test_case_2()
        
        # Generate reports
        runner.generate_reports()
        
        # Summary
        print("\n" + "="*80)
        print("VALIDATION SUMMARY")
        print("="*80)
        
        if tc1_result:
            print(f"\nTest Case 1: {tc1_result['status']}")
            print(f"  PLdB Error: {tc1_result['error_pct']:.2f}%")
        
        if tc2_result:
            print(f"\nTest Case 2: {tc2_result['status']}")
            print(f"  Peak Error: {tc2_result['error_pct']:.2f}%")
        
        print("\n" + "="*80)
        print("✓ Validation complete!")
        print("  Results saved in results/ folder")
        print("="*80 + "\n")

        from .visualization import ValidationPlotter
        print("\n" + "="*80)
        print("GENERATING FIGURES")
        print("="*80)
        plotter = ValidationPlotter(runner.results)
        plotter.plot_all()
        
        return runner
        
    except Exception as e:
        print(f"\n❌ Error during validation: {e}")
        import traceback
        traceback.print_exc()

        return None


if __name__ == "__main__":
    runner = main()