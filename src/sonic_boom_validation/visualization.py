"""
Visualization functions for validation results
Generates publication-quality comparison figures
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


class ValidationPlotter:
    """Create validation figures"""
    
    def __init__(self, results):
        self.results = results
        self.output_dir = Path('results/figures')
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def plot_test_case_1(self):
        """
        Plot Test Case 1: Figure 4.4 → 4.5
        """
        if 'test_case_1' not in self.results:
            print("⚠️  Test Case 1 results not available")
            return
        
        tc1 = self.results['test_case_1']
        
        fig = plt.figure(figsize=(16, 10))
        gs = fig.add_gridspec(3, 2, hspace=0.35, wspace=0.25)
        
        # Input signature
        ax1 = fig.add_subplot(gs[0, :])
        ax1.plot(tc1['t_input']*1000, tc1['p_input'], 'b-', 
                linewidth=2.5, label='Near-field (Fig 4.4)')
        ax1.axhline(0, color='k', linestyle='--', alpha=0.3)
        ax1.set_xlabel('Time (ms)', fontweight='bold')
        ax1.set_ylabel('Overpressure (Pa)', fontweight='bold')
        ax1.set_title('INPUT: Figure 4.4 - Near-Field at r/L=1, 15,760m', 
                     fontsize=13, fontweight='bold', color='darkblue')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        peak_in = np.max(np.abs(tc1['p_input']))
        ax1.text(0.02, 0.97, f"Peak: {peak_in:.2f} Pa\nAltitude: 15,760 m\nMach: 1.6",
                transform=ax1.transAxes, va='top', fontsize=10,
                bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
        
        # Ground signature
        ax2 = fig.add_subplot(gs[1, :])
        ax2.plot(tc1['t_ground']*1000, tc1['p_ground'], 'r-', 
                linewidth=2.5, label='Ground (This Code)')
        ax2.axhline(0, color='k', linestyle='--', alpha=0.3)
        ax2.set_xlabel('Time (ms)', fontweight='bold')
        ax2.set_ylabel('Overpressure (Pa)', fontweight='bold')
        ax2.set_title('OUTPUT: Ground Signature (Compare with Fig 4.5)', 
                     fontsize=13, fontweight='bold', color='darkred')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        metrics = tc1['metrics']
        ax2.text(0.02, 0.97, 
                f"Peak: {metrics['peak_total']:.2f} Pa\n"
                f"PLdB: {metrics['PLdB']:.2f}\n"
                f"Duration: {metrics['duration_ms']:.1f} ms",
                transform=ax2.transAxes, va='top', fontsize=10,
                bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.8))
        
        # Baseline comparison
        ax3 = fig.add_subplot(gs[2, 0])
        methods = ['ITUBOOM\n(Thesis)', 'sBOOM\n(NASA)', 'This Code']
        values = [
            tc1['expected']['ITUBOOM']['0_deg'],
            tc1['expected']['sBOOM']['0_deg'],
            metrics['PLdB']
        ]
        colors = ['steelblue', 'coral', 
                 'green' if tc1['error_pct'] < 5 else 'orange']
        
        bars = ax3.bar(methods, values, color=colors, alpha=0.8, 
                      edgecolor='black', linewidth=2)
        ax3.set_ylabel('PLdB', fontweight='bold')
        ax3.set_title('Loudness Comparison (Table 4.2)', fontweight='bold')
        ax3.grid(True, alpha=0.3, axis='y')
        ax3.set_ylim([76, 84])
        
        for bar, val in zip(bars, values):
            height = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width()/2., height + 0.2,
                    f'{val:.2f}', ha='center', va='bottom', 
                    fontsize=10, fontweight='bold')
        
        # Validation table
        ax4 = fig.add_subplot(gs[2, 1])
        table_data = [
            ['Metric', 'Value'],
            ['Calculated PLdB', f"{metrics['PLdB']:.2f}"],
            ['Expected (ITUBOOM)', f"{tc1['expected']['ITUBOOM']['0_deg']:.2f}"],
            ['Expected (sBOOM)', f"{tc1['expected']['sBOOM']['0_deg']:.2f}"],
            ['Error', f"{tc1['error_pct']:.2f}%"],
            ['Status', tc1['status']]
        ]
        
        table = ax4.table(cellText=table_data, cellLoc='left', loc='center',
                         colWidths=[0.6, 0.4])
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1, 2.5)
        
        # Format header
        for i in range(2):
            table[(0, i)].set_facecolor('lightgray')
            table[(0, i)].set_text_props(weight='bold')
        
        # Color status
        status_color = 'lightgreen' if tc1['error_pct'] < 5 else 'lightyellow'
        table[(5, 1)].set_facecolor(status_color)
        
        ax4.axis('off')
        ax4.set_title('Validation Summary', fontweight='bold')
        
        plt.suptitle(f"TEST CASE 1: JAXA Wing-Body - {tc1['status']}", 
                    fontsize=15, fontweight='bold',
                    color='green' if tc1['error_pct'] < 5 else 'orange')
        
        filename = self.output_dir / 'test_case_1_fig44_to_fig45.png'
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"✓ Saved: {filename}")
        plt.close()
    
    def plot_test_case_2(self):
        """
        Plot Test Case 2: Figure 8b → 10
        """
        if 'test_case_2' not in self.results:
            print("⚠️  Test Case 2 results not available")
            return
        
        tc2 = self.results['test_case_2']
        
        fig = plt.figure(figsize=(16, 10))
        gs = fig.add_gridspec(3, 2, hspace=0.35, wspace=0.25)
        
        # Input signature
        ax1 = fig.add_subplot(gs[0, :])
        ax1.plot(tc2['t_input']*1000, tc2['p_input'], 'g-', 
                linewidth=2.5, label='ABL Top (Fig 8b)')
        ax1.axhline(0, color='k', linestyle='--', alpha=0.3)
        
        # Highlight flattop region
        ax1.axvspan(4, 20, alpha=0.15, color='yellow', label='Flattop Region')
        
        ax1.set_xlabel('Time (ms)', fontweight='bold')
        ax1.set_ylabel('Overpressure (Pa)', fontweight='bold')
        ax1.set_title('INPUT: Figure 8b - Flattop at ABL Top', 
                     fontsize=13, fontweight='bold', color='darkgreen')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        peak_in = np.max(np.abs(tc2['p_input']))
        ax1.text(0.02, 0.97, f"Peak: {peak_in:.2f} Pa\nType: Flattop\nMach: 1.42",
                transform=ax1.transAxes, va='top', fontsize=10,
                bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))
        
        # Ground signature
        ax2 = fig.add_subplot(gs[1, :])
        ax2.plot(tc2['t_ground']*1000, tc2['p_ground'], 'm-', 
                linewidth=2.5, label='Ground with Turbulence')
        
        # Mark peak
        peak_idx = np.argmax(tc2['p_ground'])
        ax2.plot(tc2['t_ground'][peak_idx]*1000, tc2['p_ground'][peak_idx], 
                'r*', markersize=15, label='P-type Peak')
        
        # Expected peak line
        ax2.axhline(tc2['expected_peak'], color='b', linestyle='--', 
                   linewidth=2, alpha=0.7, label=f"Expected (Fig 10): {tc2['expected_peak']:.0f} Pa")
        ax2.axhline(0, color='k', linestyle='--', alpha=0.3)
        
        ax2.set_xlabel('Time (ms)', fontweight='bold')
        ax2.set_ylabel('Overpressure (Pa)', fontweight='bold')
        ax2.set_title('OUTPUT: Ground P-type Wave (Compare with Fig 10)', 
                     fontsize=13, fontweight='bold', color='purple')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        metrics = tc2['metrics']
        ax2.text(0.02, 0.97, 
                f"Peak: {metrics['peak_total']:.2f} Pa\n"
                f"Error: {tc2['error_pct']:.1f}%",
                transform=ax2.transAxes, va='top', fontsize=10,
                bbox=dict(boxstyle='round', facecolor='plum', alpha=0.8))
        
        # Comparison plot
        ax3 = fig.add_subplot(gs[2, 0])
        metrics_labels = ['Input\nPeak (Pa)', 'Output\nPeak (Pa)']
        calc_vals = [peak_in, metrics['peak_total']]
        exp_vals = [peak_in, tc2['expected_peak']]
        
        x = np.arange(len(metrics_labels))
        width = 0.35
        
        ax3.bar(x - width/2, calc_vals, width, label='Calculated', 
               color='mediumpurple', alpha=0.8)
        ax3.bar(x + width/2, exp_vals, width, label='Expected (Fig 10)', 
               color='skyblue', alpha=0.8)
        
        ax3.set_ylabel('Pressure (Pa)', fontweight='bold')
        ax3.set_title('Peak Comparison', fontweight='bold')
        ax3.set_xticks(x)
        ax3.set_xticklabels(metrics_labels)
        ax3.legend()
        ax3.grid(True, alpha=0.3, axis='y')
        
        # Validation table
        ax4 = fig.add_subplot(gs[2, 1])
        table_data = [
            ['Metric', 'Value'],
            ['Input Type', 'Flattop ✓'],
            ['Output Type', 'P-type ✓'],
            ['Calculated Peak', f"{metrics['peak_total']:.2f} Pa"],
            ['Expected Peak', f"{tc2['expected_peak']:.0f} Pa"],
            ['Error', f"{tc2['error_pct']:.2f}%"],
            ['Status', tc2['status']]
        ]
        
        table = ax4.table(cellText=table_data, cellLoc='left', loc='center',
                         colWidths=[0.6, 0.4])
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1, 2.2)
        
        # Format header
        for i in range(2):
            table[(0, i)].set_facecolor('lightgray')
            table[(0, i)].set_text_props(weight='bold')
        
        # Color status
        status_color = 'lightgreen' if tc2['error_pct'] < 5 else 'lightyellow'
        table[(6, 1)].set_facecolor(status_color)
        
        ax4.axis('off')
        ax4.set_title('Validation Summary', fontweight='bold')
        
        plt.suptitle(f"TEST CASE 2: JAXA D-SEND#1 - {tc2['status']}", 
                    fontsize=15, fontweight='bold',
                    color='green' if tc2['error_pct'] < 5 else 'orange')
        
        filename = self.output_dir / 'test_case_2_fig8b_to_fig10.png'
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"✓ Saved: {filename}")
        plt.close()
    
    def plot_all(self):
        """Generate all validation plots"""
        print("\nGenerating validation figures...")
        print("-"*60)
        self.plot_test_case_1()
        self.plot_test_case_2()
        print("✓ All figures generated")


# Quick test
if __name__ == "__main__":
    print("Visualization module loaded")
    print("Use ValidationPlotter(results).plot_all() to generate figures")