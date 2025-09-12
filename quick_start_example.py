#!/usr/bin/env python3
"""
Quick Start Example: Basic Analysis of ESR Ionosphere Dataset
============================================================

This script demonstrates basic usage of the ionosphere dataset
and reproduces key findings from the paper.

Usage: python quick_start_example.py
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

def load_dataset():
    """Load the main ionosphere dataset"""
    print("Loading ionosphere dataset...")
    
    # Load main dataset
    df = pd.read_parquet('data/processed/combined_ionosphere_data_2007_FINAL.parquet')
    
    # Create datetime column
    df['datetime'] = pd.to_datetime(df[['YEAR', 'MONTH', 'DAY', 'HOUR', 'MIN', 'SEC']].rename(columns={'MIN':'minute', 'SEC':'second'}))
    
    # Rename key columns for clarity
    df = df.rename(columns={
        'GDALT': 'altitude',
        'Kp index': 'Kp',
        'AE-index, nT': 'AE',
        'foF2_final': 'foF2',
        'NE_fixed': 'electron_density'
    })
    
    print(f"✅ Dataset loaded: {len(df):,} records")
    print(f"   Time range: {df['datetime'].min()} to {df['datetime'].max()}")
    print(f"   Altitude range: {df['altitude'].min():.1f} - {df['altitude'].max():.1f} km")
    
    return df

def basic_statistics(df):
    """Calculate basic dataset statistics"""
    print("\n📊 BASIC DATASET STATISTICS")
    print("=" * 40)
    
    # Focus on F2 region for foF2 analysis
    f2_region = df[(df['altitude'] >= 200) & (df['altitude'] <= 400)]
    
    print(f"Total measurements: {len(df):,}")
    print(f"F2 region measurements: {len(f2_region):,}")
    print(f"Temporal coverage: {(df['datetime'].max() - df['datetime'].min()).days} days")
    
    # Key parameter statistics
    print(f"\nfoF2 Statistics (F2 region):")
    print(f"  Mean: {f2_region['foF2'].mean():.2f} MHz")
    print(f"  Range: {f2_region['foF2'].min():.2f} - {f2_region['foF2'].max():.2f} MHz")
    print(f"  Standard deviation: {f2_region['foF2'].std():.2f} MHz")
    
    print(f"\nGeomagnetic Activity Distribution:")
    quiet = len(df[df['Kp'] <= 2.0])
    moderate = len(df[(df['Kp'] > 2.0) & (df['Kp'] <= 4.0)])
    disturbed = len(df[df['Kp'] > 4.0])
    
    print(f"  Quiet (Kp ≤ 2): {quiet:,} ({quiet/len(df)*100:.1f}%)")
    print(f"  Moderate (2 < Kp ≤ 4): {moderate:,} ({moderate/len(df)*100:.1f}%)")
    print(f"  Disturbed (Kp > 4): {disturbed:,} ({disturbed/len(df)*100:.1f}%)")

def reproduce_key_findings(df):
    """Reproduce key findings from the paper"""
    print("\n🔬 REPRODUCING KEY PAPER FINDINGS")
    print("=" * 40)
    
    # Focus on F2 region
    f2_data = df[(df['altitude'] >= 200) & (df['altitude'] <= 400)].copy()
    
    # Add local time
    f2_data['local_time'] = (f2_data['datetime'] + pd.Timedelta(hours=1)).dt.hour
    f2_data['month'] = f2_data['datetime'].dt.month
    
    # 1. Diurnal variation analysis
    print("\n1. DIURNAL VARIATIONS:")
    
    # Quiet conditions only
    quiet_data = f2_data[f2_data['Kp'] <= 2.0]
    
    # Calculate day/night averages
    day_hours = quiet_data[quiet_data['local_time'].between(10, 16)]  # 10-16h local time
    night_hours = quiet_data[quiet_data['local_time'].between(2, 6)]   # 02-06h local time
    
    day_avg = day_hours['foF2'].mean()
    night_avg = night_hours['foF2'].mean()
    day_night_ratio = day_avg / night_avg
    
    print(f"   Day average (10-16h): {day_avg:.3f} MHz")
    print(f"   Night average (02-06h): {night_avg:.3f} MHz")
    print(f"   Day/night ratio: {day_night_ratio:.2f} (Paper: 3.0)")
    
    # 2. Seasonal variation analysis
    print("\n2. SEASONAL VARIATIONS:")
    
    # Define seasons
    summer_months = [6, 7, 8]
    winter_months = [12, 1, 2]
    
    summer_data = quiet_data[quiet_data['month'].isin(summer_months)]
    winter_data = quiet_data[quiet_data['month'].isin(winter_months)]
    
    summer_avg = summer_data['foF2'].mean()
    winter_avg = winter_data['foF2'].mean()
    summer_winter_ratio = summer_avg / winter_avg
    
    print(f"   Summer average: {summer_avg:.3f} MHz")
    print(f"   Winter average: {winter_avg:.3f} MHz")
    print(f"   Summer/winter ratio: {summer_winter_ratio:.2f} (Paper: 1.73)")
    
    # 3. Storm response analysis
    print("\n3. STORM RESPONSE:")
    
    quiet_fof2 = f2_data[f2_data['Kp'] <= 2.0]['foF2'].mean()
    storm_fof2 = f2_data[f2_data['Kp'] >= 5.0]['foF2'].mean()
    
    if not np.isnan(storm_fof2):
        storm_effect = (storm_fof2 - quiet_fof2) / quiet_fof2 * 100
        print(f"   Quiet conditions: {quiet_fof2:.3f} MHz")
        print(f"   Storm conditions: {storm_fof2:.3f} MHz")
        print(f"   Storm effect: {storm_effect:.1f}% (Paper: -18.7%)")
    else:
        print("   Limited storm data available in sample")

def create_summary_plots(df):
    """Create summary plots showing key results"""
    print("\n📈 CREATING SUMMARY PLOTS")
    print("=" * 40)
    
    # Focus on F2 region
    f2_data = df[(df['altitude'] >= 200) & (df['altitude'] <= 400)].copy()
    f2_data['local_time'] = (f2_data['datetime'] + pd.Timedelta(hours=1)).dt.hour
    f2_data['month'] = f2_data['datetime'].dt.month
    
    # Create 2x2 subplot figure
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('ESR Ionosphere Dataset: Key Findings Summary', fontsize=16, fontweight='bold')
    
    # Plot 1: Diurnal variation
    ax1 = axes[0, 0]
    quiet_data = f2_data[f2_data['Kp'] <= 2.0]
    
    if len(quiet_data) > 0:
        hourly_avg = quiet_data.groupby('local_time')['foF2'].agg(['mean', 'std']).reset_index()
        
        ax1.errorbar(hourly_avg['local_time'], hourly_avg['mean'], 
                    yerr=hourly_avg['std'], capsize=3, marker='o', linewidth=2)
        ax1.set_xlabel('Local Time (hours)')
        ax1.set_ylabel('foF2 (MHz)')
        ax1.set_title('Diurnal Variation (Quiet Conditions)')
        ax1.grid(True, alpha=0.3)
        ax1.set_xlim(0, 23)
    
    # Plot 2: Seasonal variation
    ax2 = axes[0, 1]
    monthly_avg = quiet_data.groupby('month')['foF2'].agg(['mean', 'std']).reset_index()
    
    ax2.errorbar(monthly_avg['month'], monthly_avg['mean'], 
                yerr=monthly_avg['std'], capsize=3, marker='s', linewidth=2, color='red')
    ax2.set_xlabel('Month')
    ax2.set_ylabel('foF2 (MHz)')
    ax2.set_title('Seasonal Variation (Quiet Conditions)')
    ax2.grid(True, alpha=0.3)
    ax2.set_xticks(range(1, 13))
    ax2.set_xticklabels(['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                        'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'])
    
    # Plot 3: Geomagnetic response
    ax3 = axes[1, 0]
    
    # Bin by Kp levels
    kp_bins = [(0, 2), (2, 4), (4, 6), (6, 9)]
    kp_labels = ['Quiet\n(Kp≤2)', 'Moderate\n(2<Kp≤4)', 'Active\n(4<Kp≤6)', 'Storm\n(Kp>6)']
    kp_means = []
    kp_stds = []
    kp_counts = []
    
    for (kp_min, kp_max), label in zip(kp_bins, kp_labels):
        kp_data = f2_data[(f2_data['Kp'] > kp_min) & (f2_data['Kp'] <= kp_max)]
        if len(kp_data) > 0:
            kp_means.append(kp_data['foF2'].mean())
            kp_stds.append(kp_data['foF2'].std())
            kp_counts.append(len(kp_data))
        else:
            kp_means.append(np.nan)
            kp_stds.append(np.nan)
            kp_counts.append(0)
    
    # Remove NaN values for plotting
    valid_idx = ~np.isnan(kp_means)
    valid_labels = [kp_labels[i] for i in range(len(kp_labels)) if valid_idx[i]]
    valid_means = [kp_means[i] for i in range(len(kp_means)) if valid_idx[i]]
    valid_stds = [kp_stds[i] for i in range(len(kp_stds)) if valid_idx[i]]
    
    ax3.bar(range(len(valid_labels)), valid_means, yerr=valid_stds, 
           capsize=5, alpha=0.7, color=['blue', 'green', 'orange', 'red'][:len(valid_labels)])
    ax3.set_xlabel('Geomagnetic Activity Level')
    ax3.set_ylabel('foF2 (MHz)')
    ax3.set_title('foF2 Response to Geomagnetic Activity')
    ax3.set_xticks(range(len(valid_labels)))
    ax3.set_xticklabels(valid_labels)
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Data coverage
    ax4 = axes[1, 1]
    
    # Monthly data coverage
    monthly_counts = df.groupby('MONTH').size()
    month_labels = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                   'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
    
    ax4.bar(monthly_counts.index, monthly_counts.values/1000, alpha=0.7, color='skyblue')
    ax4.set_xlabel('Month')
    ax4.set_ylabel('Measurements (×1000)')
    ax4.set_title('Data Coverage by Month')
    ax4.set_xticks(range(1, 13))
    ax4.set_xticklabels(month_labels)
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('output/quick_start_summary.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("   ✅ Summary plots saved to output/quick_start_summary.png")

def validation_check(df):
    """Perform basic validation checks"""
    print("\n✅ DATASET VALIDATION CHECKS")
    print("=" * 40)
    
    # Check for missing values in key columns
    key_columns = ['foF2_final', 'NE_fixed', 'TI', 'Kp', 'AE']
    available_columns = [col for col in key_columns if col in df.columns]
    
    print("Missing value analysis:")
    for col in available_columns:
        missing_pct = df[col].isna().sum() / len(df) * 100
        print(f"  {col}: {missing_pct:.2f}% missing")
    
    # Check value ranges
    print("\nValue range validation:")
    if 'foF2_final' in df.columns:
        fof2_range = (df['foF2_final'].min(), df['foF2_final'].max())
        print(f"  foF2 range: {fof2_range[0]:.2f} - {fof2_range[1]:.2f} MHz ({'✅ Realistic' if fof2_range[1] < 20 else '⚠️ Check values'})")
    
    if 'Kp index' in df.columns or 'Kp' in df.columns:
        kp_col = 'Kp' if 'Kp' in df.columns else 'Kp index'
        kp_range = (df[kp_col].min(), df[kp_col].max())
        print(f"  Kp range: {kp_range[0]:.1f} - {kp_range[1]:.1f} ({'✅ Valid' if kp_range[1] <= 9 else '⚠️ Check scaling'})")
    
    # Check temporal coverage
    print("\nTemporal coverage:")
    df['month'] = df['datetime'].dt.month
    months_covered = len(df['month'].unique())
    print(f"  Months covered: {months_covered}/12 ({'✅ Complete' if months_covered >= 11 else '⚠️ Incomplete'})")
    
    # Data quality score
    quality_score = 0
    if 'foF2_final' in df.columns and df['foF2_final'].max() < 20:
        quality_score += 1
    if months_covered >= 11:
        quality_score += 1
    if df.isna().sum().sum() / (len(df) * len(df.columns)) < 0.1:
        quality_score += 1
    
    print(f"\nOverall data quality: {quality_score}/3 ({'✅ Excellent' if quality_score >= 3 else '✅ Good' if quality_score >= 2 else '⚠️ Check data'})")

def ionosonde_validation_check(df):
    """Check ionosonde data availability"""
    print("\n🔗 IONOSONDE VALIDATION DATA")
    print("=" * 40)
    
    if 'foF2_adjusted' in df.columns:
        ionosonde_available = df['foF2_adjusted'].notna().sum()
        ionosonde_pct = ionosonde_available / len(df) * 100
        
        print(f"Ionosonde measurements available: {ionosonde_available:,} ({ionosonde_pct:.1f}%)")
        
        if ionosonde_available > 1000:
            # Basic correlation check
            overlap_data = df.dropna(subset=['foF2_final', 'foF2_adjusted'])
            if len(overlap_data) > 100:
                correlation = overlap_data['foF2_final'].corr(overlap_data['foF2_adjusted'])
                bias = overlap_data['foF2_final'].mean() - overlap_data['foF2_adjusted'].mean()
                
                print(f"ESR-Ionosonde correlation: {correlation:.3f} (Paper: 0.262)")
                print(f"Systematic bias: {bias:.3f} MHz (Paper: -1.67 MHz)")
                print(f"Validation points: {len(overlap_data):,} (Paper: 45,834)")
        
        # Temporal coverage of ionosonde data
        iono_data = df[df['foF2_adjusted'].notna()]
        if len(iono_data) > 0:
            iono_months = len(iono_data['datetime'].dt.month.unique())
            print(f"Ionosonde temporal coverage: {iono_months} months")
    else:
        print("❌ No ionosonde validation data found")

def main():
    """Main quick start demonstration"""
    print("🚀 IONOSPHERE ESR DATASET - QUICK START EXAMPLE")
    print("=" * 60)
    
    # Load dataset
    df = load_dataset()
    
    # Basic statistics
    basic_statistics(df)
    
    # Reproduce key findings
    reproduce_key_findings(df)
    
    # Validation checks
    validation_check(df)
    
    # Ionosonde validation
    ionosonde_validation_check(df)
    
    # Create summary visualizations
    create_summary_plots(df)
    
    print("\n🎉 QUICK START COMPLETE!")
    print("=" * 60)
    print("\nNext steps:")
    print("  1. Review the generated summary plot: output/quick_start_summary.png")
    print("  2. Run individual analysis phases for detailed results")
    print("  3. Explore the methodology.md for comprehensive analysis guide")
    print("  4. Check data_description.md for detailed column definitions")
    print("\nFor complete analysis, run:")
    print("  python run_complete_analysis.py  (or .bat on Windows)")

if __name__ == "__main__":
    main()
