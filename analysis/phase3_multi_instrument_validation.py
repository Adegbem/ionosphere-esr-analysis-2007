#!/usr/bin/env python3
"""
PHASE 3: MULTI-INSTRUMENT VALIDATION
====================================

Paper 1 Analysis - Ionospheric Response Characterization
Covering:
3.1 ESR vs ionosonde statistical comparison
3.2 Cross-validation during overlapping periods
3.3 Uncertainty quantification and error analysis
3.4 Measurement technique comparison study

Author: PhD Student - Ionosphere Research
Date: January 2025
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
from scipy import stats
from scipy.optimize import curve_fit
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import warnings
warnings.filterwarnings('ignore')

# Set plotting style
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

def load_processed_data():
    """Load the final processed dataset"""
    print(">> Loading processed ionosphere dataset...")
    try:
        # Use the final calibrated dataset (after quick_fix_pipeline and final_fof2_calibration)
        df = pd.read_parquet('./processed_data/combined_ionosphere_data_2007_FINAL.parquet')
        
        # Create datetime from year, month, day, hour, min, sec
        df['datetime'] = pd.to_datetime(df[['YEAR', 'MONTH', 'DAY', 'HOUR', 'MIN', 'SEC']].rename(columns={'MIN':'minute', 'SEC':'second'}))
        
        # Rename columns to match expected names - avoid duplicates
        df = df.rename(columns={
            'GDALT': 'ALT',
            'Kp index': 'Kp',
            'AE-index, nT': 'AE'
        })
        
        # Use the fixed/final versions where available
        if 'NE_fixed' in df.columns:
            df['NE'] = df['NE_fixed']
        if 'foF2_final' in df.columns:
            df['foF2_esr'] = df['foF2_final']
        
        print(f">> Dataset loaded: {len(df):,} records")
        print(f"   Time range: {df['datetime'].min()} to {df['datetime'].max()}")
        return df
    except Exception as e:
        print(f">> Error loading data: {e}")
        return None

def identify_overlapping_data(df):
    """Identify periods with both ESR and ionosonde data"""
    print(">> Identifying overlapping measurement periods...")
    
    # Check available ionosonde data columns
    ionosonde_cols = [col for col in df.columns if 'adjusted' in col.lower()]
    print(f"   Available ionosonde columns: {ionosonde_cols}")
    
    # Focus on foF2 comparison - use available ionosonde foF2 data
    if 'foF2_adjusted' in df.columns:
        # Remove rows where either measurement is missing
        overlap_mask = (
            df['foF2_esr'].notna() & 
            df['foF2_adjusted'].notna() &
            (df['foF2_esr'] > 0) &
            (df['foF2_adjusted'] > 0) &
            (df['foF2_esr'] < 20) &  # Remove unrealistic values
            (df['foF2_adjusted'] < 20)
        )
        
        overlap_data = df[overlap_mask].copy()
        overlap_data['foF2_ionosonde'] = overlap_data['foF2_adjusted']
        
        print(f"   >> Overlapping measurements: {len(overlap_data):,} points")
        print(f"   >> Overlap percentage: {len(overlap_data)/len(df)*100:.1f}%")
        
        return overlap_data
    else:
        print("   >> Warning: No ionosonde foF2 data found for comparison")
        return None

def add_time_variables(df):
    """Add useful time variables for analysis"""
    df = df.copy()
    
    # Local time (approximate - Svalbard is ~UTC+1)
    df['local_time'] = (df['datetime'] + pd.Timedelta(hours=1)).dt.hour
    
    # Season definition
    def get_season(month):
        if month in [12, 1, 2]:
            return 'Winter'
        elif month in [3, 4, 5]:
            return 'Spring'
        elif month in [6, 7, 8]:
            return 'Summer'
        else:
            return 'Autumn'
    
    df['season'] = df['datetime'].dt.month.apply(get_season)
    df['month'] = df['datetime'].dt.month
    df['day_of_year'] = df['datetime'].dt.dayofyear
    
    # Define geomagnetic conditions
    df['geomag_condition'] = 'Quiet'
    df.loc[df['Kp'] > 2.0, 'geomag_condition'] = 'Moderate'
    df.loc[df['Kp'] > 4.0, 'geomag_condition'] = 'Disturbed'
    df.loc[df['Kp'] > 6.0, 'geomag_condition'] = 'Storm'
    
    return df

def esr_ionosonde_statistical_comparison(overlap_data):
    """3.1 ESR vs ionosonde statistical comparison"""
    print("\n>> 3.1 ANALYZING ESR VS IONOSONDE STATISTICAL COMPARISON")
    
    if overlap_data is None or len(overlap_data) < 100:
        print("   >> Warning: Insufficient overlapping data for comparison")
        return None
    
    # Basic statistics
    esr_fof2 = overlap_data['foF2_esr']
    ionosonde_fof2 = overlap_data['foF2_ionosonde']
    
    # Calculate correlation and statistics
    correlation, p_value = stats.pearsonr(esr_fof2, ionosonde_fof2)
    spearman_corr, spearman_p = stats.spearmanr(esr_fof2, ionosonde_fof2)
    
    # Linear regression
    slope, intercept, r_value, p_value_reg, std_err = stats.linregress(esr_fof2, ionosonde_fof2)
    
    # Error metrics
    mae = mean_absolute_error(ionosonde_fof2, esr_fof2)
    rmse = np.sqrt(mean_squared_error(ionosonde_fof2, esr_fof2))
    bias = np.mean(esr_fof2 - ionosonde_fof2)
    relative_bias = bias / np.mean(ionosonde_fof2) * 100
    
    print(f"   >> Comparison statistics:")
    print(f"      Data points: {len(overlap_data):,}")
    print(f"      Pearson correlation: r = {correlation:.3f} (p = {p_value:.2e})")
    print(f"      Spearman correlation: rs = {spearman_corr:.3f}")
    print(f"      Linear regression: ESR = {slope:.3f} * Ionosonde + {intercept:.3f}")
    print(f"      R-squared: {r_value**2:.3f}")
    print(f"      MAE: {mae:.3f} MHz")
    print(f"      RMSE: {rmse:.3f} MHz")
    print(f"      Bias (ESR - Ionosonde): {bias:.3f} MHz ({relative_bias:.1f}%)")
    
    # Create comparison plots
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('ESR vs Ionosonde foF2 Statistical Comparison', fontsize=16, fontweight='bold')
    
    # Plot 1: Scatter plot with regression line
    ax1 = axes[0, 0]
    
    # Create density plot using hexbin for large datasets
    hb = ax1.hexbin(ionosonde_fof2, esr_fof2, gridsize=50, cmap='Blues', alpha=0.7)
    
    # Add 1:1 line and regression line
    min_val = min(ionosonde_fof2.min(), esr_fof2.min())
    max_val = max(ionosonde_fof2.max(), esr_fof2.max())
    ax1.plot([min_val, max_val], [min_val, max_val], 'r--', alpha=0.8, label='1:1 line')
    ax1.plot([min_val, max_val], [slope*min_val + intercept, slope*max_val + intercept], 
             'g-', linewidth=2, label=f'Regression (r={correlation:.3f})')
    
    ax1.set_xlabel('Ionosonde foF2 (MHz)')
    ax1.set_ylabel('ESR foF2 (MHz)')
    ax1.set_title('ESR vs Ionosonde Scatter Plot')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim(0, max_val)
    ax1.set_ylim(0, max_val)
    
    # Add colorbar for hexbin
    plt.colorbar(hb, ax=ax1, label='Data density')
    
    # Plot 2: Residuals plot
    ax2 = axes[0, 1]
    residuals = esr_fof2 - ionosonde_fof2
    ax2.scatter(ionosonde_fof2, residuals, alpha=0.5, s=1)
    ax2.axhline(0, color='red', linestyle='--', alpha=0.8)
    ax2.axhline(bias, color='green', linestyle='-', alpha=0.8, label=f'Mean bias: {bias:.3f} MHz')
    ax2.set_xlabel('Ionosonde foF2 (MHz)')
    ax2.set_ylabel('Residuals (ESR - Ionosonde) MHz')
    ax2.set_title('Residuals Analysis')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Bland-Altman plot
    ax3 = axes[0, 2]
    mean_values = (esr_fof2 + ionosonde_fof2) / 2
    differences = esr_fof2 - ionosonde_fof2
    
    ax3.scatter(mean_values, differences, alpha=0.5, s=1)
    ax3.axhline(bias, color='red', linestyle='-', label=f'Mean: {bias:.3f} MHz')
    ax3.axhline(bias + 1.96*np.std(differences), color='red', linestyle='--', 
               label=f'+1.96σ: {bias + 1.96*np.std(differences):.3f}')
    ax3.axhline(bias - 1.96*np.std(differences), color='red', linestyle='--', 
               label=f'-1.96σ: {bias - 1.96*np.std(differences):.3f}')
    ax3.set_xlabel('Mean foF2 (MHz)')
    ax3.set_ylabel('Difference (ESR - Ionosonde) MHz')
    ax3.set_title('Bland-Altman Plot')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Distribution of differences
    ax4 = axes[1, 0]
    ax4.hist(differences, bins=50, alpha=0.7, density=True, color='skyblue')
    ax4.axvline(bias, color='red', linestyle='-', label=f'Mean: {bias:.3f} MHz')
    ax4.axvline(0, color='black', linestyle='--', alpha=0.8, label='Perfect agreement')
    
    # Fit normal distribution
    mu, sigma = stats.norm.fit(differences)
    x = np.linspace(differences.min(), differences.max(), 100)
    ax4.plot(x, stats.norm.pdf(x, mu, sigma), 'r-', linewidth=2, 
            label=f'Normal fit: μ={mu:.3f}, σ={sigma:.3f}')
    
    ax4.set_xlabel('Difference (ESR - Ionosonde) MHz')
    ax4.set_ylabel('Probability Density')
    ax4.set_title('Distribution of Differences')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    # Plot 5: Time series comparison (sample)
    ax5 = axes[1, 1]
    # Sample data for visualization (every 100th point)
    sample_data = overlap_data.iloc[::100].sort_values('datetime')
    if len(sample_data) > 0:
        ax5.plot(sample_data['datetime'], sample_data['foF2_ionosonde'], 'b-', 
                alpha=0.7, label='Ionosonde', linewidth=1)
        ax5.plot(sample_data['datetime'], sample_data['foF2_esr'], 'r-', 
                alpha=0.7, label='ESR', linewidth=1)
        ax5.set_xlabel('Time')
        ax5.set_ylabel('foF2 (MHz)')
        ax5.set_title('Time Series Comparison (Sample)')
        ax5.legend()
        ax5.grid(True, alpha=0.3)
        plt.setp(ax5.xaxis.get_majorticklabels(), rotation=45)
    
    # Plot 6: Summary statistics table
    ax6 = axes[1, 2]
    ax6.axis('off')
    
    stats_data = [
        ['Correlation (r)', f'{correlation:.3f}'],
        ['R-squared', f'{r_value**2:.3f}'],
        ['Regression slope', f'{slope:.3f}'],
        ['Regression intercept', f'{intercept:.3f}'],
        ['Mean Absolute Error', f'{mae:.3f} MHz'],
        ['Root Mean Square Error', f'{rmse:.3f} MHz'],
        ['Mean Bias', f'{bias:.3f} MHz'],
        ['Relative Bias', f'{relative_bias:.1f}%'],
        ['Standard Deviation', f'{np.std(differences):.3f} MHz'],
        ['Data Points', f'{len(overlap_data):,}']
    ]
    
    table = ax6.table(cellText=stats_data,
                     colLabels=['Statistic', 'Value'],
                     cellLoc='left',
                     loc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.5)
    ax6.set_title('Summary Statistics', pad=20)
    
    plt.tight_layout()
    plt.savefig('./output/phase3_esr_ionosonde_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return {
        'correlation': correlation,
        'r_squared': r_value**2,
        'slope': slope,
        'intercept': intercept,
        'mae': mae,
        'rmse': rmse,
        'bias': bias,
        'relative_bias': relative_bias,
        'n_points': len(overlap_data)
    }

def cross_validation_analysis(overlap_data):
    """3.2 Cross-validation during overlapping periods"""
    print("\n>> 3.2 ANALYZING CROSS-VALIDATION DURING OVERLAPPING PERIODS")
    
    if overlap_data is None or len(overlap_data) < 100:
        print("   >> Warning: Insufficient data for cross-validation analysis")
        return None
    
    # Analyze performance under different conditions
    conditions = ['season', 'geomag_condition', 'local_time']
    results = {}
    
    # Create cross-validation plots
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('Cross-Validation Analysis: ESR vs Ionosonde Performance', 
                 fontsize=16, fontweight='bold')
    
    # Analysis by season
    ax1 = axes[0, 0]
    seasons = overlap_data['season'].unique()
    season_stats = []
    
    for season in seasons:
        season_data = overlap_data[overlap_data['season'] == season]
        if len(season_data) > 10:
            esr = season_data['foF2_esr']
            iono = season_data['foF2_ionosonde']
            corr, _ = stats.pearsonr(esr, iono)
            rmse = np.sqrt(mean_squared_error(iono, esr))
            bias = np.mean(esr - iono)
            
            season_stats.append([season, len(season_data), corr, rmse, bias])
            
            # Plot seasonal scatter
            ax1.scatter(iono, esr, alpha=0.6, label=f'{season} (r={corr:.3f})', s=2)
    
    # Add 1:1 line
    min_val = overlap_data['foF2_ionosonde'].min()
    max_val = overlap_data['foF2_ionosonde'].max()
    ax1.plot([min_val, max_val], [min_val, max_val], 'k--', alpha=0.8, label='1:1 line')
    ax1.set_xlabel('Ionosonde foF2 (MHz)')
    ax1.set_ylabel('ESR foF2 (MHz)')
    ax1.set_title('Performance by Season')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    results['season'] = season_stats
    
    # Analysis by geomagnetic condition
    ax2 = axes[0, 1]
    geomag_conditions = overlap_data['geomag_condition'].unique()
    geomag_stats = []
    
    colors = {'Quiet': 'blue', 'Moderate': 'green', 'Disturbed': 'orange', 'Storm': 'red'}
    
    for condition in geomag_conditions:
        cond_data = overlap_data[overlap_data['geomag_condition'] == condition]
        if len(cond_data) > 10:
            esr = cond_data['foF2_esr']
            iono = cond_data['foF2_ionosonde']
            corr, _ = stats.pearsonr(esr, iono)
            rmse = np.sqrt(mean_squared_error(iono, esr))
            bias = np.mean(esr - iono)
            
            geomag_stats.append([condition, len(cond_data), corr, rmse, bias])
            
            # Plot by geomagnetic condition
            color = colors.get(condition, 'gray')
            ax2.scatter(iono, esr, alpha=0.6, label=f'{condition} (r={corr:.3f})', 
                       s=2, color=color)
    
    ax2.plot([min_val, max_val], [min_val, max_val], 'k--', alpha=0.8, label='1:1 line')
    ax2.set_xlabel('Ionosonde foF2 (MHz)')
    ax2.set_ylabel('ESR foF2 (MHz)')
    ax2.set_title('Performance by Geomagnetic Condition')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    results['geomagnetic'] = geomag_stats
    
    # Analysis by local time (binned)
    ax3 = axes[0, 2]
    time_bins = [(0, 6), (6, 12), (12, 18), (18, 24)]
    time_labels = ['Night (0-6h)', 'Morning (6-12h)', 'Day (12-18h)', 'Evening (18-24h)']
    time_stats = []
    
    for (start, end), label in zip(time_bins, time_labels):
        time_mask = (overlap_data['local_time'] >= start) & (overlap_data['local_time'] < end)
        time_data = overlap_data[time_mask]
        
        if len(time_data) > 10:
            esr = time_data['foF2_esr']
            iono = time_data['foF2_ionosonde']
            corr, _ = stats.pearsonr(esr, iono)
            rmse = np.sqrt(mean_squared_error(iono, esr))
            bias = np.mean(esr - iono)
            
            time_stats.append([label, len(time_data), corr, rmse, bias])
            
            # Plot by time period
            ax3.scatter(iono, esr, alpha=0.6, label=f'{label} (r={corr:.3f})', s=2)
    
    ax3.plot([min_val, max_val], [min_val, max_val], 'k--', alpha=0.8, label='1:1 line')
    ax3.set_xlabel('Ionosonde foF2 (MHz)')
    ax3.set_ylabel('ESR foF2 (MHz)')
    ax3.set_title('Performance by Local Time')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    results['time'] = time_stats
    
    # Plot 4: RMSE comparison by condition
    ax4 = axes[1, 0]
    
    # Combine all stats for plotting
    all_conditions = []
    all_rmse = []
    all_labels = []
    
    for category, stats_list in results.items():
        for stat in stats_list:
            all_conditions.append(category)
            all_rmse.append(stat[3])  # RMSE is index 3
            all_labels.append(stat[0])  # Label is index 0
    
    # Create bar plot
    x_pos = np.arange(len(all_rmse))
    bars = ax4.bar(x_pos, all_rmse, color=['skyblue', 'lightgreen', 'lightcoral', 'gold', 
                                           'plum', 'lightgray', 'orange', 'pink'][:len(all_rmse)])
    ax4.set_xlabel('Conditions')
    ax4.set_ylabel('RMSE (MHz)')
    ax4.set_title('RMSE by Different Conditions')
    ax4.set_xticks(x_pos)
    ax4.set_xticklabels([label.split('(')[0][:8] for label in all_labels], rotation=45)
    ax4.grid(True, alpha=0.3, axis='y')
    
    # Plot 5: Correlation comparison
    ax5 = axes[1, 1]
    all_corr = [stat[2] for stats_list in results.values() for stat in stats_list]
    bars = ax5.bar(x_pos, all_corr, color=['skyblue', 'lightgreen', 'lightcoral', 'gold', 
                                           'plum', 'lightgray', 'orange', 'pink'][:len(all_corr)])
    ax5.set_xlabel('Conditions')
    ax5.set_ylabel('Correlation Coefficient')
    ax5.set_title('Correlation by Different Conditions')
    ax5.set_xticks(x_pos)
    ax5.set_xticklabels([label.split('(')[0][:8] for label in all_labels], rotation=45)
    ax5.grid(True, alpha=0.3, axis='y')
    ax5.set_ylim(0, 1)
    
    # Plot 6: Summary statistics table
    ax6 = axes[1, 2]
    ax6.axis('off')
    
    # Create summary table
    summary_data = []
    for category, stats_list in results.items():
        for stat in stats_list:
            summary_data.append([
                f"{stat[0][:12]}", # Condition name (truncated)
                f"{stat[1]:,}",    # N points
                f"{stat[2]:.3f}",  # Correlation
                f"{stat[3]:.3f}",  # RMSE
                f"{stat[4]:.3f}"   # Bias
            ])
    
    if summary_data:
        table = ax6.table(cellText=summary_data[:8],  # Limit to first 8 rows
                         colLabels=['Condition', 'N', 'r', 'RMSE', 'Bias'],
                         cellLoc='center',
                         loc='center')
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1, 1.5)
        ax6.set_title('Performance Summary by Condition', pad=20)
    
    plt.tight_layout()
    plt.savefig('./output/phase3_cross_validation.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Print summary
    print(f"   >> Cross-validation results:")
    for category, stats_list in results.items():
        print(f"      {category.capitalize()} analysis:")
        for stat in stats_list:
            print(f"        {stat[0]}: N={stat[1]:,}, r={stat[2]:.3f}, RMSE={stat[3]:.3f} MHz")
    
    return results

def uncertainty_quantification(overlap_data):
    """3.3 Uncertainty quantification and error analysis"""
    print("\n>> 3.3 ANALYZING UNCERTAINTY QUANTIFICATION AND ERROR ANALYSIS")
    
    if overlap_data is None or len(overlap_data) < 100:
        print("   >> Warning: Insufficient data for uncertainty analysis")
        return None
    
    # Calculate uncertainties and errors
    esr_fof2 = overlap_data['foF2_esr']
    iono_fof2 = overlap_data['foF2_ionosonde']
    differences = esr_fof2 - iono_fof2
    
    # Statistical uncertainty measures
    mean_diff = np.mean(differences)
    std_diff = np.std(differences)
    sem_diff = stats.sem(differences)  # Standard error of mean
    
    # Confidence intervals
    confidence_95 = stats.norm.interval(0.95, loc=mean_diff, scale=sem_diff)
    confidence_99 = stats.norm.interval(0.99, loc=mean_diff, scale=sem_diff)
    
    # Percentile-based uncertainties
    percentiles = [1, 5, 10, 25, 50, 75, 90, 95, 99]
    percentile_values = np.percentile(np.abs(differences), percentiles)
    
    # Error propagation analysis (assuming 5% uncertainty in both measurements)
    esr_uncertainty = 0.05 * esr_fof2  # 5% relative uncertainty
    iono_uncertainty = 0.05 * iono_fof2  # 5% relative uncertainty
    combined_uncertainty = np.sqrt(esr_uncertainty**2 + iono_uncertainty**2)
    
    print(f"   >> Uncertainty analysis results:")
    print(f"      Mean difference: {mean_diff:.3f} ± {sem_diff:.3f} MHz")
    print(f"      Standard deviation: {std_diff:.3f} MHz")
    print(f"      95% confidence interval: [{confidence_95[0]:.3f}, {confidence_95[1]:.3f}] MHz")
    print(f"      99% confidence interval: [{confidence_99[0]:.3f}, {confidence_99[1]:.3f}] MHz")
    print(f"      90th percentile absolute error: {percentile_values[6]:.3f} MHz")
    
    # Create uncertainty analysis plots
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('Uncertainty Quantification and Error Analysis', fontsize=16, fontweight='bold')
    
    # Plot 1: Error distribution with uncertainty bounds
    ax1 = axes[0, 0]
    ax1.hist(differences, bins=50, alpha=0.7, density=True, color='lightblue')
    
    # Add statistical measures
    ax1.axvline(mean_diff, color='red', linestyle='-', linewidth=2, 
               label=f'Mean: {mean_diff:.3f}')
    ax1.axvline(mean_diff + std_diff, color='red', linestyle='--', 
               label=f'±1σ: ±{std_diff:.3f}')
    ax1.axvline(mean_diff - std_diff, color='red', linestyle='--')
    ax1.axvline(confidence_95[0], color='green', linestyle=':', 
               label=f'95% CI: [{confidence_95[0]:.3f}, {confidence_95[1]:.3f}]')
    ax1.axvline(confidence_95[1], color='green', linestyle=':')
    
    ax1.set_xlabel('Error (ESR - Ionosonde) MHz')
    ax1.set_ylabel('Probability Density')
    ax1.set_title('Error Distribution with Uncertainty Bounds')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Absolute error vs measurement value
    ax2 = axes[0, 1]
    abs_errors = np.abs(differences)
    mean_values = (esr_fof2 + iono_fof2) / 2
    
    ax2.scatter(mean_values, abs_errors, alpha=0.5, s=2)
    
    # Add percentile lines
    for p, pval in zip([50, 90, 95], [percentile_values[4], percentile_values[6], percentile_values[7]]):
        ax2.axhline(pval, color='red', linestyle='--', alpha=0.7, 
                   label=f'{p}th percentile: {pval:.3f}')
    
    ax2.set_xlabel('Mean foF2 (MHz)')
    ax2.set_ylabel('Absolute Error (MHz)')
    ax2.set_title('Absolute Error vs Measurement Value')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Q-Q plot for normality check
    ax3 = axes[0, 2]
    stats.probplot(differences, dist="norm", plot=ax3)
    ax3.set_title('Q-Q Plot: Normality Check of Errors')
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Uncertainty propagation
    ax4 = axes[1, 0]
    ax4.scatter(combined_uncertainty, abs_errors, alpha=0.5, s=2)
    
    # Add 1:1 line
    max_unc = combined_uncertainty.max()
    ax4.plot([0, max_unc], [0, max_unc], 'r--', alpha=0.8, label='1:1 line')
    
    # Calculate correlation between predicted and observed uncertainties
    unc_corr, _ = stats.pearsonr(combined_uncertainty, abs_errors)
    ax4.text(0.05, 0.95, f'r = {unc_corr:.3f}', transform=ax4.transAxes, 
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    ax4.set_xlabel('Predicted Combined Uncertainty (MHz)')
    ax4.set_ylabel('Observed Absolute Error (MHz)')
    ax4.set_title('Uncertainty Propagation Analysis')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    # Plot 5: Error percentiles
    ax5 = axes[1, 1]
    ax5.plot(percentiles, percentile_values, 'bo-', linewidth=2, markersize=6)
    ax5.set_xlabel('Percentile')
    ax5.set_ylabel('Absolute Error (MHz)')
    ax5.set_title('Error Percentiles')
    ax5.grid(True, alpha=0.3)
    
    # Add key percentile values as text
    for p, pval in zip([90, 95, 99], [percentile_values[6], percentile_values[7], percentile_values[8]]):
        ax5.annotate(f'{p}%: {pval:.3f}', xy=(p, pval), xytext=(10, 10),
                    textcoords='offset points', fontsize=9,
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.7))
    
    # Plot 6: Uncertainty summary table
    ax6 = axes[1, 2]
    ax6.axis('off')
    
    uncertainty_data = [
        ['Mean Error', f'{mean_diff:.3f} MHz'],
        ['Standard Deviation', f'{std_diff:.3f} MHz'],
        ['Standard Error of Mean', f'{sem_diff:.4f} MHz'],
        ['95% Confidence Interval', f'[{confidence_95[0]:.3f}, {confidence_95[1]:.3f}]'],
        ['99% Confidence Interval', f'[{confidence_99[0]:.3f}, {confidence_99[1]:.3f}]'],
        ['Median Absolute Error', f'{percentile_values[4]:.3f} MHz'],
        ['90th Percentile Error', f'{percentile_values[6]:.3f} MHz'],
        ['95th Percentile Error', f'{percentile_values[7]:.3f} MHz'],
        ['99th Percentile Error', f'{percentile_values[8]:.3f} MHz'],
        ['Uncertainty Correlation', f'{unc_corr:.3f}']
    ]
    
    table = ax6.table(cellText=uncertainty_data,
                     colLabels=['Uncertainty Metric', 'Value'],
                     cellLoc='left',
                     loc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.5)
    ax6.set_title('Uncertainty Summary', pad=20)
    
    plt.tight_layout()
    plt.savefig('./output/phase3_uncertainty_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return {
        'mean_error': mean_diff,
        'std_error': std_diff,
        'sem_error': sem_diff,
        'confidence_95': confidence_95,
        'confidence_99': confidence_99,
        'percentiles': dict(zip(percentiles, percentile_values)),
        'uncertainty_correlation': unc_corr
    }

def measurement_technique_comparison(overlap_data):
    """3.4 Measurement technique comparison study"""
    print("\n>> 3.4 ANALYZING MEASUREMENT TECHNIQUE COMPARISON")
    
    if overlap_data is None or len(overlap_data) < 100:
        print("   >> Warning: Insufficient data for technique comparison")
        return None
    
    # Analysis of measurement characteristics
    esr_fof2 = overlap_data['foF2_esr']
    iono_fof2 = overlap_data['foF2_ionosonde']
    
    # Temporal resolution comparison (calculate variability)
    # Group by time periods to analyze measurement stability
    overlap_data_sorted = overlap_data.sort_values('datetime')
    
    # Calculate rolling statistics for technique comparison
    window_size = 10  # 10-point rolling window
    
    if len(overlap_data_sorted) > window_size:
        esr_rolling_std = overlap_data_sorted['foF2_esr'].rolling(window=window_size).std()
        iono_rolling_std = overlap_data_sorted['foF2_ionosonde'].rolling(window=window_size).std()
        
        # Remove NaN values
        valid_mask = esr_rolling_std.notna() & iono_rolling_std.notna()
        esr_rolling_std = esr_rolling_std[valid_mask]
        iono_rolling_std = iono_rolling_std[valid_mask]
        
        # Calculate technique stability metrics
        esr_variability = np.mean(esr_rolling_std)
        iono_variability = np.mean(iono_rolling_std)
        
        # Sensitivity analysis - response to geomagnetic conditions
        quiet_mask = overlap_data['geomag_condition'] == 'Quiet'
        disturbed_mask = overlap_data['geomag_condition'].isin(['Disturbed', 'Storm'])
        
        if quiet_mask.sum() > 10 and disturbed_mask.sum() > 10:
            esr_quiet_std = overlap_data[quiet_mask]['foF2_esr'].std()
            esr_disturbed_std = overlap_data[disturbed_mask]['foF2_esr'].std()
            iono_quiet_std = overlap_data[quiet_mask]['foF2_ionosonde'].std()
            iono_disturbed_std = overlap_data[disturbed_mask]['foF2_ionosonde'].std()
            
            esr_sensitivity = (esr_disturbed_std - esr_quiet_std) / esr_quiet_std * 100
            iono_sensitivity = (iono_disturbed_std - iono_quiet_std) / iono_quiet_std * 100
        else:
            esr_sensitivity = iono_sensitivity = np.nan
            esr_quiet_std = esr_disturbed_std = iono_quiet_std = iono_disturbed_std = np.nan
    else:
        esr_variability = iono_variability = np.nan
        esr_rolling_std = iono_rolling_std = np.array([])
        esr_sensitivity = iono_sensitivity = np.nan
        esr_quiet_std = esr_disturbed_std = iono_quiet_std = iono_disturbed_std = np.nan
    
    print(f"   >> Technique comparison results:")
    print(f"      ESR measurement variability: {esr_variability:.3f} MHz")
    print(f"      Ionosonde measurement variability: {iono_variability:.3f} MHz")
    print(f"      ESR geomagnetic sensitivity: {esr_sensitivity:.1f}%")
    print(f"      Ionosonde geomagnetic sensitivity: {iono_sensitivity:.1f}%")
    
    # Create technique comparison plots
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('Measurement Technique Comparison Study', fontsize=16, fontweight='bold')
    
    # Plot 1: Dynamic range comparison
    ax1 = axes[0, 0]
    
    # Create box plots for dynamic range
    ax1.boxplot([esr_fof2, iono_fof2], labels=['ESR', 'Ionosonde'], patch_artist=True,
               boxprops=dict(facecolor='lightblue', alpha=0.7),
               medianprops=dict(color='red', linewidth=2))
    
    ax1.set_ylabel('foF2 (MHz)')
    ax1.set_title('Dynamic Range Comparison')
    ax1.grid(True, alpha=0.3)
    
    # Add statistics text
    esr_range = esr_fof2.max() - esr_fof2.min()
    iono_range = iono_fof2.max() - iono_fof2.min()
    ax1.text(0.05, 0.95, f'ESR range: {esr_range:.2f} MHz\nIonosonde range: {iono_range:.2f} MHz',
             transform=ax1.transAxes, bbox=dict(boxstyle='round', facecolor='white', alpha=0.8),
             verticalalignment='top')
    
    # Plot 2: Temporal variability comparison
    ax2 = axes[0, 1]
    
    if len(esr_rolling_std) > 0 and len(iono_rolling_std) > 0:
        ax2.hist(esr_rolling_std, bins=30, alpha=0.6, label='ESR', density=True, color='blue')
        ax2.hist(iono_rolling_std, bins=30, alpha=0.6, label='Ionosonde', density=True, color='red')
        ax2.axvline(esr_variability, color='blue', linestyle='--', 
                   label=f'ESR mean: {esr_variability:.3f}')
        ax2.axvline(iono_variability, color='red', linestyle='--', 
                   label=f'Ionosonde mean: {iono_variability:.3f}')
        
        ax2.set_xlabel('Rolling Standard Deviation (MHz)')
        ax2.set_ylabel('Probability Density')
        ax2.set_title('Temporal Variability Comparison')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
    else:
        ax2.text(0.5, 0.5, 'Insufficient data\nfor variability analysis', 
                transform=ax2.transAxes, ha='center', va='center')
        ax2.set_title('Temporal Variability Comparison')
    
    # Plot 3: Sensitivity to geomagnetic conditions
    ax3 = axes[0, 2]
    
    if not np.isnan(esr_sensitivity) and not np.isnan(iono_sensitivity):
        techniques = ['ESR', 'Ionosonde']
        sensitivities = [esr_sensitivity, iono_sensitivity]
        colors = ['blue', 'red']
        
        bars = ax3.bar(techniques, sensitivities, color=colors, alpha=0.7)
        ax3.set_ylabel('Sensitivity to Disturbances (%)')
        ax3.set_title('Geomagnetic Sensitivity Comparison')
        ax3.grid(True, alpha=0.3, axis='y')
        
        # Add value labels on bars
        for bar, sensitivity in zip(bars, sensitivities):
            height = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width()/2., height,
                    f'{sensitivity:.1f}%', ha='center', va='bottom' if height >= 0 else 'top')
    else:
        ax3.text(0.5, 0.5, 'Insufficient data\nfor sensitivity analysis', 
                transform=ax3.transAxes, ha='center', va='center')
        ax3.set_title('Geomagnetic Sensitivity Comparison')
    
    # Plot 4: Measurement precision comparison
    ax4 = axes[1, 0]
    
    # Calculate measurement precision as coefficient of variation for same time periods
    # Group measurements by 1-hour periods
    overlap_data_hourly = overlap_data.copy()
    overlap_data_hourly['hour'] = overlap_data_hourly['datetime'].dt.floor('H')
    
    hourly_groups = overlap_data_hourly.groupby('hour')
    esr_precision = []
    iono_precision = []
    
    for _, group in hourly_groups:
        if len(group) > 1:  # Need multiple measurements for precision calculation
            esr_cv = group['foF2_esr'].std() / group['foF2_esr'].mean()
            iono_cv = group['foF2_ionosonde'].std() / group['foF2_ionosonde'].mean()
            esr_precision.append(esr_cv)
            iono_precision.append(iono_cv)
    
    if len(esr_precision) > 0 and len(iono_precision) > 0:
        ax4.scatter(esr_precision, iono_precision, alpha=0.6, s=20)
        
        # Add 1:1 line
        max_prec = max(max(esr_precision), max(iono_precision))
        ax4.plot([0, max_prec], [0, max_prec], 'r--', alpha=0.8, label='1:1 line')
        
        # Calculate correlation
        prec_corr, _ = stats.pearsonr(esr_precision, iono_precision)
        ax4.text(0.05, 0.95, f'r = {prec_corr:.3f}', transform=ax4.transAxes,
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        ax4.set_xlabel('ESR Coefficient of Variation')
        ax4.set_ylabel('Ionosonde Coefficient of Variation')
        ax4.set_title('Measurement Precision Comparison')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
    else:
        ax4.text(0.5, 0.5, 'Insufficient data\nfor precision analysis', 
                transform=ax4.transAxes, ha='center', va='center')
        ax4.set_title('Measurement Precision Comparison')
    
    # Plot 5: Frequency response comparison (if data available)
    ax5 = axes[1, 1]
    
    # Simple frequency analysis using temporal differences
    if len(overlap_data_sorted) > 10:
        time_diffs = overlap_data_sorted['datetime'].diff().dt.total_seconds()
        valid_time_mask = (time_diffs > 0) & (time_diffs < 3600)  # Within 1 hour
        
        if valid_time_mask.sum() > 5:
            esr_changes = overlap_data_sorted['foF2_esr'].diff()[valid_time_mask]
            iono_changes = overlap_data_sorted['foF2_ionosonde'].diff()[valid_time_mask]
            time_intervals = time_diffs[valid_time_mask]
            
            # Calculate rate of change
            esr_rates = np.abs(esr_changes / time_intervals * 3600)  # MHz/hour
            iono_rates = np.abs(iono_changes / time_intervals * 3600)  # MHz/hour
            
            ax5.scatter(iono_rates, esr_rates, alpha=0.6, s=10)
            
            # Add statistics
            max_rate = max(esr_rates.max(), iono_rates.max())
            ax5.plot([0, max_rate], [0, max_rate], 'r--', alpha=0.8, label='1:1 line')
            
            rate_corr, _ = stats.pearsonr(iono_rates, esr_rates)
            ax5.text(0.05, 0.95, f'r = {rate_corr:.3f}', transform=ax5.transAxes,
                    bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
            
            ax5.set_xlabel('Ionosonde Rate of Change (MHz/hour)')
            ax5.set_ylabel('ESR Rate of Change (MHz/hour)')
            ax5.set_title('Dynamic Response Comparison')
            ax5.legend()
            ax5.grid(True, alpha=0.3)
        else:
            ax5.text(0.5, 0.5, 'Insufficient temporal data\nfor rate analysis', 
                    transform=ax5.transAxes, ha='center', va='center')
            ax5.set_title('Dynamic Response Comparison')
    else:
        ax5.text(0.5, 0.5, 'Insufficient data\nfor frequency analysis', 
                transform=ax5.transAxes, ha='center', va='center')
        ax5.set_title('Dynamic Response Comparison')
    
    # Plot 6: Technique characteristics summary
    ax6 = axes[1, 2]
    ax6.axis('off')
    
    # Create comparison table
    comparison_data = [
        ['Characteristic', 'ESR', 'Ionosonde'],
        ['Mean Value (MHz)', f'{esr_fof2.mean():.3f}', f'{iono_fof2.mean():.3f}'],
        ['Standard Deviation (MHz)', f'{esr_fof2.std():.3f}', f'{iono_fof2.std():.3f}'],
        ['Dynamic Range (MHz)', f'{esr_range:.3f}', f'{iono_range:.3f}'],
        ['Measurement Variability', f'{esr_variability:.3f}', f'{iono_variability:.3f}'],
        ['Geomagnetic Sensitivity (%)', f'{esr_sensitivity:.1f}', f'{iono_sensitivity:.1f}'],
        ['Data Points', f'{len(esr_fof2):,}', f'{len(iono_fof2):,}']
    ]
    
    # Convert to separate arrays for table
    headers = comparison_data[0]
    data_rows = comparison_data[1:]
    
    table = ax6.table(cellText=data_rows,
                     colLabels=headers,
                     cellLoc='center',
                     loc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.5)
    ax6.set_title('Technique Characteristics Summary', pad=20)
    
    plt.tight_layout()
    plt.savefig('./output/phase3_technique_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return {
        'esr_variability': esr_variability,
        'iono_variability': iono_variability,
        'esr_sensitivity': esr_sensitivity,
        'iono_sensitivity': iono_sensitivity,
        'dynamic_ranges': {'esr': esr_range, 'ionosonde': iono_range},
        'mean_values': {'esr': esr_fof2.mean(), 'ionosonde': iono_fof2.mean()},
        'std_values': {'esr': esr_fof2.std(), 'ionosonde': iono_fof2.std()}
    }

def main():
    """Main analysis function for Phase 3"""
    print("=" * 60)
    print(">> PHASE 3: MULTI-INSTRUMENT VALIDATION")
    print("=" * 60)
    
    # Load data
    df = load_processed_data()
    if df is None:
        return
    
    # Add time variables
    df = add_time_variables(df)
    
    # Identify overlapping data
    overlap_data = identify_overlapping_data(df)
    
    if overlap_data is None:
        print(">> Warning: No overlapping data found. Cannot proceed with validation.")
        return
    
    # Ensure output directory exists
    import os
    os.makedirs('./output', exist_ok=True)
    
    # Run all Phase 3 analyses
    print("\n>> Starting Phase 3 analyses...")
    
    # 3.1 ESR vs ionosonde statistical comparison
    comparison_stats = esr_ionosonde_statistical_comparison(overlap_data)
    
    # 3.2 Cross-validation during overlapping periods
    cross_validation_results = cross_validation_analysis(overlap_data)
    
    # 3.3 Uncertainty quantification and error analysis
    uncertainty_results = uncertainty_quantification(overlap_data)
    
    # 3.4 Measurement technique comparison study
    technique_results = measurement_technique_comparison(overlap_data)
    
    print("\n>> PHASE 3 ANALYSIS COMPLETE!")
    print(">> Output files saved to ./output/")
    print("   - phase3_esr_ionosonde_comparison.png")
    print("   - phase3_cross_validation.png")
    print("   - phase3_uncertainty_analysis.png")
    print("   - phase3_technique_comparison.png")
    
    print("\n>> KEY FINDINGS SUMMARY:")
    if comparison_stats:
        print(f"   >> ESR-Ionosonde correlation: r = {comparison_stats['correlation']:.3f}")
        print(f"   >> Mean bias: {comparison_stats['bias']:.3f} MHz ({comparison_stats['relative_bias']:.1f}%)")
        print(f"   >> RMSE: {comparison_stats['rmse']:.3f} MHz")
    print("   >> Cross-validation performance quantified")
    print("   >> Uncertainty bounds established")
    print("   >> Technique characteristics compared")
    print("\n>> Ready for Phase 4: Predictive Model Development!")

if __name__ == "__main__":
    main()
