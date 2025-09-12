#!/usr/bin/env python3
"""
PHASE 2: GEOMAGNETIC RESPONSE ANALYSIS
======================================

Paper 1 Analysis - Ionospheric Response Characterization
Covering:
2.1 Storm-time vs quiet-time comparisons
2.2 Superposed epoch analysis for Kp events
2.3 Time lag analysis (space weather → ionosphere)
2.4 Altitude-dependent storm responses

Author: PhD Student - Ionosphere Research
Date: January 2025
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
from scipy import stats
from scipy.interpolate import interp1d
import warnings
warnings.filterwarnings('ignore')

# Set plotting style
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

def load_processed_data():
    """Load the final processed dataset"""
    print(">> Loading processed ionosphere dataset...")
    try:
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

def define_geomagnetic_conditions(df):
    """Define geomagnetic activity levels based on Kp index"""
    conditions = {}
    
    # Quiet conditions (Kp <= 2)
    conditions['quiet'] = df[df['Kp'] <= 2.0].copy()
    
    # Moderate conditions (2 < Kp <= 4)
    conditions['moderate'] = df[(df['Kp'] > 2.0) & (df['Kp'] <= 4.0)].copy()
    
    # Disturbed conditions (4 < Kp <= 6)
    conditions['disturbed'] = df[(df['Kp'] > 4.0) & (df['Kp'] <= 6.0)].copy()
    
    # Storm conditions (Kp > 6)
    conditions['storm'] = df[df['Kp'] > 6.0].copy()
    
    print(">> Geomagnetic condition statistics:")
    for condition, data in conditions.items():
        print(f"   {condition.capitalize()}: {len(data):,} records ({len(data)/len(df)*100:.1f}%)")
    
    return conditions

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
    
    return df

def analyze_storm_quiet_comparison(conditions):
    """2.1 Storm-time vs quiet-time comparisons"""
    print("\n>> 2.1 ANALYZING STORM-TIME VS QUIET-TIME COMPARISONS")
    
    # Focus on F2 region (200-400 km)
    f2_conditions = {}
    for condition, data in conditions.items():
        f2_mask = (data['ALT'] >= 200) & (data['ALT'] <= 400)
        f2_conditions[condition] = data[f2_mask].copy()
    
    # Create comparison plots
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('Storm-time vs Quiet-time Ionospheric Comparisons', fontsize=16, fontweight='bold')
    
    # Plot 1: foF2 distributions by geomagnetic condition
    ax1 = axes[0, 0]
    colors = {'quiet': 'blue', 'moderate': 'green', 'disturbed': 'orange', 'storm': 'red'}
    
    for condition, data in f2_conditions.items():
        if len(data) > 100:  # Only plot if enough data
            ax1.hist(data['foF2_esr'], bins=50, alpha=0.6, label=condition.capitalize(), 
                    density=True, color=colors[condition])
    
    ax1.set_xlabel('foF2 (MHz)')
    ax1.set_ylabel('Probability Density')
    ax1.set_title('foF2 Distributions by Geomagnetic Condition')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim(0, 10)
    
    # Plot 2: Box plots of foF2 by condition
    ax2 = axes[0, 1]
    box_data = []
    box_labels = []
    
    for condition, data in f2_conditions.items():
        if len(data) > 100:
            box_data.append(data['foF2_esr'].dropna())
            box_labels.append(condition.capitalize())
    
    bp = ax2.boxplot(box_data, labels=box_labels, patch_artist=True)
    for patch, condition in zip(bp['boxes'], ['quiet', 'moderate', 'disturbed', 'storm']):
        if condition in colors:
            patch.set_facecolor(colors[condition])
            patch.set_alpha(0.7)
    
    ax2.set_ylabel('foF2 (MHz)')
    ax2.set_title('foF2 Variability by Geomagnetic Condition')
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Electron density comparison
    ax3 = axes[0, 2]
    for condition, data in f2_conditions.items():
        if len(data) > 100:
            ax3.hist(data['NE']/1e11, bins=50, alpha=0.6, label=condition.capitalize(), 
                    density=True, color=colors[condition])
    
    ax3.set_xlabel('Electron Density (x10^11 m^-3)')
    ax3.set_ylabel('Probability Density')
    ax3.set_title('Electron Density by Geomagnetic Condition')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    ax3.set_xlim(0, 2)
    
    # Plot 4: Ion temperature comparison
    ax4 = axes[1, 0]
    for condition, data in f2_conditions.items():
        if len(data) > 100:
            ax4.hist(data['TI'], bins=50, alpha=0.6, label=condition.capitalize(), 
                    density=True, color=colors[condition])
    
    ax4.set_xlabel('Ion Temperature (K)')
    ax4.set_ylabel('Probability Density')
    ax4.set_title('Ion Temperature by Geomagnetic Condition')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    ax4.set_xlim(500, 3000)
    
    # Plot 5: Ion velocity comparison
    ax5 = axes[1, 1]
    for condition, data in f2_conditions.items():
        if len(data) > 100:
            ax5.hist(data['VO'], bins=50, alpha=0.6, label=condition.capitalize(), 
                    density=True, color=colors[condition])
    
    ax5.set_xlabel('Ion Velocity (m/s)')
    ax5.set_ylabel('Probability Density')
    ax5.set_title('Ion Velocity by Geomagnetic Condition')
    ax5.legend()
    ax5.grid(True, alpha=0.3)
    ax5.set_xlim(-200, 200)
    
    # Plot 6: Statistics summary table
    ax6 = axes[1, 2]
    ax6.axis('off')
    
    # Calculate summary statistics
    stats_data = []
    for condition, data in f2_conditions.items():
        if len(data) > 100:
            stats_data.append([
                condition.capitalize(),
                f"{data['foF2_esr'].mean():.2f}",
                f"{data['foF2_esr'].std():.2f}",
                f"{data['NE'].mean()/1e11:.2f}",
                f"{data['TI'].mean():.0f}",
                f"{len(data):,}"
            ])
    
    if stats_data:
        table = ax6.table(cellText=stats_data,
                         colLabels=['Condition', 'foF2 Mean', 'foF2 Std', 'Ne Mean', 'Ti Mean', 'N Points'],
                         cellLoc='center',
                         loc='center')
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1, 2)
        ax6.set_title('Summary Statistics', pad=20)
    
    plt.tight_layout()
    plt.savefig('./output/phase2_storm_quiet_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Print statistical significance tests
    print("   >> Statistical significance tests (foF2):")
    if len(f2_conditions['quiet']) > 100 and len(f2_conditions['storm']) > 100:
        quiet_fof2 = f2_conditions['quiet']['foF2_esr'].dropna()
        storm_fof2 = f2_conditions['storm']['foF2_esr'].dropna()
        
        # Mann-Whitney U test (non-parametric)
        statistic, p_value = stats.mannwhitneyu(quiet_fof2, storm_fof2, alternative='two-sided')
        print(f"      Quiet vs Storm: p = {p_value:.2e}")
        
        if p_value < 0.05:
            print(f"      >> Significant difference detected!")
            print(f"      Quiet mean: {quiet_fof2.mean():.2f} MHz")
            print(f"      Storm mean: {storm_fof2.mean():.2f} MHz")
            print(f"      Relative change: {(storm_fof2.mean() - quiet_fof2.mean())/quiet_fof2.mean()*100:.1f}%")
    
    return f2_conditions

def analyze_superposed_epoch(df):
    """2.2 Superposed epoch analysis for Kp events"""
    print("\n>> 2.2 ANALYZING SUPERPOSED EPOCH FOR KP EVENTS")
    
    # Focus on F2 region
    f2_mask = (df['ALT'] >= 200) & (df['ALT'] <= 400)
    f2_data = df[f2_mask].copy()
    
    # Create 5-minute averages for cleaner analysis
    f2_data_5min = f2_data.groupby(f2_data['time_5min']).agg({
        'foF2_esr': 'mean',
        'NE': 'mean', 
        'TI': 'mean',
        'VO': 'mean',
        'Kp': 'mean',
        'AE': 'mean',
        'datetime': 'first'
    }).reset_index()
    
    # Identify Kp events (Kp >= 5.0)
    kp_events = f2_data_5min[f2_data_5min['Kp'] >= 5.0]['datetime'].dt.floor('H').unique()
    
    print(f"   >> Found {len(kp_events)} Kp events (Kp >= 5.0)")
    
    if len(kp_events) < 5:
        print("   >> Warning: Too few events for robust superposed epoch analysis")
        return None
    
    # Superposed epoch analysis
    epoch_hours = range(-24, 49)  # 24 hours before to 48 hours after
    epoch_data = {
        'foF2_esr': [],
        'NE': [],
        'TI': [],
        'VO': [],
        'Kp': [],
        'AE': []
    }
    
    valid_events = 0
    
    for event_time in kp_events[:20]:  # Limit to first 20 events for computational efficiency
        event_data = {'hour': [], 'foF2_esr': [], 'NE': [], 'TI': [], 'VO': [], 'Kp': [], 'AE': []}
        
        complete_event = True
        for hour_offset in epoch_hours:
            target_time = event_time + pd.Timedelta(hours=hour_offset)
            
            # Find data within ±30 minutes of target time
            time_window = f2_data_5min[
                (f2_data_5min['datetime'] >= target_time - pd.Timedelta(minutes=30)) &
                (f2_data_5min['datetime'] <= target_time + pd.Timedelta(minutes=30))
            ]
            
            if len(time_window) > 0:
                event_data['hour'].append(hour_offset)
                event_data['foF2_esr'].append(time_window['foF2_esr'].mean())
                event_data['NE'].append(time_window['NE'].mean())
                event_data['TI'].append(time_window['TI'].mean())
                event_data['VO'].append(time_window['VO'].mean())
                event_data['Kp'].append(time_window['Kp'].mean())
                event_data['AE'].append(time_window['AE'].mean())
            else:
                complete_event = False
                break
        
        if complete_event and len(event_data['hour']) == len(epoch_hours):
            valid_events += 1
            for param in epoch_data.keys():
                if len(epoch_data[param]) == 0:
                    epoch_data[param] = [[] for _ in range(len(epoch_hours))]
                for i, value in enumerate(event_data[param]):
                    epoch_data[param][i].append(value)
    
    print(f"   >> Using {valid_events} complete events for analysis")
    
    if valid_events < 3:
        print("   >> Warning: Too few complete events for analysis")
        return None
    
    # Calculate mean and standard error for each parameter
    epoch_results = {}
    for param in epoch_data.keys():
        means = []
        stds = []
        for hour_data in epoch_data[param]:
            if len(hour_data) > 0:
                means.append(np.mean(hour_data))
                stds.append(np.std(hour_data) / np.sqrt(len(hour_data)))  # Standard error
            else:
                means.append(np.nan)
                stds.append(np.nan)
        
        epoch_results[param] = {'mean': means, 'std': stds}
    
    # Create superposed epoch plots
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle(f'Superposed Epoch Analysis (Kp >= 5.0, N={valid_events} events)', 
                 fontsize=16, fontweight='bold')
    
    # Plot 1: foF2 response
    ax1 = axes[0, 0]
    ax1.errorbar(epoch_hours, epoch_results['foF2_esr']['mean'], 
                yerr=epoch_results['foF2_esr']['std'], capsize=3, color='blue')
    ax1.axvline(0, color='red', linestyle='--', alpha=0.7, label='Event onset')
    ax1.set_xlabel('Hours from event onset')
    ax1.set_ylabel('foF2 (MHz)')
    ax1.set_title('foF2 Response to Geomagnetic Events')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Electron density response
    ax2 = axes[0, 1]
    ne_means = np.array(epoch_results['NE']['mean']) / 1e11
    ne_stds = np.array(epoch_results['NE']['std']) / 1e11
    ax2.errorbar(epoch_hours, ne_means, yerr=ne_stds, capsize=3, color='red')
    ax2.axvline(0, color='red', linestyle='--', alpha=0.7, label='Event onset')
    ax2.set_xlabel('Hours from event onset')
    ax2.set_ylabel('Electron Density (x10^11 m^-3)')
    ax2.set_title('Electron Density Response')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Ion temperature response
    ax3 = axes[0, 2]
    ax3.errorbar(epoch_hours, epoch_results['TI']['mean'], 
                yerr=epoch_results['TI']['std'], capsize=3, color='green')
    ax3.axvline(0, color='red', linestyle='--', alpha=0.7, label='Event onset')
    ax3.set_xlabel('Hours from event onset')
    ax3.set_ylabel('Ion Temperature (K)')
    ax3.set_title('Ion Temperature Response')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Ion velocity response
    ax4 = axes[1, 0]
    ax4.errorbar(epoch_hours, epoch_results['VO']['mean'], 
                yerr=epoch_results['VO']['std'], capsize=3, color='purple')
    ax4.axvline(0, color='red', linestyle='--', alpha=0.7, label='Event onset')
    ax4.set_xlabel('Hours from event onset')
    ax4.set_ylabel('Ion Velocity (m/s)')
    ax4.set_title('Ion Velocity Response')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    # Plot 5: Kp evolution
    ax5 = axes[1, 1]
    ax5.errorbar(epoch_hours, epoch_results['Kp']['mean'], 
                yerr=epoch_results['Kp']['std'], capsize=3, color='orange')
    ax5.axvline(0, color='red', linestyle='--', alpha=0.7, label='Event onset')
    ax5.set_xlabel('Hours from event onset')
    ax5.set_ylabel('Kp Index')
    ax5.set_title('Kp Evolution')
    ax5.legend()
    ax5.grid(True, alpha=0.3)
    
    # Plot 6: AE evolution
    ax6 = axes[1, 2]
    ax6.errorbar(epoch_hours, epoch_results['AE']['mean'], 
                yerr=epoch_results['AE']['std'], capsize=3, color='brown')
    ax6.axvline(0, color='red', linestyle='--', alpha=0.7, label='Event onset')
    ax6.set_xlabel('Hours from event onset')
    ax6.set_ylabel('AE Index (nT)')
    ax6.set_title('AE Evolution')
    ax6.legend()
    ax6.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('./output/phase2_superposed_epoch.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Calculate response metrics
    pre_event_fof2 = np.mean(epoch_results['foF2_esr']['mean'][-24:-1])  # 24-1 hours before
    peak_response_fof2 = np.min(epoch_results['foF2_esr']['mean'][0:24])  # 0-24 hours after
    
    print(f"   >> foF2 Response Metrics:")
    print(f"      Pre-event average: {pre_event_fof2:.2f} MHz")
    print(f"      Peak response: {peak_response_fof2:.2f} MHz")
    print(f"      Relative change: {(peak_response_fof2 - pre_event_fof2)/pre_event_fof2*100:.1f}%")
    
    return epoch_results

def analyze_time_lag(df):
    """2.3 Time lag analysis (space weather → ionosphere)"""
    print("\n>> 2.3 ANALYZING TIME LAG (SPACE WEATHER -> IONOSPHERE)")
    
    # Focus on F2 region and create hourly averages
    f2_mask = (df['ALT'] >= 200) & (df['ALT'] <= 400)
    f2_data = df[f2_mask].copy()
    
    # Create hourly averages
    hourly_data = f2_data.groupby(f2_data['datetime'].dt.floor('H')).agg({
        'foF2_esr': 'mean',
        'NE': 'mean',
        'TI': 'mean', 
        'VO': 'mean',
        'Kp': 'mean',
        'AE': 'mean',
        'datetime': 'first'
    }).reset_index(drop=True)
    
    # Remove rows with missing data
    hourly_data = hourly_data.dropna()
    
    print(f"   >> Using {len(hourly_data)} hourly data points")
    
    if len(hourly_data) < 100:
        print("   >> Warning: Insufficient data for lag analysis")
        return None
    
    # Cross-correlation analysis
    max_lag_hours = 24  # Look for lags up to 24 hours
    lags = range(-max_lag_hours, max_lag_hours + 1)
    
    # Parameters to analyze
    sw_params = ['Kp', 'AE']
    iono_params = ['foF2_esr', 'NE', 'TI', 'VO']
    
    correlations = {}
    
    for sw_param in sw_params:
        correlations[sw_param] = {}
        
        for iono_param in iono_params:
            sw_series = hourly_data[sw_param].values
            iono_series = hourly_data[iono_param].values
            
            # Calculate cross-correlation at different lags
            corr_values = []
            for lag in lags:
                if lag >= 0:
                    # Positive lag: SW leads ionosphere
                    sw_lagged = sw_series[:-lag] if lag > 0 else sw_series
                    iono_lagged = iono_series[lag:] if lag > 0 else iono_series
                else:
                    # Negative lag: ionosphere leads SW (unphysical but included for completeness)
                    sw_lagged = sw_series[-lag:]
                    iono_lagged = iono_series[:lag] if lag < 0 else iono_series
                
                if len(sw_lagged) > 10 and len(iono_lagged) > 10:
                    corr, _ = stats.pearsonr(sw_lagged, iono_lagged)
                    corr_values.append(corr)
                else:
                    corr_values.append(np.nan)
            
            correlations[sw_param][iono_param] = corr_values
    
    # Create lag analysis plots
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('Cross-Correlation Time Lag Analysis', fontsize=16, fontweight='bold')
    
    # Plot 1: Kp vs foF2 lag analysis
    ax1 = axes[0, 0]
    if 'Kp' in correlations and 'foF2_esr' in correlations['Kp']:
        ax1.plot(lags, correlations['Kp']['foF2_esr'], 'o-', color='blue', linewidth=2)
        ax1.axhline(0, color='black', linestyle='--', alpha=0.5)
        ax1.axvline(0, color='red', linestyle='--', alpha=0.5, label='No lag')
        ax1.set_xlabel('Lag (hours)')
        ax1.set_ylabel('Cross-correlation')
        ax1.set_title('Kp vs foF2 Cross-correlation')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Find peak correlation and lag
        max_corr_idx = np.nanargmax(np.abs(correlations['Kp']['foF2_esr']))
        max_lag = lags[max_corr_idx]
        max_corr = correlations['Kp']['foF2_esr'][max_corr_idx]
        ax1.plot(max_lag, max_corr, 'ro', markersize=8, label=f'Peak: {max_lag}h lag')
        ax1.legend()
    
    # Plot 2: AE vs foF2 lag analysis  
    ax2 = axes[0, 1]
    if 'AE' in correlations and 'foF2_esr' in correlations['AE']:
        ax2.plot(lags, correlations['AE']['foF2_esr'], 'o-', color='red', linewidth=2)
        ax2.axhline(0, color='black', linestyle='--', alpha=0.5)
        ax2.axvline(0, color='red', linestyle='--', alpha=0.5, label='No lag')
        ax2.set_xlabel('Lag (hours)')
        ax2.set_ylabel('Cross-correlation')
        ax2.set_title('AE vs foF2 Cross-correlation')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # Find peak correlation and lag
        max_corr_idx = np.nanargmax(np.abs(correlations['AE']['foF2_esr']))
        max_lag = lags[max_corr_idx]
        max_corr = correlations['AE']['foF2_esr'][max_corr_idx]
        ax2.plot(max_lag, max_corr, 'ro', markersize=8, label=f'Peak: {max_lag}h lag')
        ax2.legend()
    
    # Plot 3: Kp vs TI lag analysis
    ax3 = axes[1, 0]
    if 'Kp' in correlations and 'TI' in correlations['Kp']:
        ax3.plot(lags, correlations['Kp']['TI'], 'o-', color='green', linewidth=2)
        ax3.axhline(0, color='black', linestyle='--', alpha=0.5)
        ax3.axvline(0, color='red', linestyle='--', alpha=0.5, label='No lag')
        ax3.set_xlabel('Lag (hours)')
        ax3.set_ylabel('Cross-correlation')
        ax3.set_title('Kp vs Ion Temperature Cross-correlation')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
    
    # Plot 4: Summary of peak lags
    ax4 = axes[1, 1]
    ax4.axis('off')
    
    # Create summary table of peak lags
    lag_summary = []
    for sw_param in sw_params:
        for iono_param in iono_params:
            if sw_param in correlations and iono_param in correlations[sw_param]:
                corr_array = np.array(correlations[sw_param][iono_param])
                if not np.all(np.isnan(corr_array)):
                    max_corr_idx = np.nanargmax(np.abs(corr_array))
                    max_lag = lags[max_corr_idx]
                    max_corr = corr_array[max_corr_idx]
                    lag_summary.append([f"{sw_param} -> {iono_param}", f"{max_lag}h", f"{max_corr:.3f}"])
    
    if lag_summary:
        table = ax4.table(cellText=lag_summary,
                         colLabels=['Parameter Pair', 'Peak Lag', 'Max Correlation'],
                         cellLoc='center',
                         loc='center')
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1, 1.5)
        ax4.set_title('Peak Lag Summary', pad=20)
    
    plt.tight_layout()
    plt.savefig('./output/phase2_time_lag_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Print key findings
    print("   >> Key lag findings:")
    for summary in lag_summary:
        print(f"      {summary[0]}: {summary[1]} lag, r = {summary[2]}")
    
    return correlations

def analyze_altitude_storm_response(df):
    """2.4 Altitude-dependent storm responses"""
    print("\n>> 2.4 ANALYZING ALTITUDE-DEPENDENT STORM RESPONSES")
    
    # Define conditions
    quiet_mask = df['Kp'] <= 2.0
    storm_mask = df['Kp'] >= 5.0
    
    quiet_data = df[quiet_mask].copy()
    storm_data = df[storm_mask].copy()
    
    print(f"   >> Quiet periods: {len(quiet_data):,} points")
    print(f"   >> Storm periods: {len(storm_data):,} points")
    
    if len(storm_data) < 1000:
        print("   >> Warning: Limited storm data for altitude analysis")
    
    # Altitude binning (every 20 km)
    alt_bins = np.arange(80, 501, 20)
    alt_centers = alt_bins[:-1] + 10
    
    # Calculate altitude profiles for quiet and storm conditions
    quiet_profiles = []
    storm_profiles = []
    relative_changes = []
    
    for i in range(len(alt_bins)-1):
        alt_min, alt_max = alt_bins[i], alt_bins[i+1]
        
        quiet_alt = quiet_data[(quiet_data['ALT'] >= alt_min) & (quiet_data['ALT'] < alt_max)]
        storm_alt = storm_data[(storm_data['ALT'] >= alt_min) & (storm_data['ALT'] < alt_max)]
        
        if len(quiet_alt) > 10 and len(storm_alt) > 10:
            quiet_mean = {
                'foF2_esr': quiet_alt['foF2_esr'].mean(),
                'NE': quiet_alt['NE'].mean(),
                'TI': quiet_alt['TI'].mean(),
                'VO': quiet_alt['VO'].mean()
            }
            
            storm_mean = {
                'foF2_esr': storm_alt['foF2_esr'].mean(),
                'NE': storm_alt['NE'].mean(),
                'TI': storm_alt['TI'].mean(),
                'VO': storm_alt['VO'].mean()
            }
            
            rel_change = {}
            for param in ['foF2_esr', 'NE', 'TI', 'VO']:
                if quiet_mean[param] != 0:
                    rel_change[param] = (storm_mean[param] - quiet_mean[param]) / quiet_mean[param] * 100
                else:
                    rel_change[param] = 0
            
            quiet_profiles.append(quiet_mean)
            storm_profiles.append(storm_mean)
            relative_changes.append(rel_change)
        else:
            quiet_profiles.append(None)
            storm_profiles.append(None)
            relative_changes.append(None)
    
    # Create altitude response plots
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('Altitude-Dependent Storm Response Analysis', fontsize=16, fontweight='bold')
    
    # Plot 1: foF2 altitude profiles
    ax1 = axes[0, 0]
    quiet_fof2 = [p['foF2_esr'] if p else np.nan for p in quiet_profiles]
    storm_fof2 = [p['foF2_esr'] if p else np.nan for p in storm_profiles]
    
    ax1.plot(quiet_fof2, alt_centers, 'b-o', label='Quiet (Kp ≤ 2)', linewidth=2, markersize=4)
    ax1.plot(storm_fof2, alt_centers, 'r-s', label='Storm (Kp ≥ 5)', linewidth=2, markersize=4)
    ax1.set_xlabel('foF2 (MHz)')
    ax1.set_ylabel('Altitude (km)')
    ax1.set_title('foF2 Altitude Profiles')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(80, 500)
    
    # Plot 2: Electron density altitude profiles
    ax2 = axes[0, 1]
    quiet_ne = [p['NE']/1e11 if p else np.nan for p in quiet_profiles]
    storm_ne = [p['NE']/1e11 if p else np.nan for p in storm_profiles]
    
    ax2.plot(quiet_ne, alt_centers, 'b-o', label='Quiet', linewidth=2, markersize=4)
    ax2.plot(storm_ne, alt_centers, 'r-s', label='Storm', linewidth=2, markersize=4)
    ax2.set_xlabel('Electron Density (x10^11 m^-3)')
    ax2.set_ylabel('Altitude (km)')
    ax2.set_title('Electron Density Altitude Profiles')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim(80, 500)
    
    # Plot 3: Ion temperature altitude profiles
    ax3 = axes[0, 2]
    quiet_ti = [p['TI'] if p else np.nan for p in quiet_profiles]
    storm_ti = [p['TI'] if p else np.nan for p in storm_profiles]
    
    ax3.plot(quiet_ti, alt_centers, 'b-o', label='Quiet', linewidth=2, markersize=4)
    ax3.plot(storm_ti, alt_centers, 'r-s', label='Storm', linewidth=2, markersize=4)
    ax3.set_xlabel('Ion Temperature (K)')
    ax3.set_ylabel('Altitude (km)')
    ax3.set_title('Ion Temperature Altitude Profiles')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    ax3.set_ylim(80, 500)
    
    # Plot 4: Relative change in foF2
    ax4 = axes[1, 0]
    rel_fof2 = [rc['foF2_esr'] if rc else np.nan for rc in relative_changes]
    ax4.plot(rel_fof2, alt_centers, 'ro-', linewidth=2, markersize=4)
    ax4.axvline(0, color='black', linestyle='--', alpha=0.5)
    ax4.set_xlabel('Relative Change (%)')
    ax4.set_ylabel('Altitude (km)')
    ax4.set_title('foF2 Relative Change (Storm - Quiet)')
    ax4.grid(True, alpha=0.3)
    ax4.set_ylim(80, 500)
    
    # Plot 5: Relative change in electron density
    ax5 = axes[1, 1]
    rel_ne = [rc['NE'] if rc else np.nan for rc in relative_changes]
    ax5.plot(rel_ne, alt_centers, 'ro-', linewidth=2, markersize=4)
    ax5.axvline(0, color='black', linestyle='--', alpha=0.5)
    ax5.set_xlabel('Relative Change (%)')
    ax5.set_ylabel('Altitude (km)')
    ax5.set_title('Electron Density Relative Change')
    ax5.grid(True, alpha=0.3)
    ax5.set_ylim(80, 500)
    
    # Plot 6: Relative change in ion temperature
    ax6 = axes[1, 2]
    rel_ti = [rc['TI'] if rc else np.nan for rc in relative_changes]
    ax6.plot(rel_ti, alt_centers, 'ro-', linewidth=2, markersize=4)
    ax6.axvline(0, color='black', linestyle='--', alpha=0.5)
    ax6.set_xlabel('Relative Change (%)')
    ax6.set_ylabel('Altitude (km)')
    ax6.set_title('Ion Temperature Relative Change')
    ax6.grid(True, alpha=0.3)
    ax6.set_ylim(80, 500)
    
    plt.tight_layout()
    plt.savefig('./output/phase2_altitude_storm_response.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Find altitude of maximum response
    f2_region_mask = (alt_centers >= 200) & (alt_centers <= 400)
    f2_rel_fof2 = np.array(rel_fof2)[f2_region_mask]
    f2_altitudes = alt_centers[f2_region_mask]
    
    if len(f2_rel_fof2[~np.isnan(f2_rel_fof2)]) > 0:
        max_response_idx = np.nanargmax(np.abs(f2_rel_fof2))
        max_response_alt = f2_altitudes[max_response_idx]
        max_response_val = f2_rel_fof2[max_response_idx]
        
        print(f"   >> Maximum foF2 response in F2 region:")
        print(f"      Altitude: {max_response_alt:.0f} km")
        print(f"      Relative change: {max_response_val:.1f}%")
    
    return {
        'quiet_profiles': quiet_profiles,
        'storm_profiles': storm_profiles, 
        'relative_changes': relative_changes,
        'altitudes': alt_centers
    }

def main():
    """Main analysis function for Phase 2"""
    print("=" * 60)
    print(">> PHASE 2: GEOMAGNETIC RESPONSE ANALYSIS")
    print("=" * 60)
    
    # Load data
    df = load_processed_data()
    if df is None:
        return
    
    # Add time variables
    df = add_time_variables(df)
    
    # Define geomagnetic conditions
    conditions = define_geomagnetic_conditions(df)
    
    # Ensure output directory exists
    import os
    os.makedirs('./output', exist_ok=True)
    
    # Run all Phase 2 analyses
    print("\n>> Starting Phase 2 analyses...")
    
    # 2.1 Storm-time vs quiet-time comparisons
    f2_conditions = analyze_storm_quiet_comparison(conditions)
    
    # 2.2 Superposed epoch analysis
    epoch_results = analyze_superposed_epoch(df)
    
    # 2.3 Time lag analysis
    lag_correlations = analyze_time_lag(df)
    
    # 2.4 Altitude-dependent storm responses
    altitude_responses = analyze_altitude_storm_response(df)
    
    print("\n>> PHASE 2 ANALYSIS COMPLETE!")
    print(">> Output files saved to ./output/")
    print("   - phase2_storm_quiet_comparison.png")
    print("   - phase2_superposed_epoch.png")
    print("   - phase2_time_lag_analysis.png")
    print("   - phase2_altitude_storm_response.png")
    
    print("\n>> KEY FINDINGS SUMMARY:")
    print("   >> Storm-quiet differences quantified")
    print("   >> Superposed epoch responses characterized")
    print("   >> Time lag relationships established")
    print("   >> Altitude-dependent responses mapped")
    print("\n>> Ready for Phase 3: Multi-instrument Validation!")

if __name__ == "__main__":
    main()
