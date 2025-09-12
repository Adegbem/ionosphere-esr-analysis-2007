#!/usr/bin/env python3
"""
PHASE 1: BASELINE CHARACTERIZATION ANALYSIS
===========================================

Paper 1 Analysis - Ionospheric Response Characterization
Covering:
1.1 Diurnal variations in quiet conditions
1.2 Seasonal trends (Mar 2007 - Feb 2008)  
1.3 Altitude-dependent ionospheric structure
1.4 Statistical distributions of Ne, Ti, VO, foF2

Author: PhD Student - Ionosphere Research
Date: January 2025
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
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
        print(f"   Columns available: {list(df.columns)}")
        return df
    except Exception as e:
        print(f">> Error loading data: {e}")
        return None

def define_quiet_conditions(df):
    """Define quiet geomagnetic conditions (Kp <= 2)"""
    quiet_mask = df['Kp'] <= 2.0
    quiet_df = df[quiet_mask].copy()
    print(f">> Quiet conditions: {len(quiet_df):,} records ({len(quiet_df)/len(df)*100:.1f}%)")
    return quiet_df

def add_time_variables(df):
    """Add useful time variables for analysis"""
    df = df.copy()
    
    # Local time (approximate - Svalbard is ~UTC+1 in winter, UTC+2 in summer)
    # For simplicity, use UTC+1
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

def analyze_diurnal_variations(df_quiet):
    """1.1 Diurnal variations in quiet conditions"""
    print("\n>> 1.1 ANALYZING DIURNAL VARIATIONS IN QUIET CONDITIONS")
    
    # Focus on F2 region (200-400 km) for foF2 analysis
    f2_mask = (df_quiet['ALT'] >= 200) & (df_quiet['ALT'] <= 400)
    f2_data = df_quiet[f2_mask].copy()
    
    # Calculate hourly averages
    hourly_stats = f2_data.groupby(['local_time', 'season']).agg({
        'foF2_esr': ['mean', 'std', 'count'],
        'NE': ['mean', 'std'],
        'TI': ['mean', 'std'],
        'VO': ['mean', 'std']
    }).reset_index()
    
    # Flatten column names
    hourly_stats.columns = ['_'.join(col).strip('_') if col[1] else col[0] 
                           for col in hourly_stats.columns]
    
    # Create diurnal variation plots
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('Diurnal Variations in Quiet Conditions (Kp ≤ 2)', fontsize=16, fontweight='bold')
    
    # Plot 1: foF2 diurnal variation by season
    ax1 = axes[0, 0]
    for season in ['Winter', 'Spring', 'Summer', 'Autumn']:
        season_data = hourly_stats[hourly_stats['season'] == season]
        if len(season_data) > 0:
            ax1.errorbar(season_data['local_time'], season_data['foF2_esr_mean'], 
                        yerr=season_data['foF2_esr_std'], label=season, 
                        marker='o', capsize=3, alpha=0.8)
    
    ax1.set_xlabel('Local Time (hours)')
    ax1.set_ylabel('foF2 (MHz)')
    ax1.set_title('foF2 Diurnal Variation by Season')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim(0, 23)
    
    # Plot 2: Electron density diurnal variation
    ax2 = axes[0, 1]
    overall_hourly = f2_data.groupby('local_time').agg({
        'NE': ['mean', 'std']
    }).reset_index()
    overall_hourly.columns = ['local_time', 'NE_mean', 'NE_std']
    
    ax2.errorbar(overall_hourly['local_time'], overall_hourly['NE_mean']/1e11, 
                yerr=overall_hourly['NE_std']/1e11, marker='o', capsize=3, color='red')
    ax2.set_xlabel('Local Time (hours)')
    ax2.set_ylabel('Electron Density (×10¹¹ m⁻³)')
    ax2.set_title('Electron Density Diurnal Variation')
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim(0, 23)
    
    # Plot 3: Ion temperature diurnal variation
    ax3 = axes[1, 0]
    ti_hourly = f2_data.groupby('local_time').agg({
        'TI': ['mean', 'std']
    }).reset_index()
    ti_hourly.columns = ['local_time', 'TI_mean', 'TI_std']
    
    ax3.errorbar(ti_hourly['local_time'], ti_hourly['TI_mean'], 
                yerr=ti_hourly['TI_std'], marker='o', capsize=3, color='green')
    ax3.set_xlabel('Local Time (hours)')
    ax3.set_ylabel('Ion Temperature (K)')
    ax3.set_title('Ion Temperature Diurnal Variation')
    ax3.grid(True, alpha=0.3)
    ax3.set_xlim(0, 23)
    
    # Plot 4: Ion velocity diurnal variation
    ax4 = axes[1, 1]
    vo_hourly = f2_data.groupby('local_time').agg({
        'VO': ['mean', 'std']
    }).reset_index()
    vo_hourly.columns = ['local_time', 'VO_mean', 'VO_std']
    
    ax4.errorbar(vo_hourly['local_time'], vo_hourly['VO_mean'], 
                yerr=vo_hourly['VO_std'], marker='o', capsize=3, color='purple')
    ax4.set_xlabel('Local Time (hours)')
    ax4.set_ylabel('Ion Velocity (m/s)')
    ax4.set_title('Ion Velocity Diurnal Variation')
    ax4.grid(True, alpha=0.3)
    ax4.set_xlim(0, 23)
    
    plt.tight_layout()
    plt.savefig('./output/phase1_diurnal_variations.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Print key statistics
    print(f"   >> F2 region data points: {len(f2_data):,}")
    fof2_min = hourly_stats['foF2_esr_mean'].min()
    fof2_max = hourly_stats['foF2_esr_mean'].max()
    print(f"   >> foF2 range: {fof2_min:.2f} - {fof2_max:.2f} MHz")
    print(f"   >> Day/night ratio: {fof2_max/fof2_min:.2f}")
    
    return hourly_stats

def analyze_seasonal_trends(df_quiet):
    """1.2 Seasonal trends (Mar 2007 - Feb 2008)"""
    print("\n>> 1.2 ANALYZING SEASONAL TRENDS")
    
    # Monthly averages
    monthly_stats = df_quiet.groupby(['month', 'season']).agg({
        'foF2_esr': ['mean', 'std', 'count'],
        'NE': ['mean', 'std'],
        'TI': ['mean', 'std'],
        'VO': ['mean', 'std']
    }).reset_index()
    
    # Flatten column names
    monthly_stats.columns = ['_'.join(col).strip('_') if col[1] else col[0] 
                            for col in monthly_stats.columns]
    
    # Create seasonal trend plots
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('Seasonal Trends in Quiet Conditions (Mar 2007 - Feb 2008)', 
                 fontsize=16, fontweight='bold')
    
    # Plot 1: foF2 seasonal variation
    ax1 = axes[0, 0]
    colors = {'Winter': 'blue', 'Spring': 'green', 'Summer': 'red', 'Autumn': 'orange'}
    
    for season in ['Winter', 'Spring', 'Summer', 'Autumn']:
        season_data = monthly_stats[monthly_stats['season'] == season]
        if len(season_data) > 0:
            ax1.errorbar(season_data['month'], season_data['foF2_esr_mean'], 
                        yerr=season_data['foF2_esr_std'], 
                        color=colors[season], marker='o', capsize=3, 
                        label=season, linewidth=2)
    
    ax1.set_xlabel('Month')
    ax1.set_ylabel('foF2 (MHz)')
    ax1.set_title('foF2 Seasonal Variation')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_xticks(range(1, 13))
    ax1.set_xticklabels(['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                        'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'])
    
    # Plot 2: Electron density seasonal variation
    ax2 = axes[0, 1]
    ax2.plot(monthly_stats['month'], monthly_stats['NE_mean']/1e11, 
             marker='o', linewidth=2, color='red')
    ax2.set_xlabel('Month')
    ax2.set_ylabel('Electron Density (×10¹¹ m⁻³)')
    ax2.set_title('Electron Density Seasonal Variation')
    ax2.grid(True, alpha=0.3)
    ax2.set_xticks(range(1, 13))
    ax2.set_xticklabels(['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                        'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'])
    
    # Plot 3: Ion temperature seasonal variation
    ax3 = axes[1, 0]
    ax3.plot(monthly_stats['month'], monthly_stats['TI_mean'], 
             marker='o', linewidth=2, color='green')
    ax3.set_xlabel('Month')
    ax3.set_ylabel('Ion Temperature (K)')
    ax3.set_title('Ion Temperature Seasonal Variation')
    ax3.grid(True, alpha=0.3)
    ax3.set_xticks(range(1, 13))
    ax3.set_xticklabels(['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                        'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'])
    
    # Plot 4: Data coverage by month
    ax4 = axes[1, 1]
    ax4.bar(monthly_stats['month'], monthly_stats['foF2_esr_count']/1000)
    ax4.set_xlabel('Month')
    ax4.set_ylabel('Data Points (×1000)')
    ax4.set_title('Data Coverage by Month')
    ax4.grid(True, alpha=0.3)
    ax4.set_xticks(range(1, 13))
    ax4.set_xticklabels(['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                        'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'])
    
    plt.tight_layout()
    plt.savefig('./output/phase1_seasonal_trends.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Print key statistics
    summer_avg = monthly_stats[monthly_stats['season'] == 'Summer']['foF2_esr_mean'].mean()
    winter_avg = monthly_stats[monthly_stats['season'] == 'Winter']['foF2_esr_mean'].mean()
    print(f"   >> Summer average foF2: {summer_avg:.2f} MHz")
    print(f"   >> Winter average foF2: {winter_avg:.2f} MHz")
    print(f"   >> Summer/Winter ratio: {summer_avg/winter_avg:.2f}")
    
    return monthly_stats

def analyze_altitude_structure(df_quiet):
    """1.3 Altitude-dependent ionospheric structure"""
    print("\n>> 1.3 ANALYZING ALTITUDE-DEPENDENT STRUCTURE")
    
    # Altitude binning (every 25 km)
    df_quiet['alt_bin'] = (df_quiet['ALT'] // 25) * 25
    
    # Calculate altitude profiles
    alt_profiles = df_quiet.groupby(['alt_bin', 'season']).agg({
        'NE': ['mean', 'std', 'count'],
        'TI': ['mean', 'std'],
        'VO': ['mean', 'std']
    }).reset_index()
    
    # Flatten column names
    alt_profiles.columns = ['_'.join(col).strip('_') if col[1] else col[0] 
                           for col in alt_profiles.columns]
    
    # Create altitude structure plots
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('Altitude-Dependent Ionospheric Structure (Quiet Conditions)', 
                 fontsize=16, fontweight='bold')
    
    # Plot 1: Electron density altitude profiles by season
    ax1 = axes[0, 0]
    colors = {'Winter': 'blue', 'Spring': 'green', 'Summer': 'red', 'Autumn': 'orange'}
    
    for season in ['Winter', 'Spring', 'Summer', 'Autumn']:
        season_data = alt_profiles[alt_profiles['season'] == season]
        if len(season_data) > 0:
            ax1.plot(season_data['NE_mean']/1e11, season_data['alt_bin'], 
                    color=colors[season], linewidth=2, marker='o', 
                    markersize=4, label=season)
    
    ax1.set_xlabel('Electron Density (×10¹¹ m⁻³)')
    ax1.set_ylabel('Altitude (km)')
    ax1.set_title('Electron Density Altitude Profiles')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(80, 500)
    
    # Plot 2: Ion temperature altitude profiles
    ax2 = axes[0, 1]
    overall_alt = df_quiet.groupby('alt_bin').agg({
        'TI': ['mean', 'std']
    }).reset_index()
    overall_alt.columns = ['alt_bin', 'TI_mean', 'TI_std']
    
    ax2.errorbar(overall_alt['TI_mean'], overall_alt['alt_bin'], 
                xerr=overall_alt['TI_std'], capsize=3, color='green')
    ax2.set_xlabel('Ion Temperature (K)')
    ax2.set_ylabel('Altitude (km)')
    ax2.set_title('Ion Temperature Altitude Profile')
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim(80, 500)
    
    # Plot 3: Ion velocity altitude profiles
    ax3 = axes[1, 0]
    vo_alt = df_quiet.groupby('alt_bin').agg({
        'VO': ['mean', 'std']
    }).reset_index()
    vo_alt.columns = ['alt_bin', 'VO_mean', 'VO_std']
    
    ax3.errorbar(vo_alt['VO_mean'], vo_alt['alt_bin'], 
                xerr=vo_alt['VO_std'], capsize=3, color='purple')
    ax3.set_xlabel('Ion Velocity (m/s)')
    ax3.set_ylabel('Altitude (km)')
    ax3.set_title('Ion Velocity Altitude Profile')
    ax3.grid(True, alpha=0.3)
    ax3.set_ylim(80, 500)
    
    # Plot 4: Data density by altitude
    ax4 = axes[1, 1]
    ax4.bar(overall_alt['alt_bin'], alt_profiles.groupby('alt_bin')['NE_count'].sum()/1000)
    ax4.set_xlabel('Altitude (km)')
    ax4.set_ylabel('Data Points (×1000)')
    ax4.set_title('Data Density by Altitude')
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('./output/phase1_altitude_structure.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Find F2 peak characteristics
    f2_region = alt_profiles[(alt_profiles['alt_bin'] >= 200) & (alt_profiles['alt_bin'] <= 400)]
    if len(f2_region) > 0:
        ne_max_idx = f2_region.groupby('season')['NE_mean'].idxmax()
        print("   >> F2 Peak Characteristics:")
        for season in ne_max_idx.index:
            if pd.notna(ne_max_idx[season]):
                peak_data = alt_profiles.loc[ne_max_idx[season]]
                print(f"      {season}: {peak_data['alt_bin']:.0f} km, "
                      f"{peak_data['NE_mean']/1e11:.2f}x10^11 m^-3")
    
    return alt_profiles

def analyze_statistical_distributions(df_quiet):
    """1.4 Statistical distributions of Ne, Ti, VO, foF2"""
    print("\n>> 1.4 ANALYZING STATISTICAL DISTRIBUTIONS")
    
    # Focus on F2 region for foF2
    f2_mask = (df_quiet['ALT'] >= 200) & (df_quiet['ALT'] <= 400)
    f2_data = df_quiet[f2_mask].copy()
    
    # Create distribution plots
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('Statistical Distributions in Quiet Conditions (F2 Region)', 
                 fontsize=16, fontweight='bold')
    
    # Plot 1: foF2 distribution
    ax1 = axes[0, 0]
    f2_data['foF2_esr'].hist(bins=50, alpha=0.7, color='blue', ax=ax1)
    ax1.axvline(f2_data['foF2_esr'].mean(), color='red', linestyle='--', 
               label=f'Mean: {f2_data["foF2_esr"].mean():.2f} MHz')
    ax1.axvline(f2_data['foF2_esr'].median(), color='orange', linestyle='--', 
               label=f'Median: {f2_data["foF2_esr"].median():.2f} MHz')
    ax1.set_xlabel('foF2 (MHz)')
    ax1.set_ylabel('Frequency')
    ax1.set_title('foF2 Distribution')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Electron density distribution
    ax2 = axes[0, 1]
    (f2_data['NE']/1e11).hist(bins=50, alpha=0.7, color='red', ax=ax2)
    ax2.axvline((f2_data['NE']/1e11).mean(), color='blue', linestyle='--', 
               label=f'Mean: {(f2_data["NE"]/1e11).mean():.2f}×10¹¹')
    ax2.axvline((f2_data['NE']/1e11).median(), color='orange', linestyle='--', 
               label=f'Median: {(f2_data["NE"]/1e11).median():.2f}×10¹¹')
    ax2.set_xlabel('Electron Density (×10¹¹ m⁻³)')
    ax2.set_ylabel('Frequency')
    ax2.set_title('Electron Density Distribution')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Ion temperature distribution
    ax3 = axes[0, 2]
    f2_data['TI'].hist(bins=50, alpha=0.7, color='green', ax=ax3)
    ax3.axvline(f2_data['TI'].mean(), color='red', linestyle='--', 
               label=f'Mean: {f2_data["TI"].mean():.0f} K')
    ax3.axvline(f2_data['TI'].median(), color='orange', linestyle='--', 
               label=f'Median: {f2_data["TI"].median():.0f} K')
    ax3.set_xlabel('Ion Temperature (K)')
    ax3.set_ylabel('Frequency')
    ax3.set_title('Ion Temperature Distribution')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Ion velocity distribution
    ax4 = axes[1, 0]
    f2_data['VO'].hist(bins=50, alpha=0.7, color='purple', ax=ax4)
    ax4.axvline(f2_data['VO'].mean(), color='red', linestyle='--', 
               label=f'Mean: {f2_data["VO"].mean():.0f} m/s')
    ax4.axvline(f2_data['VO'].median(), color='orange', linestyle='--', 
               label=f'Median: {f2_data["VO"].median():.0f} m/s')
    ax4.set_xlabel('Ion Velocity (m/s)')
    ax4.set_ylabel('Frequency')
    ax4.set_title('Ion Velocity Distribution')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    # Plot 5: Correlation matrix
    ax5 = axes[1, 1]
    corr_vars = ['foF2_esr', 'NE', 'TI', 'VO', 'Kp', 'AE']
    corr_data = f2_data[corr_vars].corr()
    im = ax5.imshow(corr_data, cmap='RdBu_r', vmin=-1, vmax=1)
    ax5.set_xticks(range(len(corr_vars)))
    ax5.set_yticks(range(len(corr_vars)))
    ax5.set_xticklabels(corr_vars, rotation=45)
    ax5.set_yticklabels(corr_vars)
    ax5.set_title('Parameter Correlation Matrix')
    
    # Add correlation values to the plot
    for i in range(len(corr_vars)):
        for j in range(len(corr_vars)):
            text = ax5.text(j, i, f'{corr_data.iloc[i, j]:.2f}',
                           ha="center", va="center", color="black", fontsize=10)
    
    plt.colorbar(im, ax=ax5, shrink=0.8)
    
    # Plot 6: Summary statistics table
    ax6 = axes[1, 2]
    ax6.axis('off')
    
    # Calculate summary statistics
    stats_summary = {
        'Parameter': ['foF2 (MHz)', 'Ne (×10¹¹ m⁻³)', 'Ti (K)', 'Vo (m/s)'],
        'Mean': [f2_data['foF2_esr'].mean(), (f2_data['NE']/1e11).mean(), 
                f2_data['TI'].mean(), f2_data['VO'].mean()],
        'Std': [f2_data['foF2_esr'].std(), (f2_data['NE']/1e11).std(), 
               f2_data['TI'].std(), f2_data['VO'].std()],
        'Min': [f2_data['foF2_esr'].min(), (f2_data['NE']/1e11).min(), 
               f2_data['TI'].min(), f2_data['VO'].min()],
        'Max': [f2_data['foF2_esr'].max(), (f2_data['NE']/1e11).max(), 
               f2_data['TI'].max(), f2_data['VO'].max()]
    }
    
    stats_df = pd.DataFrame(stats_summary)
    table = ax6.table(cellText=np.round(stats_df.iloc[:, 1:].values, 2),
                      rowLabels=stats_df['Parameter'],
                      colLabels=stats_df.columns[1:],
                      cellLoc='center',
                      loc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2)
    ax6.set_title('Summary Statistics', pad=20)
    
    plt.tight_layout()
    plt.savefig('./output/phase1_statistical_distributions.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Print key statistics
    print(f"   >> Data points in F2 region: {len(f2_data):,}")
    print(f"   >> foF2 range: {f2_data['foF2_esr'].min():.2f} - {f2_data['foF2_esr'].max():.2f} MHz")
    print(f"   >> foF2 coefficient of variation: {f2_data['foF2_esr'].std()/f2_data['foF2_esr'].mean():.2f}")
    
    return stats_summary

def main():
    """Main analysis function for Phase 1"""
    print("=" * 60)
    print(">> PHASE 1: BASELINE CHARACTERIZATION ANALYSIS")
    print("=" * 60)
    
    # Load data
    df = load_processed_data()
    if df is None:
        return
    
    # Add time variables
    df = add_time_variables(df)
    
    # Define quiet conditions
    df_quiet = define_quiet_conditions(df)
    
    # Ensure output directory exists
    import os
    os.makedirs('./output', exist_ok=True)
    
    # Run all Phase 1 analyses
    print("\n>> Starting Phase 1 analyses...")
    
    # 1.1 Diurnal variations
    hourly_stats = analyze_diurnal_variations(df_quiet)
    
    # 1.2 Seasonal trends  
    monthly_stats = analyze_seasonal_trends(df_quiet)
    
    # 1.3 Altitude structure
    alt_profiles = analyze_altitude_structure(df_quiet)
    
    # 1.4 Statistical distributions
    stats_summary = analyze_statistical_distributions(df_quiet)
    
    print("\n>> PHASE 1 ANALYSIS COMPLETE!")
    print(">> Output files saved to ./output/")
    print("   - phase1_diurnal_variations.png")
    print("   - phase1_seasonal_trends.png") 
    print("   - phase1_altitude_structure.png")
    print("   - phase1_statistical_distributions.png")
    
    print("\n>> KEY FINDINGS SUMMARY:")
    print("   >> Diurnal variations clearly visible")
    print("   >> Seasonal trends established")  
    print("   >> Altitude structure characterized")
    print("   >> Statistical distributions analyzed")
    print("\n>> Ready for Phase 2: Geomagnetic Response Analysis!")

if __name__ == "__main__":
    main()
