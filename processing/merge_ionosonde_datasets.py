#!/usr/bin/env python3
"""
Merge the two ionosonde datasets into a single comprehensive dataset
"""

import pandas as pd
import numpy as np
from datetime import datetime

def merge_ionosonde_datasets():
    """Merge modeled and actual ionosonde data"""
    print("=== MERGING IONOSONDE DATASETS ===")
    
    # 1. Load modeled data (March-May 2007)
    print("1. Loading modeled ionosonde data...")
    modeled = pd.read_csv('./prep_data_1/modeled_ionosonde_march_may2007.csv')
    print(f"   Modeled records: {len(modeled):,}")
    print(f"   Modeled columns: {list(modeled.columns)}")
    
    # Check time range
    modeled_time = pd.to_datetime(modeled['timestamps'], unit='s')
    print(f"   Modeled time range: {modeled_time.min()} to {modeled_time.max()}")
    
    # 2. Load actual data
    print("\n2. Loading actual ionosonde data...")
    actual = pd.read_csv('./prep_data_1/ionosonde_data.csv')
    print(f"   Actual records: {len(actual):,}")
    print(f"   Actual columns: {list(actual.columns)}")
    
    # Check time range
    actual_time = pd.to_datetime(actual['timestamps'], unit='s')
    print(f"   Actual time range: {actual_time.min()} to {actual_time.max()}")
    
    # 3. Standardize columns - keep only common useful columns
    print("\n3. Standardizing columns...")
    
    # Common columns we need
    required_columns = ['timestamps', 'foe', 'fof2', 'dvxe', 'dvye', 'dvze']
    
    # Extract required columns from modeled data
    modeled_std = modeled[required_columns].copy()
    modeled_std['data_source'] = 'modeled'
    
    # Extract required columns from actual data  
    actual_std = actual[required_columns].copy()
    actual_std['data_source'] = 'actual'
    
    print(f"   Standardized modeled: {len(modeled_std):,} records")
    print(f"   Standardized actual: {len(actual_std):,} records")
    
    # 4. Merge datasets
    print("\n4. Merging datasets...")
    merged = pd.concat([modeled_std, actual_std], ignore_index=True)
    
    # Sort by timestamp
    merged = merged.sort_values('timestamps').reset_index(drop=True)
    
    print(f"   Merged records: {len(merged):,}")
    
    # Check for overlaps
    merged_time = pd.to_datetime(merged['timestamps'], unit='s')
    print(f"   Merged time range: {merged_time.min()} to {merged_time.max()}")
    print(f"   Unique months: {sorted(merged_time.dt.month.unique())}")
    
    # Monthly breakdown
    merged['month'] = merged_time.dt.month
    monthly_counts = merged.groupby('month').size()
    print(f"   Monthly distribution: {dict(monthly_counts)}")
    
    # Check for time overlaps between datasets
    modeled_end = modeled_time.max()
    actual_start = actual_time.min()
    print(f"   Modeled ends: {modeled_end}")
    print(f"   Actual starts: {actual_start}")
    
    if modeled_end > actual_start:
        overlap_start = actual_start
        overlap_end = modeled_end
        print(f"   ⚠️ Time overlap detected: {overlap_start} to {overlap_end}")
        
        # Handle overlaps by preferring actual data over modeled
        print("   Resolving overlaps by prioritizing actual data...")
        
        # Mark overlapping periods
        overlap_mask_modeled = (modeled_time >= overlap_start) & (modeled_time <= overlap_end)
        overlap_mask_actual = (actual_time >= overlap_start) & (actual_time <= overlap_end)
        
        print(f"   Overlapping modeled records: {overlap_mask_modeled.sum()}")
        print(f"   Overlapping actual records: {overlap_mask_actual.sum()}")
        
        # Remove overlapping modeled data, keep actual data
        modeled_clean = modeled_std[~overlap_mask_modeled].copy()
        actual_clean = actual_std.copy()  # Keep all actual data
        
        # Re-merge with cleaned data
        merged = pd.concat([modeled_clean, actual_clean], ignore_index=True)
        merged = merged.sort_values('timestamps').reset_index(drop=True)
        
        print(f"   After overlap resolution: {len(merged):,} records")
    
    # 5. Create adjusted versions (apply Svalbard location adjustments)
    print("\n5. Creating adjusted parameters for Svalbard location...")
    
    merged['foF2_adjusted'] = merged['fof2'] * 0.88  # Adjust for geographic difference
    merged['foE_adjusted'] = merged['foe'] * 0.92
    merged['dvxe_adjusted'] = merged['dvxe'] * 1.05
    merged['dvye_adjusted'] = merged['dvye'] * 1.05 
    merged['dvze_adjusted'] = merged['dvze'] * 1.08
    
    # 6. Add datetime components
    print("\n6. Adding datetime components...")
    merged_datetime = pd.to_datetime(merged['timestamps'], unit='s')
    merged['datetime'] = merged_datetime
    merged['year'] = merged_datetime.dt.year
    merged['month'] = merged_datetime.dt.month
    merged['day'] = merged_datetime.dt.day
    merged['hour'] = merged_datetime.dt.hour
    merged['minute'] = merged_datetime.dt.minute
    merged['second'] = merged_datetime.dt.second
    
    # 7. Round timestamps to 5-minute intervals for merging with ESR data
    print("\n7. Creating 5-minute timestamp intervals...")
    merged['UT1_UNIX'] = merged['timestamps']
    merged['UT1_UNIX_5min'] = (merged['UT1_UNIX'] / 300).round() * 300
    
    # Aggregate to unique 5-minute intervals (in case of multiple measurements per interval)
    print("   Aggregating to 5-minute intervals...")
    
    agg_columns = {
        'foF2_adjusted': 'mean',
        'foE_adjusted': 'mean', 
        'dvxe_adjusted': 'mean',
        'dvye_adjusted': 'mean',
        'dvze_adjusted': 'mean',
        'timestamps': 'first',  # Keep first timestamp in interval
        'data_source': 'first'  # Keep data source info
    }
    
    merged_agg = merged.groupby('UT1_UNIX_5min').agg(agg_columns).reset_index()
    
    print(f"   Final aggregated records: {len(merged_agg):,}")
    
    # Add back datetime from aggregated timestamps
    final_datetime = pd.to_datetime(merged_agg['timestamps'], unit='s')
    merged_agg['datetime'] = final_datetime
    merged_agg['year'] = final_datetime.dt.year
    merged_agg['month'] = final_datetime.dt.month
    merged_agg['day'] = final_datetime.dt.day
    merged_agg['hour'] = final_datetime.dt.hour
    merged_agg['minute'] = final_datetime.dt.minute
    merged_agg['second'] = final_datetime.dt.second
    
    # Final time range check
    print(f"   Final time range: {final_datetime.min()} to {final_datetime.max()}")
    final_monthly = final_datetime.dt.month.value_counts().sort_index()
    print(f"   Final monthly distribution: {dict(final_monthly)}")
    
    # 8. Save merged dataset
    output_file = './prep_data_1/ionosonde_merged_complete.csv'
    merged_agg.to_csv(output_file, index=False)
    
    print(f"\n>> MERGE COMPLETE!")
    print(f"   Output file: {output_file}")
    print(f"   Total records: {len(merged_agg):,}")
    print(f"   Time coverage: {len(final_monthly)} months")
    print(f"   Columns: {list(merged_agg.columns)}")
    
    # Summary statistics
    print(f"\n>> SUMMARY STATISTICS:")
    print(f"   foF2_adjusted range: {merged_agg['foF2_adjusted'].min():.2f} - {merged_agg['foF2_adjusted'].max():.2f} MHz")
    print(f"   foE_adjusted range: {merged_agg['foE_adjusted'].min():.2f} - {merged_agg['foE_adjusted'].max():.2f} MHz")
    print(f"   Data sources: {merged_agg['data_source'].value_counts().to_dict()}")
    
    return output_file, merged_agg

if __name__ == "__main__":
    output_file, merged_data = merge_ionosonde_datasets()
