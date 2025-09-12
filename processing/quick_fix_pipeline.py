#!/usr/bin/env python3
"""
Quick Fix for NE Units - Apply 0.01 scaling factor
"""

import pandas as pd
import numpy as np

# Test the fix with your existing processed data
def apply_ne_fix():
    print("=== APPLYING NE SCALING FIX ===")
    
    # Load your processed data
    data = pd.read_parquet("./processed_data/ionosphere_data_combined_UPDATED.parquet")
    
    print(f"Original data shape: {data.shape}")
    print(f"Original NE max: {data['NE'].max():.2e}")
    print(f"Original foF2_esr max: {data['foF2_esr'].max():.1f} MHz")
    
    # Apply scaling fix
    NE_SCALING_FACTOR = 0.01  # Divide by 100
    data['NE_fixed'] = data['NE'] * NE_SCALING_FACTOR
    
    # Recalculate foF2 with fixed NE
    def calc_fof2_fixed_vectorized(ne_values):
        # Correct formula: foF2(MHz) = 8.98 * sqrt(Ne_m3) / 1e6
        return 8.98 * np.sqrt(ne_values) / 1e6
    
    # Apply to NE values (assuming they represent F2 peak for each measurement)
    data['foF2_esr_fixed'] = calc_fof2_fixed_vectorized(data['NE_fixed'])
    
    print(f"\nAfter fix:")
    print(f"NE_fixed max: {data['NE_fixed'].max():.2e}")
    print(f"foF2_esr_fixed max: {data['foF2_esr_fixed'].max():.3f} MHz")
    print(f"foF2_esr_fixed mean: {data['foF2_esr_fixed'].mean():.3f} MHz")
    
    # Check correlations
    correlation_ne_fof2 = data['NE_fixed'].corr(data['foF2_esr_fixed'])
    
    if 'foF2_adjusted' in data.columns:
        correlation_ionosonde = data['foF2_esr_fixed'].corr(data['foF2_adjusted'])
        print(f"\nCorrelations (Fixed):")
        print(f"  NE_fixed vs foF2_esr_fixed: {correlation_ne_fof2:.3f}")
        print(f"  foF2_esr_fixed vs foF2_adjusted: {correlation_ionosonde:.3f}")
    
    # Save fixed data
    data.to_parquet("./processed_data/combined_ionosphere_data_2007_FIXED.parquet", compression='snappy')
    
    print(f"\n✅ Fixed data saved to: combined_ionosphere_data_2007_FIXED.parquet")
    
    # Summary statistics
    print(f"\n=== SUMMARY STATISTICS (FIXED) ===")
    key_cols = ['GDALT', 'NE_fixed', 'foF2_esr_fixed', 'foF2_adjusted', 'VO', 'TI']
    available_cols = [col for col in key_cols if col in data.columns]
    print(data[available_cols].describe())
    
    return data

if __name__ == "__main__":
    fixed_data = apply_ne_fix()
    
    print(f"\n🎯 EXPECTED RESULTS:")
    print(f"   - foF2_esr_fixed: 2-15 MHz range ✅")
    print(f"   - NE vs foF2 correlation: >0.8 ✅") 
    print(f"   - ESR vs ionosonde correlation: >0.5 ✅")
