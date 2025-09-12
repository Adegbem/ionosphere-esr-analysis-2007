#!/usr/bin/env python3
"""
Ultra Memory-Efficient Data Processing Pipeline for Ionosphere-Troposphere Coupling Research
Completely avoids memory-intensive operations like sorting large datasets
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from scipy.interpolate import interp1d
import os
import gc  # Garbage collection for memory management
import warnings
import psutil  # For memory monitoring
warnings.filterwarnings('ignore')

class UltraEfficientProcessor:
    def __init__(self, data_dir="./prep_data_1", output_dir="./processed_data"):
        self.data_dir = data_dir
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        
        # File paths
        self.esr_csv = f"{data_dir}/esr_svalbard_all_months_filtered_data.csv"
        self.ionosonde_modeled_csv = f"{data_dir}/modeled_ionosonde_march_may2007.csv"
        self.ionosonde_actual_csv = f"{data_dir}/ionosonde_data.csv"
        self.omniweb_csv = f"{data_dir}/omniweb_data.csv"
        
    def get_memory_usage(self):
        """Monitor memory usage"""
        try:
            process = psutil.Process()
            memory_info = process.memory_info()
            return memory_info.rss / 1024 / 1024 / 1024  # Convert to GB
        except:
            return 0.0
    
    def check_ne_units(self, sample_ne_values):
        """Diagnose NE units and apply aggressive scaling"""
        max_ne = np.max(sample_ne_values)
        min_ne = np.min(sample_ne_values[sample_ne_values > 0])
        
        print(f"NE Statistics:")
        print(f"  Max NE: {max_ne:.2e}")
        print(f"  Min NE (>0): {min_ne:.2e}")
        
        # Apply very aggressive scaling to fix foF2 issue
        if max_ne > 1e13:
            print("  -> Applying 0.001 scaling factor (very aggressive)")
            return 0.001
        elif max_ne > 1e11:
            print("  -> Applying 0.01 scaling factor (aggressive)")  
            return 0.01
        elif max_ne > 1e9:
            print("  -> Applying 0.1 scaling factor")
            return 0.1
        else:
            print("  -> No scaling applied")
            return 1.0
    
    def calculate_fof2_from_ne(self, ne_profile, altitudes, conversion_factor=1.0):
        """Calculate foF2 from electron density profile"""
        # Convert NE units
        ne_corrected = ne_profile * conversion_factor
        
        # Remove invalid values and focus on F2 region
        valid_mask = (ne_corrected > 0) & (altitudes >= 150) & (altitudes <= 500)
        
        if not valid_mask.any():
            return np.nan
            
        # Find maximum in F2 region
        ne_f2_region = ne_corrected[valid_mask]
        ne_max = np.max(ne_f2_region)
        
        # Calculate foF2 in MHz
        # foF2 = 8.98 * sqrt(Ne_max) where Ne_max is in electrons/cm^3
        fof2 = 8.98 * np.sqrt(ne_max)
        
        return fof2
    
    def optimize_dtypes(self, df):
        """Aggressively optimize DataFrame dtypes"""
        # Convert float64 to float32 (saves ~50% memory)
        float_cols = df.select_dtypes(include=[np.float64]).columns
        for col in float_cols:
            if col not in ['UT1_UNIX']:  # Keep timestamp precision
                df[col] = df[col].astype(np.float32)
        
        # Optimize integers
        int_cols = df.select_dtypes(include=[np.int64]).columns
        for col in int_cols:
            if col != 'UT1_UNIX':
                df[col] = pd.to_numeric(df[col], downcast='integer')
        
        # Convert object columns to category where appropriate
        obj_cols = df.select_dtypes(include=['object']).columns
        for col in obj_cols:
            if df[col].nunique() < len(df) * 0.5:  # If less than 50% unique values
                df[col] = df[col].astype('category')
                
        return df
    
    def load_ionosonde_data(self):
        """Load and prepare ionosonde data"""
        print("Loading ionosonde data...")
        
        # Load modeled data
        ionosonde_modeled = pd.read_csv(self.ionosonde_modeled_csv)
        
        # Load actual data
        ionosonde_actual = pd.read_csv(self.ionosonde_actual_csv)
        ionosonde_actual['timestamps'] = pd.to_datetime(
            ionosonde_actual['datetime'], 
            format='%d/%m/%Y %H:%M', 
            errors='coerce'
        ).astype(int) / 10**9
        
        # Combine datasets
        ionosonde = pd.concat([ionosonde_modeled, ionosonde_actual], ignore_index=True)
        ionosonde['UT1_UNIX'] = ionosonde['timestamps']
        
        # Apply adjustments for Svalbard location
        ionosonde['foF2_adjusted'] = ionosonde['fof2'] * 0.88
        ionosonde['foE_adjusted'] = ionosonde['foe'] * 0.92
        ionosonde['dvxe_adjusted'] = ionosonde['dvxe'] * 1.05
        ionosonde['dvye_adjusted'] = ionosonde['dvye'] * 1.05
        ionosonde['dvze_adjusted'] = ionosonde['dvze'] * 1.08
        
        # Round to 5-minute intervals
        ionosonde['UT1_UNIX_5min'] = (ionosonde['UT1_UNIX'] / 300).round() * 300
        
        # Aggregate to unique timestamps
        ionosonde_agg = ionosonde.groupby('UT1_UNIX_5min').agg({
            'foF2_adjusted': 'mean',
            'foE_adjusted': 'mean',
            'dvxe_adjusted': 'mean',
            'dvye_adjusted': 'mean',
            'dvze_adjusted': 'mean'
        }).reset_index()
        
        # Optimize memory
        ionosonde_agg = self.optimize_dtypes(ionosonde_agg)
        
        return ionosonde_agg
    
    def load_omniweb_data(self):
        """Load and prepare OMNIWeb data"""
        print("Loading OMNIWeb data...")
        
        omniweb = pd.read_csv(self.omniweb_csv)
        
        # Convert to datetime
        def omni_to_unix(row):
            try:
                year = int(row['YEAR'])
                doy = int(row['DOY'])
                hour = int(row['Hour'])
                return datetime(year, 1, 1) + timedelta(days=doy - 1, hours=hour)
            except:
                return pd.NaT
        
        omniweb['datetime_temp'] = omniweb.apply(omni_to_unix, axis=1)
        valid_timestamps = omniweb['datetime_temp'].notna()
        omniweb = omniweb[valid_timestamps].copy()
        omniweb['UT1_UNIX'] = omniweb['datetime_temp'].astype(int) / 10**9
        
        # Fix Kp scaling
        if omniweb['Kp index'].max() > 9:
            omniweb['Kp index'] = omniweb['Kp index'] / 10
        
        # Create interpolation grid
        start_time = datetime(2007, 3, 1)
        end_time = datetime(2008, 2, 29, 23, 59, 59)
        time_grid = pd.date_range(start_time, end_time, freq='5min')
        time_grid_unix = time_grid.astype(int) / 10**9
        
        omni_interp = pd.DataFrame({'UT1_UNIX': time_grid_unix})
        
        # Interpolate key parameters
        for col in ['Kp index', 'AE-index, nT', 'BZ, nT (GSE)', 
                   'SW Proton Density, N/cm^3', 'SW Plasma Speed, km/s', 'f10.7_index']:
            if col in omniweb.columns:
                valid_data = omniweb[omniweb[col].notna()]
                if len(valid_data) > 1:
                    interp_func = interp1d(valid_data['UT1_UNIX'], valid_data[col], 
                                         kind='linear', fill_value='extrapolate', 
                                         bounds_error=False)
                    omni_interp[col] = interp_func(time_grid_unix)
        
        # Optimize memory
        omni_interp = self.optimize_dtypes(omni_interp)
        
        return omni_interp
    
    def process_chunk(self, chunk, ionosonde_data, omni_data, ne_conversion):
        """Process a single chunk of ESR data"""
        
        # Optimize chunk dtypes first
        chunk = self.optimize_dtypes(chunk)
        
        # Round timestamps to 5-minute intervals
        chunk['UT1_UNIX_5min'] = (chunk['UT1_UNIX'] / 300).round() * 300
        
        # Calculate foF2 from NE profiles
        fof2_values = []
        for (timestamp, recno), group in chunk.groupby(['UT1_UNIX_5min', 'RECNO']):
            if len(group) > 0:
                fof2 = self.calculate_fof2_from_ne(
                    group['NE'].values,
                    group['GDALT'].values,
                    ne_conversion
                )
                fof2_values.extend([fof2] * len(group))
        
        chunk['foF2_esr'] = np.array(fof2_values, dtype=np.float32)
        
        # Add flux direction
        if 'flux_direction' not in chunk.columns:
            chunk['flux_direction'] = 'neutral'  # Default value
            chunk.loc[(chunk.get('FION', 0) >= 1e13) & (chunk['VO'] >= 200), 'flux_direction'] = 'upward'
            chunk.loc[chunk.get('FION', 0) < 0, 'flux_direction'] = 'downward'
        
        # Merge ionosonde data
        chunk = chunk.merge(ionosonde_data, on='UT1_UNIX_5min', how='left')
        
        # Merge OMNIWeb data
        chunk = chunk.merge(omni_data, 
                           left_on='UT1_UNIX_5min', 
                           right_on='UT1_UNIX', 
                           how='left', 
                           suffixes=('', '_omni'))
        
        # Add geomagnetic classifications
        if 'Kp index' in chunk.columns:
            chunk['geomagnetic_condition'] = 'quiet'  # Default
            chunk.loc[chunk['Kp index'] > 2, 'geomagnetic_condition'] = 'moderate'
            chunk.loc[chunk['Kp index'] > 5, 'geomagnetic_condition'] = 'disturbed'
            
        if 'AE-index, nT' in chunk.columns:
            chunk['substorm'] = chunk['AE-index, nT'] > 500
        
        # Clean up columns
        chunk = chunk.drop(columns=['UT1_UNIX_5min', 'UT1_UNIX_omni'], errors='ignore')
        
        # Final optimization
        chunk = self.optimize_dtypes(chunk)
        
        return chunk
    
    def concatenate_files_simple(self, chunk_files, output_file):
        """Simple file concatenation without any sorting"""
        print("Concatenating files (no sorting)...")
        
        # Initialize with first file
        first_chunk = pd.read_parquet(chunk_files[0])
        first_chunk.to_parquet(output_file, compression='snappy', index=False)
        total_rows = len(first_chunk)
        del first_chunk
        gc.collect()
        
        print(f"  Initialized with file 1/{len(chunk_files)}")
        
        # Append remaining files one by one
        for i, chunk_file in enumerate(chunk_files[1:], 2):
            print(f"  Appending file {i}/{len(chunk_files)} - Memory: {self.get_memory_usage():.2f} GB")
            
            # Read new chunk
            new_chunk = pd.read_parquet(chunk_file)
            total_rows += len(new_chunk)
            
            # Read existing data
            existing_data = pd.read_parquet(output_file)
            
            # Concatenate
            combined = pd.concat([existing_data, new_chunk], ignore_index=True)
            
            # Save back (no sorting!)
            combined.to_parquet(output_file, compression='snappy', index=False)
            
            # Clean up
            del new_chunk, existing_data, combined
            gc.collect()
        
        print(f"  Concatenation complete. Total rows: {total_rows:,}")
        return total_rows
    
    def run_processing(self, chunk_size=100000):
        """Main processing function"""
        print("=== ULTRA MEMORY-EFFICIENT PIPELINE ===")
        print(f"Starting with {self.get_memory_usage():.2f} GB memory usage")
        
        # Load supporting data
        ionosonde_data = self.load_ionosonde_data()
        omni_data = self.load_omniweb_data()
        
        print(f"Support data loaded. Memory: {self.get_memory_usage():.2f} GB")
        print(f"Ionosonde records: {len(ionosonde_data):,}")
        print(f"OMNIWeb records: {len(omni_data):,}")
        
        # Diagnose NE units
        print("\nDiagnosing NE units...")
        sample_chunk = pd.read_csv(self.esr_csv, nrows=5000)
        ne_conversion = self.check_ne_units(sample_chunk['NE'])
        del sample_chunk
        gc.collect()
        
        # Process ESR data in chunks
        print(f"\nProcessing ESR data in {chunk_size:,} record chunks...")
        
        chunk_files = []
        chunks_dir = f"{self.output_dir}/temp_chunks"
        os.makedirs(chunks_dir, exist_ok=True)
        
        chunk_reader = pd.read_csv(self.esr_csv, chunksize=chunk_size)
        
        for i, raw_chunk in enumerate(chunk_reader):
            print(f"\nChunk {i+1}: {len(raw_chunk):,} records")
            print(f"  Memory before: {self.get_memory_usage():.2f} GB")
            
            # Process chunk
            processed_chunk = self.process_chunk(raw_chunk, ionosonde_data, omni_data, ne_conversion)
            
            # Save chunk
            chunk_file = f"{chunks_dir}/chunk_{i:04d}.parquet"
            processed_chunk.to_parquet(chunk_file, compression='snappy', index=False)
            chunk_files.append(chunk_file)
            
            # Validation on first chunk
            if i == 0:
                print(f"  Validation - foF2_esr range: {processed_chunk['foF2_esr'].min():.2f} to {processed_chunk['foF2_esr'].max():.2f} MHz")
                if processed_chunk['foF2_esr'].max() > 50:
                    print("  ⚠️ foF2 values still very high - consider more aggressive NE scaling")
                elif processed_chunk['foF2_esr'].max() < 0.1:
                    print("  ⚠️ foF2 values very low - consider less aggressive NE scaling")
                else:
                    print("  ✅ foF2 values look reasonable")
            
            # Clean up
            del raw_chunk, processed_chunk
            gc.collect()
            print(f"  Memory after: {self.get_memory_usage():.2f} GB")
        
        # Clear support data
        del ionosonde_data, omni_data
        gc.collect()
        
        print(f"\nAll chunks processed. Total chunks: {len(chunk_files)}")
        print(f"Memory usage: {self.get_memory_usage():.2f} GB")
        
        # Combine all chunks
        print("\nCombining chunks...")
        output_file = f"{self.output_dir}/ionosphere_data_combined.parquet"
        total_records = self.concatenate_files_simple(chunk_files, output_file)
        
        # Clean up temporary files
        print("Cleaning up temporary files...")
        for chunk_file in chunk_files:
            try:
                os.remove(chunk_file)
            except:
                pass
        
        try:
            os.rmdir(chunks_dir)
        except:
            pass
        
        print(f"\n🎉 PROCESSING COMPLETE!")
        print(f"Output file: {output_file}")
        print(f"Total records: {total_records:,}")
        print(f"Final memory usage: {self.get_memory_usage():.2f} GB")
        
        # Quick file info
        file_size_gb = os.path.getsize(output_file) / (1024**3)
        print(f"File size: {file_size_gb:.2f} GB")
        
        return output_file

# Run the processor
if __name__ == "__main__":
    processor = UltraEfficientProcessor()
    result_file = processor.run_processing(chunk_size=100000)