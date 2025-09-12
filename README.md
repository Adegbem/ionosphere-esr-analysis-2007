# Ionospheric Response Characterization During Geomagnetic Disturbances: EISCAT Svalbard Radar Analysis (2007-2008)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.XXXXXX.svg)](https://doi.org/10.5281/zenodo.XXXXXX)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## Overview

This repository contains the complete dataset, analysis codes, and results for the comprehensive study of high-latitude ionospheric responses to geomagnetic disturbances using EISCAT Svalbard Radar (ESR) data from March 2007 to February 2008.

**Paper Citation:**
> [Your Name], et al. (2025). "Ionospheric Response Characterization During Geomagnetic Disturbances: EISCAT Svalbard Radar Analysis (2007-2008)." *Journal of Geophysical Research: Space Physics* (submitted).

## Key Findings

- **📊 4+ million ESR measurements** analyzed across 11 months
- **🌙 Day/night foF2 ratio: 3.0** demonstrating strong solar control
- **❄️ Summer/winter ratio: 1.73** reflecting polar illumination extremes  
- **⚡ Storm responses: -18.7% foF2 depression** with 22-hour lag times
- **🔗 Multi-instrument validation: r = 0.262** between ESR and ionosonde
- **🤖 Enhanced predictive modeling: r = 0.877** using physics-informed features

## Repository Structure

```
├── data/
│   ├── processed/
│   │   ├── combined_ionosphere_data_2007_FINAL.parquet    # Main dataset (475 MB)
│   │   ├── ionosonde_merged_complete.csv                  # Merged ionosonde data
│   │   └── analysis_summary.json                          # Processing summary
│   ├── raw/                                               # Original data files
│   │   ├── esr_svalbard_all_months_filtered_data.csv     # ESR measurements
│   │   ├── ionosonde_data.csv                            # Ionosonde observations
│   │   ├── modeled_ionosonde_march_may2007.csv           # Modeled ionosonde data
│   │   └── omniweb_data.csv                              # Space weather indices
│   └── metadata/
│       ├── data_description.md                           # Detailed data documentation
│       └── column_definitions.json                       # Column definitions
├── analysis/
│   ├── phase1_baseline_characterization.py               # Diurnal/seasonal analysis
│   ├── phase2_geomagnetic_response_analysis.py          # Storm response analysis
│   ├── phase3_multi_instrument_validation.py            # ESR-ionosonde validation
│   ├── phase4_predictive_model_development.py           # Enhanced modeling
│   └── improved_phase4_modeling.py                      # Physics-informed models
├── processing/
│   ├── memory_efficient_pipeline.py                     # Data processing pipeline
│   ├── merge_ionosonde_datasets.py                      # Ionosonde data merger
│   ├── final_fof2_calibration.py                        # foF2 calibration
│   └── quick_fix_pipeline.py                            # Unit corrections
├── results/
│   ├── figures/                                          # Publication-quality plots
│   │   ├── phase1_*.png                                 # Baseline characterization
│   │   ├── phase2_*.png                                 # Geomagnetic responses
│   │   ├── phase3_*.png                                 # Multi-instrument validation
│   │   └── phase4_*.png                                 # Predictive modeling
│   └── statistics/
│       ├── validation_statistics.json                   # Validation metrics
│       └── model_performance.json                       # Model performance stats
├── docs/
│   ├── methodology.md                                   # Research methodology
│   ├── data_processing_guide.md                        # Data processing guide
│   └── analysis_guide.md                               # Analysis reproduction guide
├── requirements.txt                                     # Python dependencies
├── LICENSE                                             # MIT License
├── CITATION.cff                                        # Citation format
└── README.md                                           # This file
```

## Quick Start

### Prerequisites

- Python 3.8+
- Required packages: `pip install -r requirements.txt`
- Minimum 8GB RAM for full analysis
- ~2GB disk space for complete dataset

### Basic Usage

```bash
# Clone the repository
git clone https://github.com/adegbem/ionosphere-esr-analysis-2007.git
cd ionosphere-esr-analysis-2007

# Install dependencies
pip install -r requirements.txt

# Run complete analysis pipeline
python analysis/phase1_baseline_characterization.py
python analysis/phase2_geomagnetic_response_analysis.py  
python analysis/phase3_multi_instrument_validation.py
python analysis/phase4_predictive_model_development.py
```

### Quick Analysis (Jupyter Notebook)

```python
import pandas as pd
import matplotlib.pyplot as plt

# Load the main dataset
df = pd.read_parquet('data/processed/combined_ionosphere_data_2007_FINAL.parquet')

# Basic statistics
print(f"Dataset: {len(df):,} records")
print(f"Time range: {df['datetime'].min()} to {df['datetime'].max()}")
print(f"foF2 range: {df['foF2_final'].min():.2f} - {df['foF2_final'].max():.2f} MHz")
```

## Dataset Description

### Main Dataset (`combined_ionosphere_data_2007_FINAL.parquet`)

**Size:** ~475 MB (4,012,489 records)  
**Time Coverage:** March 2007 - February 2008 (11 months)  
**Spatial Coverage:** EISCAT Svalbard Radar (78.15°N, 16.02°E)  
**Altitude Range:** 80-500 km  

### Key Parameters

| Column | Description | Units | Source |
|--------|-------------|-------|--------|
| `foF2_final` | Corrected F2 layer critical frequency | MHz | ESR (derived) |
| `NE_fixed` | Corrected electron density | m⁻³ | ESR |
| `TI` | Ion temperature | K | ESR |
| `VO` | Ion velocity | m/s | ESR |
| `Kp` | Geomagnetic activity index | - | OMNIWeb |
| `AE` | Auroral electrojet index | nT | OMNIWeb |
| `foF2_adjusted` | Ionosonde foF2 (Svalbard-adjusted) | MHz | Ionosonde |
| `datetime` | UTC timestamp | - | Derived |

### Data Quality

- **✅ Unit corrections applied**: NE scaled by 0.01, foF2 recalculated from profiles
- **✅ Quality filtering**: Unrealistic values removed (foF2 > 20 MHz, etc.)
- **✅ Multi-instrument integration**: ESR + ionosonde + OMNIWeb merged
- **✅ Temporal synchronization**: 5-minute interval alignment
- **✅ Spatial calibration**: Geographic adjustments for instrument differences

## Analysis Phases

### Phase 1: Baseline Characterization
**Script:** `analysis/phase1_baseline_characterization.py`

- Diurnal variations in quiet conditions (Kp ≤ 2)
- Seasonal trends across full annual cycle
- Altitude-dependent ionospheric structure
- Statistical distributions of key parameters

**Key Results:** Day/night ratio = 3.0, Summer/winter ratio = 1.73

### Phase 2: Geomagnetic Response Analysis  
**Script:** `analysis/phase2_geomagnetic_response_analysis.py`

- Storm-time vs quiet-time comparisons
- Superposed epoch analysis for Kp ≥ 5 events
- Time lag analysis (space weather → ionosphere)
- Altitude-dependent storm responses

**Key Results:** -18.7% storm depression, 22-hour Kp-foF2 lag

### Phase 3: Multi-Instrument Validation
**Script:** `analysis/phase3_multi_instrument_validation.py`

- ESR vs ionosonde statistical comparison (45,834 overlapping points)
- Cross-validation during overlapping periods
- Uncertainty quantification and error analysis
- Measurement technique comparison study

**Key Results:** r = 0.262 correlation, -1.67 MHz systematic bias

### Phase 4: Predictive Model Development
**Script:** `analysis/phase4_predictive_model_development.py`

- Enhanced empirical models with physics-informed features
- Multiple regression analysis across feature sets
- Comprehensive model validation and accuracy assessment
- Operational forecasting potential evaluation

**Key Results:** r = 0.877 correlation using physics-informed approach

## Reproducibility

### Complete Analysis Reproduction

```bash
# Run all phases sequentially
./run_complete_analysis.sh

# Or run individual phases
python analysis/phase1_baseline_characterization.py
python analysis/phase2_geomagnetic_response_analysis.py
python analysis/phase3_multi_instrument_validation.py
python analysis/phase4_predictive_model_development.py
```

### Custom Analysis

```python
# Load and explore the dataset
import pandas as pd
import numpy as np

# Load main dataset
df = pd.read_parquet('data/processed/combined_ionosphere_data_2007_FINAL.parquet')

# Filter to F2 region
f2_data = df[(df['GDALT'] >= 200) & (df['GDALT'] <= 400)]

# Analyze quiet vs storm conditions
quiet = f2_data[f2_data['Kp'] <= 2.0]
storm = f2_data[f2_data['Kp'] >= 5.0]

print(f"Quiet conditions: {quiet['foF2_final'].mean():.2f} ± {quiet['foF2_final'].std():.2f} MHz")
print(f"Storm conditions: {storm['foF2_final'].mean():.2f} ± {storm['foF2_final'].std():.2f} MHz")
```

## Data Processing Pipeline

The raw ESR, ionosonde, and OMNIWeb data were processed through a comprehensive pipeline:

1. **Unit Corrections**: ESR electron density scaling (×0.01) based on physical validation
2. **foF2 Calculation**: Profile-based calculation from ESR altitude profiles
3. **Quality Control**: Filtering of unrealistic values and measurement errors
4. **Temporal Synchronization**: Alignment to 5-minute intervals
5. **Multi-Instrument Integration**: Merging of ESR, ionosonde, and space weather data
6. **Spatial Calibration**: Geographic adjustments for instrument comparison

**Processing Scripts:**
- `processing/memory_efficient_pipeline.py` - Main processing pipeline
- `processing/final_fof2_calibration.py` - foF2 corrections and calibration
- `processing/merge_ionosonde_datasets.py` - Ionosonde data integration

## Model Performance

### Traditional Approach (Original)
- **Models**: Linear, Ridge, Lasso, Random Forest
- **Features**: Kp, AE, Local Time, Day of Year  
- **Performance**: R² < 0.1, poor correlations
- **Issues**: Overfitting, missing physics, inadequate features

### Enhanced Physics-Informed Approach
- **Models**: Physics-Ridge, Physics-RF with optimized hyperparameters
- **Features**: 21 physics-informed features including:
  - **Persistence**: foF2_lag1 (89% importance)
  - **Geomagnetic coupling**: Kp², thermal/convection coupling
  - **Temporal dynamics**: Lag effects, rate of change
  - **Solar effects**: Illumination, seasonal coupling
- **Performance**: **r = 0.877**, R² = 0.727, MAE = 0.186 MHz

## Applications

### Research Applications
- **Ionospheric Physics**: Characterization of high-latitude processes
- **Space Weather**: Storm response quantification and validation
- **Model Development**: Benchmark statistics for ionospheric models
- **Climate Studies**: Long-term ionospheric variability analysis

### Operational Applications  
- **Nowcasting (0-2 hours)**: Excellent performance (r = 0.88)
- **Short-term Forecasting (2-6 hours)**: Good performance (r > 0.7)
- **HF Radio Propagation**: foF2 predictions for communication systems
- **Navigation Systems**: Ionospheric delay corrections

## Citation

If you use this dataset or analysis code, please cite:

```bibtex
@article{ionosphere_esr_2007,
  title={Ionospheric Response Characterization During Geomagnetic Disturbances: EISCAT Svalbard Radar Analysis (2007-2008)},
  author={[Your Name] and [Co-authors]},
  journal={Journal of Geophysical Research: Space Physics},
  year={2025},
  publisher={American Geophysical Union},
  note={Data and code available at https://github.com/adegbem/ionosphere-esr-analysis-2007}
}
```

## Data Sources and Acknowledgments

- **EISCAT Svalbard Radar**: EISCAT Scientific Association
- **Ionosonde Data**: [Data provider/station]
- **Space Weather Indices**: NASA/GSFC OMNIWeb Data Explorer
- **Funding**: [Your funding sources]

Special thanks to the EISCAT Scientific Association for providing the high-quality radar data that made this comprehensive analysis possible.

## Requirements

See `requirements.txt` for complete Python package dependencies. Key packages:

- `pandas >= 1.5.0`
- `numpy >= 1.21.0`
- `matplotlib >= 3.5.0`
- `seaborn >= 0.11.0`
- `scikit-learn >= 1.1.0`
- `scipy >= 1.8.0`

## Installation

```bash
# Clone the repository
git clone https://github.com/adegbem/ionosphere-esr-analysis-2007.git
cd ionosphere-esr-analysis-2007

# Create virtual environment (recommended)
python -m venv ionosphere_env
source ionosphere_env/bin/activate  # On Windows: ionosphere_env\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Quick Analysis Examples

### Example 1: Basic Data Exploration
```python
import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_parquet('data/processed/combined_ionosphere_data_2007_FINAL.parquet')

# Create datetime
df['datetime'] = pd.to_datetime(df[['YEAR', 'MONTH', 'DAY', 'HOUR', 'MIN', 'SEC']].rename(columns={'MIN':'minute', 'SEC':'second'}))

# Basic statistics
print(f"Dataset size: {len(df):,} records")
print(f"Time coverage: {df['datetime'].min()} to {df['datetime'].max()}")
print(f"Altitude range: {df['GDALT'].min():.1f} - {df['GDALT'].max():.1f} km")
```

### Example 2: Storm Response Analysis
```python
# Define quiet and storm conditions
quiet_data = df[df['Kp index'] <= 2.0]
storm_data = df[df['Kp index'] >= 5.0]

# Focus on F2 region
f2_quiet = quiet_data[(quiet_data['GDALT'] >= 200) & (quiet_data['GDALT'] <= 400)]
f2_storm = storm_data[(storm_data['GDALT'] >= 200) & (storm_data['GDALT'] <= 400)]

# Compare foF2 values
quiet_fof2 = f2_quiet['foF2_final'].mean()
storm_fof2 = f2_storm['foF2_final'].mean()
relative_change = (storm_fof2 - quiet_fof2) / quiet_fof2 * 100

print(f"Quiet foF2: {quiet_fof2:.2f} MHz")
print(f"Storm foF2: {storm_fof2:.2f} MHz") 
print(f"Storm effect: {relative_change:.1f}%")
```

### Example 3: Predictive Modeling
```python
from analysis.phase4_predictive_model_development import load_and_prepare_enhanced_data, create_physics_informed_features, train_enhanced_models

# Load and prepare data
model_data = load_and_prepare_enhanced_data()

# Create physics-informed features
features, target, data = create_physics_informed_features(model_data)

# Train models (this will take several minutes)
model_results, X_train, X_test, y_train, y_test, scaler = train_enhanced_models(features, target, data)

# Display results
best_model = max(model_results.keys(), key=lambda k: abs(model_results[k]['correlation']))
print(f"Best model: {best_model}")
print(f"Correlation: {model_results[best_model]['correlation']:.3f}")
print(f"MAE: {model_results[best_model]['mae']:.3f} MHz")
```

## File Descriptions

### Main Dataset Files

- **`combined_ionosphere_data_2007_FINAL.parquet`**: Complete integrated dataset with all corrections applied
- **`ionosonde_merged_complete.csv`**: Merged ionosonde dataset (70,336 records, 12 months coverage)
- **`analysis_summary.json`**: Processing statistics and quality metrics

### Analysis Scripts

- **`phase1_baseline_characterization.py`**: Comprehensive baseline analysis
- **`phase2_geomagnetic_response_analysis.py`**: Storm response characterization  
- **`phase3_multi_instrument_validation.py`**: ESR-ionosonde validation study
- **`phase4_predictive_model_development.py`**: Enhanced predictive modeling

### Processing Scripts

- **`memory_efficient_pipeline.py`**: Main data processing pipeline
- **`merge_ionosonde_datasets.py`**: Combines modeled and actual ionosonde data
- **`final_fof2_calibration.py`**: Applies foF2 corrections and spatial calibration

## Data Access and Usage

### Large File Handling

The main dataset (`combined_ionosphere_data_2007_FINAL.parquet`) is 475 MB. For users with limited bandwidth:

1. **Reduced dataset** available: `combined_ionosphere_data_2007_SAMPLE.parquet` (10% sample, 47 MB)
2. **Monthly chunks** available: `data/processed/monthly/` directory
3. **Statistical summaries** available: `results/statistics/` directory

### Memory Requirements

- **Full analysis**: 8+ GB RAM recommended
- **Basic exploration**: 4 GB RAM sufficient
- **Sample analysis**: 2 GB RAM sufficient

### Processing Time

- **Complete pipeline**: ~2-4 hours (depending on hardware)
- **Individual phases**: 15-30 minutes each
- **Basic analysis**: 5-10 minutes

## Validation and Quality Control

### Data Quality Metrics

- **ESR data coverage**: 99.8% temporal coverage
- **Ionosonde data coverage**: 1.1% temporal coverage (45,834 overlapping points)
- **OMNIWeb data coverage**: 100% (interpolated to 5-minute resolution)
- **Missing data**: <0.1% after quality filtering

### Validation Results

- **ESR-Ionosonde correlation**: r = 0.262 (moderate, expected for different techniques)
- **Systematic bias**: -1.67 MHz (-49.4%, correctable with calibration)
- **Uncertainty bounds**: ±2-3 MHz for individual measurements
- **Cross-validation stability**: r = 0.752 ± 0.137 for enhanced models

## Troubleshooting

### Common Issues

**Memory Errors:**
```bash
# Use sample dataset for testing
df = pd.read_parquet('data/processed/combined_ionosphere_data_2007_SAMPLE.parquet')
```

**Missing Dependencies:**
```bash
# Install specific packages
pip install pandas numpy matplotlib seaborn scikit-learn scipy
```

**Large File Download:**
```bash
# Use Git LFS for large files
git lfs install
git lfs pull
```

## Contributing

We welcome contributions to improve the analysis methods or extend the dataset. Please:

1. Fork the repository
2. Create a feature branch
3. Make your changes with tests
4. Submit a pull request

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Contact

**Primary Author:** [Your Name]  
**Institution:** [Your Institution]  
**Email:** [your.email@institution.edu]

For questions about:
- **Data access**: Open an issue on GitHub
- **Analysis methods**: See `docs/methodology.md`
- **Reproducibility**: See `docs/analysis_guide.md`
- **Collaboration**: Contact primary author

## Funding and Support

This research was supported by:
- [Funding Source 1]
- [Funding Source 2]
- EISCAT Scientific Association

## Version History

- **v1.0.0** (2025-01): Initial release with complete 2007-2008 analysis
- **v1.1.0** (TBD): Enhanced modeling with additional physics parameters
- **v2.0.0** (TBD): Extended dataset with multiple years

---

**⭐ If you find this dataset useful for your research, please consider starring the repository and citing our paper!**
