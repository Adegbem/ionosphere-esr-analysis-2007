# Dataset Description: EISCAT Svalbard Radar Ionospheric Analysis (2007-2008)

## Overview

This dataset contains comprehensive ionospheric measurements from the EISCAT Svalbard Radar (ESR) integrated with ground-based ionosonde observations and space weather indices, covering March 2007 to February 2008.

## Dataset Characteristics

- **Total Records**: 4,012,489 individual measurements
- **Temporal Coverage**: March 1, 2007 - February 29, 2008 (11 months)
- **Spatial Coverage**: EISCAT Svalbard Radar (78.15°N, 16.02°E)
- **Altitude Range**: 80-500 km
- **Temporal Resolution**: ~2-minute ESR measurements, aggregated to 5-minute intervals
- **File Format**: Parquet (compressed, efficient)
- **File Size**: ~475 MB

## Data Sources

### Primary Source: EISCAT Svalbard Radar (ESR)
- **Location**: Longyearbyen, Svalbard (78.15°N, 16.02°E)
- **Measurement Technique**: Incoherent Scatter Radar
- **Parameters**: Electron density (Ne), Ion temperature (Ti), Ion velocity (Vi)
- **Altitude Coverage**: 80-500 km
- **Temporal Resolution**: ~2 minutes

### Supporting Sources:
- **Ionosonde Data**: Ground-based vertical sounding, spatially adjusted for Svalbard
- **OMNIWeb Data**: NASA/GSFC space weather indices and solar wind parameters
- **Solar Indices**: F10.7 solar flux proxy

## Column Definitions

### Time and Location
| Column | Description | Units | Example |
|--------|-------------|-------|---------|
| `YEAR` | Year | - | 2007 |
| `MONTH` | Month | - | 3 |
| `DAY` | Day | - | 15 |
| `HOUR` | Hour (UTC) | - | 12 |
| `MIN` | Minute | - | 30 |
| `SEC` | Second | - | 0 |
| `datetime` | Constructed datetime | UTC | 2007-03-15 12:30:00 |
| `GDALT` | Geodetic altitude | km | 250.5 |

### ESR Measurements (Corrected)
| Column | Description | Units | Typical Range |
|--------|-------------|-------|---------------|
| `NE_fixed` | Electron density (corrected) | m⁻³ | 10⁹ - 10¹² |
| `TI` | Ion temperature | K | 500 - 3000 |
| `VO` | Ion velocity (line-of-sight) | m/s | -500 to +500 |
| `foF2_final` | F2 critical frequency (calibrated) | MHz | 1 - 15 |

### ESR Derived Parameters
| Column | Description | Units | Notes |
|--------|-------------|-------|-------|
| `foF2_esr` | ESR-derived foF2 | MHz | Calculated from NE profiles |
| `foF2_profile` | Profile-based foF2 | MHz | From altitude profiles |
| `flux_direction` | Ion flux direction | categorical | upward/downward/neutral |

### Ionosonde Measurements (Adjusted)
| Column | Description | Units | Coverage |
|--------|-------------|-------|----------|
| `foF2_adjusted` | Ionosonde foF2 (Svalbard-adjusted) | MHz | 1.1% temporal |
| `foE_adjusted` | E layer critical frequency | MHz | 1.1% temporal |
| `dvxe_adjusted` | E region drift velocity (x) | m/s | 1.1% temporal |
| `dvye_adjusted` | E region drift velocity (y) | m/s | 1.1% temporal |
| `dvze_adjusted` | E region drift velocity (z) | m/s | 1.1% temporal |

### Space Weather Indices
| Column | Description | Units | Source |
|--------|-------------|-------|--------|
| `Kp` | Geomagnetic activity index | 0-9 | OMNIWeb |
| `AE` | Auroral electrojet index | nT | OMNIWeb |
| `BZ, nT (GSE)` | Interplanetary magnetic field Bz | nT | OMNIWeb |
| `SW Proton Density, N/cm^3` | Solar wind proton density | cm⁻³ | OMNIWeb |
| `SW Plasma Speed, km/s` | Solar wind speed | km/s | OMNIWeb |
| `f10.7_index` | Solar flux index | SFU | OMNIWeb |

### Derived Classifications
| Column | Description | Values | Definition |
|--------|-------------|--------|------------|
| `geomagnetic_condition` | Activity level | quiet/moderate/disturbed | Based on Kp thresholds |
| `substorm` | Substorm indicator | True/False | AE > 500 nT |
| `season` | Meteorological season | Winter/Spring/Summer/Autumn | Standard definitions |
| `local_time` | Local time (approximate) | 0-23 | UTC + 1 hour |

## Data Quality and Processing

### Quality Control Measures

1. **Unit Corrections**: ESR electron density scaled by 0.01 based on physical validation
2. **Profile-based foF2**: Calculated from complete altitude profiles (150-500 km)
3. **Spatial Calibration**: Ionosonde values adjusted for geographic differences
4. **Outlier Removal**: Values >3σ from mean removed
5. **Physical Constraints**: foF2 < 20 MHz, NE > 0, realistic Ti ranges

### Known Limitations

1. **Ionosonde Coverage**: Limited to 1.1% temporal overlap (45,834 points)
2. **Geographic Separation**: ESR-ionosonde comparison affected by spatial differences
3. **Temporal Gaps**: Minor data gaps during radar maintenance periods
4. **Calibration Uncertainty**: ±10-20% systematic uncertainty in absolute values

### Data Processing History

1. **Raw Data Loading**: Individual ESR, ionosonde, OMNIWeb files loaded
2. **Temporal Synchronization**: Aligned to 5-minute intervals
3. **Unit Corrections**: Applied based on physical validation
4. **Multi-instrument Integration**: Merged on temporal coordinates
5. **Quality Filtering**: Applied physical constraints and outlier removal
6. **Final Calibration**: Profile-based foF2 calculation and spatial adjustment

## Usage Recommendations

### For Space Weather Research
- Use `foF2_final` for most accurate foF2 values
- Focus on F2 region data (200-400 km altitude)
- Consider systematic bias when comparing with other datasets
- Use uncertainty bounds (±2-3 MHz) for error analysis

### For Ionospheric Physics
- Analyze `NE_fixed`, `TI`, `VO` for comprehensive plasma characterization
- Use altitude profiles for detailed ionospheric structure studies
- Correlate with `Kp`, `AE` indices for geomagnetic response analysis
- Consider seasonal and diurnal variations in analysis

### For Model Development
- Use physics-informed features for best performance
- Include lag features for ionospheric persistence
- Apply proper time series validation techniques
- Consider correlation metrics over R² for ionospheric data

### For Operational Applications
- Nowcasting (0-2h): Excellent performance (r = 0.88)
- Short-term forecasting (2-6h): Good performance (r > 0.7)
- Include uncertainty quantification in operational products
- Update models with latest observations for best performance

## Data Integrity

**Checksums (MD5):**
- `combined_ionosphere_data_2007_FINAL.parquet`: [to be calculated]
- `ionosonde_merged_complete.csv`: [to be calculated]

**Data Validation:**
- Cross-correlation checks performed between all data sources
- Physical constraint validation applied
- Statistical outlier detection and removal
- Multi-instrument comparison and bias correction

## Related Datasets

- **EISCAT Data Portal**: https://eiscat.se/scientist/data/
- **OMNIWeb Data**: https://omniweb.gsfc.nasa.gov/
- **Ionosonde Data**: [Specify source/station]

## Citation Guidance

When using this dataset, please cite:

1. **Primary Paper**: [Your paper citation]
2. **EISCAT Data**: EISCAT Scientific Association
3. **OMNIWeb Data**: NASA/GSFC OMNIWeb Data Explorer
4. **This Repository**: Use the CITATION.cff file or DOI

## Updates and Versions

This is version 1.0.0 of the dataset. Future versions may include:
- Extended temporal coverage
- Additional validation datasets
- Enhanced processing algorithms
- Improved uncertainty quantification

Check the repository releases for updates and version history.
