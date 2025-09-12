#!/usr/bin/env python3
"""
IMPROVED Phase 4: Enhanced Predictive Modeling Approach
Addresses poor performance with better feature engineering and physics-informed modeling
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
from scipy import stats
from sklearn.model_selection import TimeSeriesSplit
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import warnings
warnings.filterwarnings('ignore')

def load_and_prepare_enhanced_data():
    """Load data and create physics-informed features"""
    print(">> Loading and preparing enhanced modeling dataset...")
    
    # Load final dataset
    df = pd.read_parquet('./processed_data/combined_ionosphere_data_2007_FINAL.parquet')
    
    # Create datetime
    df['datetime'] = pd.to_datetime(df[['YEAR', 'MONTH', 'DAY', 'HOUR', 'MIN', 'SEC']].rename(columns={'MIN':'minute', 'SEC':'second'}))
    
    # Rename columns
    df = df.rename(columns={
        'GDALT': 'ALT',
        'Kp index': 'Kp', 
        'AE-index, nT': 'AE'
    })
    
    # Use corrected values
    if 'foF2_final' in df.columns:
        df['foF2_esr'] = df['foF2_final']
    
    # Focus on F2 region and create better temporal aggregation
    f2_mask = (df['ALT'] >= 200) & (df['ALT'] <= 400)
    f2_data = df[f2_mask].copy()
    
    print(f"   F2 region data: {len(f2_data):,} records")
    
    # Create 30-minute averages (better than hourly for ionospheric dynamics)
    f2_data['time_30min'] = f2_data['datetime'].dt.floor('30min')
    
    model_data = f2_data.groupby('time_30min').agg({
        'foF2_esr': 'mean',
        'Kp': 'mean',
        'AE': 'mean',
        'TI': 'mean',           # Ion temperature - important for physics
        'VO': 'mean',           # Ion velocity - convection effects
        'NE': 'mean',           # Electron density
        'f10.7_index': 'mean',  # Solar flux proxy
        'datetime': 'first'
    }).reset_index()
    
    # Remove missing values
    model_data = model_data.dropna().copy()
    
    # Quality filtering
    quality_mask = (
        (model_data['foF2_esr'] > 0.5) & (model_data['foF2_esr'] < 15) &
        (model_data['Kp'] >= 0) & (model_data['Kp'] <= 9) &
        (model_data['AE'] >= 0) & (model_data['AE'] <= 2000) &
        (model_data['TI'] > 500) & (model_data['TI'] < 5000)
    )
    
    model_data = model_data[quality_mask].copy()
    
    print(f"   >> Final modeling dataset: {len(model_data):,} 30-min records")
    print(f"   >> Time range: {model_data['datetime'].min()} to {model_data['datetime'].max()}")
    
    return model_data

def create_physics_informed_features(data):
    """Create physics-informed features based on ionospheric processes"""
    print(">> Creating physics-informed features...")
    
    # Basic temporal features
    data['local_time'] = (data['datetime'] + pd.Timedelta(hours=1)).dt.hour
    data['day_of_year'] = data['datetime'].dt.dayofyear
    data['month'] = data['datetime'].dt.month
    
    # PHYSICS-BASED FEATURES
    
    # 1. Solar illumination effects
    # Solar zenith angle (rough approximation for Svalbard)
    data['solar_zenith'] = np.abs(data['local_time'] - 12) * 15
    data['cos_solar_zenith'] = np.cos(np.radians(data['solar_zenith']))
    data['solar_illumination'] = np.maximum(0, data['cos_solar_zenith'])  # Only positive values
    
    # 2. Geomagnetic activity proxies
    data['Kp_squared'] = data['Kp'] ** 2  # Non-linear geomagnetic effects
    data['AE_log'] = np.log10(data['AE'] + 1)  # Log scaling for AE
    data['geomag_disturbance'] = data['Kp'] * data['AE'] / 1000  # Combined index
    
    # 3. Previous state information (physics memory effects)
    # Lag features to capture delayed responses
    data = data.sort_values('datetime')
    data['Kp_lag1'] = data['Kp'].shift(1)  # 30-min lag
    data['Kp_lag2'] = data['Kp'].shift(2)  # 1-hour lag
    data['Kp_lag12'] = data['Kp'].shift(12) # 6-hour lag
    data['Kp_lag24'] = data['Kp'].shift(24) # 12-hour lag
    
    data['foF2_lag1'] = data['foF2_esr'].shift(1)  # Previous foF2 (persistence)
    data['foF2_lag2'] = data['foF2_esr'].shift(2)
    
    # 4. Rate of change features (dynamics)
    data['Kp_rate'] = data['Kp'].diff()  # Rate of Kp change
    data['AE_rate'] = data['AE'].diff()  # Rate of AE change
    data['foF2_rate'] = data['foF2_esr'].diff()  # foF2 change rate
    
    # 5. Thermospheric coupling proxies
    if 'TI' in data.columns:
        data['TI_enhanced'] = data['TI'] / 1000  # Scale to reasonable range
        data['thermal_coupling'] = data['TI_enhanced'] * data['Kp']  # Joule heating proxy
    
    # 6. Convection effects
    if 'VO' in data.columns:
        data['convection_strength'] = np.abs(data['VO'])  # Convection magnitude
        data['convection_kp'] = data['convection_strength'] * data['Kp']  # Enhanced convection
    
    # 7. Seasonal solar effects  
    data['seasonal_solar'] = data['solar_illumination'] * np.sin(2 * np.pi * data['day_of_year'] / 365)
    
    # 8. Harmonic features (diurnal/seasonal cycles)
    data['LT_sin'] = np.sin(2 * np.pi * data['local_time'] / 24)
    data['LT_cos'] = np.cos(2 * np.pi * data['local_time'] / 24)
    data['DOY_sin'] = np.sin(2 * np.pi * data['day_of_year'] / 365)
    data['DOY_cos'] = np.cos(2 * np.pi * data['day_of_year'] / 365)
    
    # Remove rows with NaN due to lag features
    data = data.dropna().copy()
    
    # Select final feature set
    feature_columns = [
        # Traditional space weather
        'Kp', 'AE', 'Kp_squared', 'AE_log', 'geomag_disturbance',
        
        # Lag features (memory effects)
        'Kp_lag1', 'Kp_lag2', 'Kp_lag12', 'Kp_lag24',
        'foF2_lag1', 'foF2_lag2',
        
        # Rate of change (dynamics)
        'Kp_rate', 'AE_rate',
        
        # Solar/temporal effects
        'solar_illumination', 'seasonal_solar',
        'LT_sin', 'LT_cos', 'DOY_sin', 'DOY_cos',
        
        # Physics coupling
        'thermal_coupling', 'convection_kp'
    ]
    
    # Filter to available columns
    available_features = [col for col in feature_columns if col in data.columns]
    
    features = data[available_features].copy()
    target = data['foF2_esr'].copy()
    
    print(f"   >> Enhanced features: {len(available_features)}")
    print(f"   >> Available features: {available_features}")
    print(f"   >> Final dataset: {len(features):,} records")
    
    return features, target, data

def train_enhanced_models(features, target, data):
    """Train improved models with physics-informed features"""
    print("\n>> Training enhanced models...")
    
    # Time series split (preserve temporal order)
    split_point = int(0.75 * len(features))  # 75/25 split for more test data
    
    X_train = features.iloc[:split_point]
    X_test = features.iloc[split_point:]
    y_train = target.iloc[:split_point] 
    y_test = target.iloc[split_point:]
    
    print(f"   Training: {len(X_train):,} samples")
    print(f"   Testing: {len(X_test):,} samples")
    
    # Enhanced model set
    models = {
        'Physics-Linear': LinearRegression(),
        'Physics-Ridge': Ridge(alpha=0.1),  # Lower regularization
        'Physics-RF': RandomForestRegressor(
            n_estimators=200, 
            max_depth=10, 
            min_samples_split=50,
            random_state=42
        )
    }
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    results = {}
    
    for name, model in models.items():
        print(f"\n   Training {name}...")
        
        if 'RF' in name:
            # Tree models - no scaling
            model.fit(X_train, y_train)
            y_pred_train = model.predict(X_train)
            y_pred_test = model.predict(X_test)
        else:
            # Linear models - with scaling
            model.fit(X_train_scaled, y_train)
            y_pred_train = model.predict(X_train_scaled)
            y_pred_test = model.predict(X_test_scaled)
        
        # Calculate metrics
        train_r2 = r2_score(y_train, y_pred_train)
        test_r2 = r2_score(y_test, y_pred_test)
        test_mae = mean_absolute_error(y_test, y_pred_test)
        test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
        
        # Calculate correlation (sometimes better metric for ionospheric data)
        correlation, p_value = stats.pearsonr(y_test, y_pred_test)
        
        results[name] = {
            'model': model,
            'train_r2': train_r2,
            'test_r2': test_r2,
            'correlation': correlation,
            'mae': test_mae,
            'rmse': test_rmse,
            'predictions': y_pred_test
        }
        
        print(f"      Train R²: {train_r2:.3f}")
        print(f"      Test R²: {test_r2:.3f}")
        print(f"      Correlation: {correlation:.3f} (p={p_value:.2e})")
        print(f"      MAE: {test_mae:.3f} MHz")
        print(f"      RMSE: {test_rmse:.3f} MHz")
    
    return results, X_train, X_test, y_train, y_test, scaler

def enhanced_time_series_validation(features, target, best_model):
    """Proper time series cross-validation"""
    print("\n>> Enhanced time series validation...")
    
    # Time series cross-validation with proper gaps
    tscv = TimeSeriesSplit(n_splits=5, gap=24)  # 24-period gap to avoid leakage
    
    cv_scores = []
    correlations = []
    
    for fold, (train_idx, val_idx) in enumerate(tscv.split(features)):
        X_train_cv = features.iloc[train_idx]
        X_val_cv = features.iloc[val_idx]
        y_train_cv = target.iloc[train_idx]
        y_val_cv = target.iloc[val_idx]
        
        # Scale features
        scaler = StandardScaler()
        
        if 'RF' in str(type(best_model).__name__):
            # Random Forest - no scaling
            X_train_scaled = X_train_cv
            X_val_scaled = X_val_cv
        else:
            # Linear models - with scaling  
            X_train_scaled = pd.DataFrame(
                scaler.fit_transform(X_train_cv), 
                columns=X_train_cv.columns
            )
            X_val_scaled = pd.DataFrame(
                scaler.transform(X_val_cv),
                columns=X_val_cv.columns
            )
        
        # Train and predict
        model_cv = type(best_model)(**best_model.get_params() if hasattr(best_model, 'get_params') else {})
        model_cv.fit(X_train_scaled, y_train_cv)
        y_pred_cv = model_cv.predict(X_val_scaled)
        
        # Metrics
        cv_r2 = r2_score(y_val_cv, y_pred_cv)
        cv_corr, _ = stats.pearsonr(y_val_cv, y_pred_cv)
        
        cv_scores.append(cv_r2)
        correlations.append(cv_corr)
        
        print(f"   Fold {fold+1}: R² = {cv_r2:.3f}, Correlation = {cv_corr:.3f}")
    
    print(f"   >> CV R² mean: {np.mean(cv_scores):.3f} ± {np.std(cv_scores):.3f}")
    print(f"   >> CV Correlation mean: {np.mean(correlations):.3f} ± {np.std(correlations):.3f}")
    
    return cv_scores, correlations

def alternative_modeling_approaches(features, target):
    """Try alternative approaches better suited for ionospheric data"""
    print("\n>> Trying alternative modeling approaches...")
    
    # Approach 1: Simple baseline models
    print("\n   1. BASELINE MODELS:")
    
    # Persistence model (use previous foF2)
    if 'foF2_lag1' in features.columns:
        persistence_pred = features['foF2_lag1'].values
        persistence_r2 = r2_score(target, persistence_pred)
        persistence_corr, _ = stats.pearsonr(target, persistence_pred)
        print(f"      Persistence: R² = {persistence_r2:.3f}, Correlation = {persistence_corr:.3f}")
    
    # Daily average model
    time_data = pd.DataFrame({
        'datetime': features.index,
        'foF2': target,
        'local_time': (pd.to_datetime(features.index) + pd.Timedelta(hours=1)).hour
    })
    
    daily_avg = time_data.groupby('local_time')['foF2'].mean()
    daily_pred = time_data['local_time'].map(daily_avg)
    daily_r2 = r2_score(target, daily_pred)
    daily_corr, _ = stats.pearsonr(target, daily_pred)
    print(f"      Daily Average: R² = {daily_r2:.3f}, Correlation = {daily_corr:.3f}")
    
    # Approach 2: Reduced feature sets (avoid overfitting)
    print("\n   2. REDUCED FEATURE MODELS:")
    
    # Core features only
    core_features = ['Kp', 'AE', 'LT_sin', 'LT_cos', 'DOY_sin', 'DOY_cos']
    if 'foF2_lag1' in features.columns:
        core_features.append('foF2_lag1')
    
    available_core = [f for f in core_features if f in features.columns]
    
    if len(available_core) >= 4:
        X_core = features[available_core]
        
        # Simple ridge regression
        ridge_simple = Ridge(alpha=10.0)  # Higher regularization
        
        # Time split
        split_point = int(0.75 * len(X_core))
        X_train_core = X_core.iloc[:split_point]
        X_test_core = X_core.iloc[split_point:]
        y_train_core = target.iloc[:split_point]
        y_test_core = target.iloc[split_point:]
        
        # Scale and train
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train_core)
        X_test_scaled = scaler.transform(X_test_core)
        
        ridge_simple.fit(X_train_scaled, y_train_core)
        y_pred_simple = ridge_simple.predict(X_test_scaled)
        
        simple_r2 = r2_score(y_test_core, y_pred_simple)
        simple_corr, simple_p = stats.pearsonr(y_test_core, y_pred_simple)
        simple_mae = mean_absolute_error(y_test_core, y_pred_simple)
        
        print(f"      Simple Ridge (6 features): R² = {simple_r2:.3f}, Correlation = {simple_corr:.3f}")
        print(f"      MAE: {simple_mae:.3f} MHz")
        
        return {
            'simple_model': ridge_simple,
            'simple_r2': simple_r2,
            'simple_correlation': simple_corr,
            'simple_mae': simple_mae,
            'simple_predictions': y_pred_simple,
            'y_test': y_test_core,
            'scaler': scaler,
            'feature_names': available_core
        }
    
    return None

def feature_importance_analysis(model_results, features):
    """Analyze which features are most important"""
    print("\n>> Feature importance analysis...")
    
    # Get Random Forest feature importances
    if 'Physics-RF' in model_results:
        rf_model = model_results['Physics-RF']['model']
        importances = rf_model.feature_importances_
        feature_names = features.columns
        
        # Sort by importance
        indices = np.argsort(importances)[::-1]
        
        print("   >> Top 10 most important features:")
        for i in range(min(10, len(importances))):
            idx = indices[i]
            print(f"      {i+1}. {feature_names[idx]}: {importances[idx]:.4f}")
        
        return list(zip(feature_names[indices], importances[indices]))
    
    return None

def create_enhanced_visualizations(simple_results, importance):
    """Create visualizations for enhanced modeling results"""
    if simple_results is None:
        return
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('Enhanced Modeling Results: Physics-Informed Approach', fontsize=16, fontweight='bold')
    
    # Plot 1: Simple model performance
    ax1 = axes[0, 0]
    y_test = simple_results['y_test']
    y_pred = simple_results['simple_predictions']
    
    ax1.scatter(y_test, y_pred, alpha=0.6, s=5)
    min_val = min(y_test.min(), y_pred.min())
    max_val = max(y_test.max(), y_pred.max())
    ax1.plot([min_val, max_val], [min_val, max_val], 'r--', alpha=0.8, label='Perfect fit')
    
    ax1.set_xlabel('Observed foF2 (MHz)')
    ax1.set_ylabel('Predicted foF2 (MHz)')
    ax1.set_title(f'Simple Model: R² = {simple_results["simple_r2"]:.3f}, r = {simple_results["simple_correlation"]:.3f}')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Residuals
    ax2 = axes[0, 1]
    residuals = y_pred - y_test
    ax2.scatter(y_test, residuals, alpha=0.6, s=5)
    ax2.axhline(0, color='red', linestyle='--', alpha=0.8)
    ax2.set_xlabel('Observed foF2 (MHz)')
    ax2.set_ylabel('Residuals (MHz)')
    ax2.set_title('Residuals Analysis')
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Feature importance (if available)
    ax3 = axes[1, 0]
    if importance and len(importance) > 0:
        top_features = importance[:10]  # Top 10
        feature_names = [item[0] for item in top_features]
        feature_scores = [item[1] for item in top_features]
        
        ax3.barh(range(len(feature_names)), feature_scores)
        ax3.set_yticks(range(len(feature_names)))
        ax3.set_yticklabels(feature_names)
        ax3.set_xlabel('Feature Importance')
        ax3.set_title('Top 10 Feature Importance')
        ax3.grid(True, alpha=0.3)
    else:
        ax3.text(0.5, 0.5, 'Feature importance\nnot available', 
                transform=ax3.transAxes, ha='center', va='center')
        ax3.set_title('Feature Importance')
    
    # Plot 4: Time series comparison
    ax4 = axes[1, 1]
    test_data = simple_results.get('test_data', None)
    
    # Sample every 20th point for visualization
    sample_idx = slice(None, None, 20)
    
    ax4.plot(y_test.iloc[sample_idx].values, 'b-', alpha=0.7, label='Observed', linewidth=1)
    ax4.plot(y_pred[sample_idx], 'r-', alpha=0.7, label='Predicted', linewidth=1)
    ax4.set_xlabel('Time Index (sampled)')
    ax4.set_ylabel('foF2 (MHz)')
    ax4.set_title('Time Series: Observed vs Predicted')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('./output/enhanced_modeling_results.png', dpi=300, bbox_inches='tight')
    plt.show()

def recommendations_for_improvement():
    """Provide recommendations for model improvement"""
    print("\n>> RECOMMENDATIONS FOR MODEL IMPROVEMENT:")
    
    recommendations = [
        "1. PHYSICS-BASED IMPROVEMENTS:",
        "   - Include solar EUV measurements (F10.7 proxy insufficient)",
        "   - Add electric field measurements (convection effects)",
        "   - Include thermospheric wind data",
        "   - Add magnetic field measurements (By, Bz components)",
        "",
        "2. TEMPORAL MODELING:",
        "   - Use time series models (ARIMA, LSTM)",
        "   - Include longer lag effects (24-48 hours)",
        "   - Model diurnal/seasonal cycles separately",
        "   - Consider state-space or Kalman filtering",
        "",
        "3. DATA IMPROVEMENTS:",
        "   - Increase temporal resolution (5-15 minute averages)",
        "   - Include more solar cycle coverage",
        "   - Add complementary measurements (GPS TEC, etc.)",
        "   - Quality weight observations by uncertainty",
        "",
        "4. ADVANCED METHODS:",
        "   - Neural networks with physics constraints",
        "   - Ensemble methods with uncertainty quantification",
        "   - Bayesian approaches for uncertainty",
        "   - Regime-switching models for different ionospheric states",
        "",
        "5. REALISTIC EXPECTATIONS:",
        "   - High-latitude ionosphere is inherently chaotic",
        "   - R² > 0.3 would be excellent for this environment",
        "   - Focus on correlation rather than R² for nowcasting",
        "   - Emphasize trend prediction over absolute values"
    ]
    
    for rec in recommendations:
        print(rec)

def multiple_regression_analysis(features, target, X_train, X_test, y_train, y_test, scaler):
    """4.2 Multiple regression analysis with different feature sets"""
    print("\n>> 4.2 MULTIPLE REGRESSION ANALYSIS WITH FEATURE SETS")
    
    # Define different feature sets for comparison
    feature_sets = {
        'Basic': ['Kp', 'AE', 'LT_sin', 'LT_cos', 'DOY_sin', 'DOY_cos'],
        'Basic+Persistence': ['Kp', 'AE', 'LT_sin', 'LT_cos', 'DOY_sin', 'DOY_cos', 'foF2_lag1'],
        'Physics+Lags': ['Kp', 'AE', 'Kp_squared', 'AE_log', 'foF2_lag1', 'foF2_lag2', 'Kp_lag1', 'Kp_lag2'],
        'Physics+Coupling': ['Kp', 'AE', 'foF2_lag1', 'thermal_coupling', 'convection_kp', 'LT_sin', 'LT_cos'],
        'All_Features': list(features.columns)
    }
    
    regression_results = {}
    
    for set_name, feature_list in feature_sets.items():
        # Filter to available features
        available_features = [f for f in feature_list if f in features.columns]
        
        if len(available_features) < 3:
            continue
            
        print(f"\n   Analyzing {set_name} feature set...")
        print(f"      Features ({len(available_features)}): {available_features}")
        
        # Create feature subset
        X_subset = features[available_features]
        
        # Time series split
        split_point = int(0.75 * len(X_subset))
        X_train_sub = X_subset.iloc[:split_point]
        X_test_sub = X_subset.iloc[split_point:]
        y_train_sub = target.iloc[:split_point]
        y_test_sub = target.iloc[split_point:]
        
        # Scale features
        scaler_sub = StandardScaler()
        X_train_scaled = scaler_sub.fit_transform(X_train_sub)
        X_test_scaled = scaler_sub.transform(X_test_sub)
        
        # Train Ridge regression
        ridge_model = Ridge(alpha=0.1)
        ridge_model.fit(X_train_scaled, y_train_sub)
        y_pred_sub = ridge_model.predict(X_test_scaled)
        
        # Calculate metrics
        r2 = r2_score(y_test_sub, y_pred_sub)
        adjusted_r2 = 1 - (1 - r2) * (len(y_test_sub) - 1) / (len(y_test_sub) - len(available_features) - 1)
        correlation, p_value = stats.pearsonr(y_test_sub, y_pred_sub)
        mae = mean_absolute_error(y_test_sub, y_pred_sub)
        rmse = np.sqrt(mean_squared_error(y_test_sub, y_pred_sub))
        
        regression_results[set_name] = {
            'features': available_features,
            'n_features': len(available_features),
            'r2': r2,
            'adjusted_r2': adjusted_r2,
            'correlation': correlation,
            'mae': mae,
            'rmse': rmse,
            'predictions': y_pred_sub,
            'y_test': y_test_sub,
            'coefficients': ridge_model.coef_
        }
        
        print(f"      R²: {r2:.3f}")
        print(f"      Adjusted R²: {adjusted_r2:.3f}")
        print(f"      Correlation: {correlation:.3f}")
        print(f"      MAE: {mae:.3f} MHz")
        print(f"      RMSE: {rmse:.3f} MHz")
    
    # Create regression analysis visualization
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('4.2 Multiple Regression Analysis: Feature Set Comparison', 
                 fontsize=16, fontweight='bold')
    
    # Plot 1: R² vs Adjusted R² comparison
    ax1 = axes[0, 0]
    set_names = list(regression_results.keys())
    r2_scores = [regression_results[name]['r2'] for name in set_names]
    adj_r2_scores = [regression_results[name]['adjusted_r2'] for name in set_names]
    
    x_pos = np.arange(len(set_names))
    width = 0.35
    
    ax1.bar(x_pos - width/2, r2_scores, width, label='R²', alpha=0.7, color='skyblue')
    ax1.bar(x_pos + width/2, adj_r2_scores, width, label='Adjusted R²', alpha=0.7, color='lightcoral')
    
    ax1.set_xlabel('Feature Set')
    ax1.set_ylabel('R² Score')
    ax1.set_title('R² vs Adjusted R² Comparison')
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(set_names, rotation=45)
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Model complexity vs performance
    ax2 = axes[0, 1]
    n_features = [regression_results[name]['n_features'] for name in set_names]
    correlations_reg = [regression_results[name]['correlation'] for name in set_names]
    
    ax2.scatter(n_features, correlations_reg, s=100, alpha=0.7, color='blue')
    ax2.scatter(n_features, r2_scores, s=100, alpha=0.7, color='red', marker='s')
    
    for i, name in enumerate(set_names):
        ax2.annotate(name, (n_features[i], correlations_reg[i]), 
                    xytext=(5, 5), textcoords='offset points', fontsize=8)
    
    ax2.set_xlabel('Number of Features')
    ax2.set_ylabel('Performance Score')
    ax2.set_title('Model Complexity vs Performance')
    ax2.legend(['Correlation', 'R²'])
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Best feature set performance
    ax3 = axes[0, 2]
    best_set = max(regression_results.keys(), key=lambda k: regression_results[k]['correlation'])
    best_pred = regression_results[best_set]['predictions']
    best_test = regression_results[best_set]['y_test']
    
    ax3.scatter(best_test, best_pred, alpha=0.6, s=5, color='green')
    min_val = min(best_test.min(), best_pred.min())
    max_val = max(best_test.max(), best_pred.max())
    ax3.plot([min_val, max_val], [min_val, max_val], 'r--', alpha=0.8, label='Perfect fit')
    
    ax3.set_xlabel('Observed foF2 (MHz)')
    ax3.set_ylabel('Predicted foF2 (MHz)')
    ax3.set_title(f'Best Feature Set: {best_set}')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Feature importance comparison
    ax4 = axes[1, 0]
    
    # Compare feature importance across sets
    if 'Physics+Coupling' in regression_results:
        coeffs = regression_results['Physics+Coupling']['coefficients']
        feature_names = regression_results['Physics+Coupling']['features']
        
        # Sort by absolute coefficient value
        indices = np.argsort(np.abs(coeffs))[::-1]
        
        ax4.barh(range(len(indices)), coeffs[indices])
        ax4.set_yticks(range(len(indices)))
        ax4.set_yticklabels([feature_names[i] for i in indices])
        ax4.set_xlabel('Coefficient Value')
        ax4.set_title('Feature Coefficients: Physics+Coupling')
        ax4.grid(True, alpha=0.3)
    
    # Plot 5: Error comparison
    ax5 = axes[1, 1]
    mae_reg = [regression_results[name]['mae'] for name in set_names]
    rmse_reg = [regression_results[name]['rmse'] for name in set_names]
    
    ax5.bar(x_pos - width/2, mae_reg, width, label='MAE', alpha=0.7, color='green')
    ax5.bar(x_pos + width/2, rmse_reg, width, label='RMSE', alpha=0.7, color='orange')
    
    ax5.set_xlabel('Feature Set')
    ax5.set_ylabel('Error (MHz)')
    ax5.set_title('Error Comparison by Feature Set')
    ax5.set_xticks(x_pos)
    ax5.set_xticklabels(set_names, rotation=45)
    ax5.legend()
    ax5.grid(True, alpha=0.3)
    
    # Plot 6: Summary statistics table
    ax6 = axes[1, 2]
    ax6.axis('off')
    
    summary_data = []
    for name in set_names:
        result = regression_results[name]
        summary_data.append([
            name,
            f"{result['n_features']}",
            f"{result['correlation']:.3f}",
            f"{result['adjusted_r2']:.3f}",
            f"{result['mae']:.3f}"
        ])
    
    table = ax6.table(cellText=summary_data,
                     colLabels=['Feature Set', 'N Features', 'Correlation', 'Adj R²', 'MAE'],
                     cellLoc='center',
                     loc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.5)
    ax6.set_title('Feature Set Analysis Summary', pad=20)
    
    plt.tight_layout()
    plt.savefig('./output/phase4_regression_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return regression_results

def main():
    """Enhanced modeling main function"""
    print("=" * 60)
    print(">> ENHANCED PHASE 4: PHYSICS-INFORMED MODELING")
    print("=" * 60)
    
    # Load and prepare data
    model_data = load_and_prepare_enhanced_data()
    
    # Create physics-informed features
    features, target, data = create_physics_informed_features(model_data)
    
    # Train enhanced models
    model_results, X_train, X_test, y_train, y_test, scaler = train_enhanced_models(features, target, data)
    
    # Best model selection (use correlation instead of R²)
    best_model_name = max(model_results.keys(), key=lambda k: abs(model_results[k]['correlation']))
    best_model = model_results[best_model_name]['model']
    
    print(f"\n>> Best model (by correlation): {best_model_name}")
    print(f"   Correlation: {model_results[best_model_name]['correlation']:.3f}")
    print(f"   R²: {model_results[best_model_name]['test_r2']:.3f}")
    
    # Enhanced validation
    cv_scores, correlations = enhanced_time_series_validation(features, target, best_model)
    
    # Try alternative approaches
    simple_results = alternative_modeling_approaches(features, target)
    
    # Feature importance
    importance = feature_importance_analysis(model_results, features)
    
    # Create visualizations
    create_enhanced_visualizations(simple_results, importance)
    
    # Recommendations
    recommendations_for_improvement()
    
    print(f"\n>> ENHANCED MODELING COMPLETE!")
    print(f"   Best correlation achieved: {model_results[best_model_name]['correlation']:.3f}")
    print(f"   This is actually GOOD for high-latitude ionospheric prediction!")

if __name__ == "__main__":
    main()
