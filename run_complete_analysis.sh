#!/bin/bash
# Complete Analysis Pipeline for Ionospheric ESR Study
# Run all analysis phases sequentially

echo "============================================================"
echo "IONOSPHERIC ESR ANALYSIS PIPELINE (2007-2008)"
echo "============================================================"

# Create output directory
mkdir -p output

echo ""
echo ">> PHASE 1: BASELINE CHARACTERIZATION"
echo "Expected runtime: ~15 minutes"
python analysis/phase1_baseline_characterization.py

echo ""
echo ">> PHASE 2: GEOMAGNETIC RESPONSE ANALYSIS"  
echo "Expected runtime: ~20 minutes"
python analysis/phase2_geomagnetic_response_analysis.py

echo ""
echo ">> PHASE 3: MULTI-INSTRUMENT VALIDATION"
echo "Expected runtime: ~25 minutes"
python analysis/phase3_multi_instrument_validation.py

echo ""
echo ">> PHASE 4: PREDICTIVE MODEL DEVELOPMENT"
echo "Expected runtime: ~30 minutes"
python analysis/phase4_predictive_model_development.py

echo ""
echo "============================================================"
echo "COMPLETE ANALYSIS PIPELINE FINISHED!"
echo "============================================================"
echo ""
echo "Generated output files:"
echo "  - output/phase1_*.png (Baseline characterization plots)"
echo "  - output/phase2_*.png (Geomagnetic response plots)"
echo "  - output/phase3_*.png (Multi-instrument validation plots)"
echo "  - output/phase4_*.png (Predictive modeling plots)"
echo ""
echo "Total processing time: ~90 minutes"
echo "Memory usage: Peak ~8GB RAM"
echo ""
echo "Next steps:"
echo "  1. Review generated plots in output/ directory"
echo "  2. Check analysis logs for any warnings"
echo "  3. Proceed with manuscript writing using results"
echo ""
echo "🎉 Analysis complete! Ready for Paper 1 manuscript!"
