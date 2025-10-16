#!/usr/bin/env python3
"""
Simple CLI for Health Record Optimizer
Usage: python run_analysis.py --file patient_data.csv
"""

import argparse
import pandas as pd
from health_optimizer import HealthRecordOptimizer
import sys

def main():
    parser = argparse.ArgumentParser(description='Health Record Optimization Tool')
    parser.add_argument('--file', '-f', required=True, help='Input CSV file with patient data')
    parser.add_argument('--output', '-o', default='optimized_data.csv', help='Output CSV file')
    parser.add_argument('--no-viz', action='store_true', help='Skip visualization generation')
    
    args = parser.parse_args()
    
    print("🏥 Health Record Optimizer")
    print("=" * 40)
    
    try:
        # Initialize optimizer
        optimizer = HealthRecordOptimizer()
        
        # Load data
        print(f"📂 Loading data from {args.file}...")
        optimizer.patient_data = pd.read_csv(args.file)
        
        # Run analysis
        print("🔍 Validating data...")
        optimizer.validate_data_quality()
        
        print("🧹 Cleaning data...")
        optimizer.clean_data()
        
        print("📊 Generating insights...")
        optimizer.generate_medical_insights()
        
        if not args.no_viz:
            print("📈 Creating visualizations...")
            optimizer.create_visualizations()
        
        # Save results
        optimizer.patient_data.to_csv(args.output, index=False)
        print(f"💾 Results saved to {args.output}")
        
        print("✅ Analysis completed successfully!")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()