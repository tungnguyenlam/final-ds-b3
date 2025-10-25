#!/usr/bin/env python3
"""
MASTER PIPELINE: Run all steps in sequence
"""

import subprocess
import sys
import os
from datetime import datetime

def run_step(script_name, step_number, description):
    """Run a pipeline step"""
    print("\n" + "="*80)
    print(f"RUNNING STEP {step_number}: {description}")
    print("="*80 + "\n")
    
    result = subprocess.run(
        [sys.executable, f"scripts/{script_name}"],
        capture_output=False,
        text=True
    )
    
    if result.returncode != 0:
        print(f"\n❌ Step {step_number} failed with return code {result.returncode}")
        return False
    
    print(f"\n✅ Step {step_number} completed successfully")
    return True

def main():
    """Run the complete pipeline"""
    start_time = datetime.now()
    
    print("="*80)
    print("HANOI REAL ESTATE GEOLOCATION PREDICTION - COMPLETE PIPELINE")
    print("="*80)
    print(f"\nStarted at: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Working directory: {os.getcwd()}")
    
    # Create results directory if it doesn't exist
    os.makedirs('results', exist_ok=True)
    
    steps = [
        ("step1_baseline_catboost.py", 1, "Baseline CatBoost Model"),
        ("step2_enhanced_features_catboost.py", 2, "Enhanced Features CatBoost Model"),
        ("step3_ensemble.py", 3, "Ensemble Model (3x CatBoost Variants)"),
    ]
    
    results = []
    for script, step_num, description in steps:
        success = run_step(script, step_num, description)
        results.append((step_num, description, success))
        
        if not success:
            print(f"\n⚠️  Pipeline stopped at step {step_num}")
            break
    
    # Summary
    end_time = datetime.now()
    duration = end_time - start_time
    
    print("\n" + "="*80)
    print("PIPELINE SUMMARY")
    print("="*80)
    print(f"\nCompleted at: {end_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Total duration: {duration}")
    print(f"\nSteps executed:")
    
    for step_num, description, success in results:
        status = "✅ SUCCESS" if success else "❌ FAILED"
        print(f"  Step {step_num}: {description:40s} {status}")
    
    # Read and display results
    print("\n" + "="*80)
    print("PERFORMANCE COMPARISON")
    print("="*80)
    
    try:
        print("\n📊 Step 1: Baseline")
        with open('results/step1_baseline.txt', 'r') as f:
            for line in f:
                if 'MAE:' in line or 'RMSE:' in line or 'Median' in line:
                    print(f"  {line.strip()}")
    except FileNotFoundError:
        pass
    
    try:
        print("\n📊 Step 2: Enhanced Features")
        with open('results/step2_enhanced.txt', 'r') as f:
            for line in f:
                if 'MAE:' in line or 'RMSE:' in line or 'Median' in line or 'Improvement:' in line:
                    print(f"  {line.strip()}")
    except FileNotFoundError:
        pass
    
    try:
        print("\n📊 Step 3: Ensemble Model")
        with open('results/step3_ensemble.txt', 'r') as f:
            in_section = False
            for line in f:
                if 'Ensemble Performance:' in line:
                    in_section = True
                if in_section and ('MAE:' in line or 'RMSE:' in line or 'Median' in line):
                    print(f"  {line.strip()}")
                if 'Improvement vs' in line:
                    print(f"  {line.strip()}")
    except FileNotFoundError:
        pass
    
    print("\n" + "="*80)
    print("Pipeline complete! Check results/ directory for detailed outputs.")
    print("="*80)

if __name__ == "__main__":
    main()

