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
    
    # Check for optional arguments
    run_all = '--all' in sys.argv
    run_phase3 = '--phase3' in sys.argv
    
    # Core steps (always run if no args, or with --all)
    core_steps = [
        ("step1_baseline_catboost.py", 1, "Baseline CatBoost Model"),
        ("step2_enhanced_features_catboost.py", 2, "Enhanced Features CatBoost Model"),
        ("step3_ensemble.py", 3, "Ensemble Model (3x CatBoost Variants)"),
    ]
    
    # Phase 3 steps (advanced improvements)
    phase3_steps = [
        ("step4_hyperparameter_tuning.py", 4, "Hyperparameter Optimization"),
        ("step5_stacking.py", 5, "Stacking Meta-Model"),
        ("step7_hierarchical.py", 7, "Hierarchical Prediction"),
        ("step8_pseudo_labeling.py", 8, "Pseudo-Labeling"),
    ]
    
    # Decide which steps to run
    if run_all or run_phase3:
        steps = core_steps + phase3_steps
    else:
        steps = core_steps
    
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
    
    # Parse all available results
    results_summary = {}
    result_files = {
        1: 'results/step1_baseline.txt',
        2: 'results/step2_enhanced.txt',
        3: 'results/step3_ensemble.txt',
        4: 'results/step4_optimized.txt',
        5: 'results/step5_stacking.txt',
        7: 'results/step7_hierarchical.txt',
        8: 'results/step8_pseudo_labeling.txt',
    }
    
    for step_num, filepath in result_files.items():
        try:
            with open(filepath, 'r') as f:
                content = f.read()
                # Extract MAE
                for line in content.split('\n'):
                    if 'MAE (Mean Absolute Error):' in line:
                        mae = line.split(':')[1].strip().split()[0]
                        results_summary[step_num] = mae
                        break
        except FileNotFoundError:
            pass
    
    # Display formatted results
    if results_summary:
        print("\n| Step | Description | MAE | Status |")
        print("|------|-------------|-----|--------|")
        step_names = {
            1: "Baseline",
            2: "Enhanced Features",
            3: "Ensemble (3x CatBoost)",
            4: "Hyperparameter Optimization",
            5: "Stacking Meta-Model",
            7: "Hierarchical Prediction",
            8: "Pseudo-Labeling"
        }
        
        for step_num in sorted(results_summary.keys()):
            mae = results_summary[step_num]
            name = step_names.get(step_num, f"Step {step_num}")
            status = "✅ Complete"
            print(f"| {step_num:4d} | {name:27s} | {mae:7s} | {status} |")
        
        # Find best result
        best_step = min(results_summary.keys(), key=lambda k: float(results_summary[k].replace('km', '')))
        best_mae = results_summary[best_step]
        baseline_mae = results_summary.get(1, results_summary[min(results_summary.keys())])
        
        print(f"\n🏆 BEST MODEL: Step {best_step} ({step_names[best_step]}) with {best_mae}")
        
        try:
            improvement = (float(baseline_mae.replace('km', '')) - float(best_mae.replace('km', ''))) / float(baseline_mae.replace('km', '')) * 100
            print(f"📈 Total Improvement: {improvement:.1f}% from baseline")
        except:
            pass
    
    print("\n" + "="*80)
    print("Pipeline complete! Check results/ directory for detailed outputs.")
    print(f"Usage: python run_pipeline.py [--all | --phase3]")
    print("="*80)

if __name__ == "__main__":
    main()

