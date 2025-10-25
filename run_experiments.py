#!/usr/bin/env python3
"""
MASTER EXPERIMENTS PIPELINE: Run exploration experiments
"""

import subprocess
import sys
import os
from datetime import datetime
import argparse

def run_experiment(script_name, exp_number, description):
    """Run an experiment script"""
    print("\n" + "="*80)
    print(f"RUNNING EXPERIMENT {exp_number}: {description}")
    print("="*80 + "\n")
    
    result = subprocess.run(
        [sys.executable, f"scripts/{script_name}"],
        capture_output=False,
        text=True
    )
    
    if result.returncode != 0:
        print(f"\n❌ Experiment {exp_number} failed with return code {result.returncode}")
        return False
    
    print(f"\n✅ Experiment {exp_number} completed successfully")
    return True

def main():
    """Run the complete experiments pipeline"""
    parser = argparse.ArgumentParser(description='Run exploration experiments')
    parser.add_argument('--all', action='store_true', help='Run all experiments')
    parser.add_argument('--exp', nargs='+', type=int, help='Run specific experiments (e.g., --exp 1 2 3)')
    args = parser.parse_args()
    
    start_time = datetime.now()
    
    print("="*80)
    print("HANOI REAL ESTATE GEOLOCATION - EXPLORATION EXPERIMENTS")
    print("="*80)
    print(f"\nStarted at: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Working directory: {os.getcwd()}")
    
    # Create analysis directories
    os.makedirs('analysis/feature_importance', exist_ok=True)
    os.makedirs('analysis/error_analysis', exist_ok=True)
    os.makedirs('analysis/explainability', exist_ok=True)
    os.makedirs('results', exist_ok=True)
    
    # Define experiments
    all_experiments = [
        ("exp1_feature_importance.py", 1, "Feature Importance Analysis"),
        ("exp2_error_analysis.py", 2, "Error Analysis"),
        ("exp3_external_data.py", 3, "External Data Integration"),
        ("exp4_gnn_fixed.py", 4, "Fixed GNN"),
        ("exp5_pseudo_labeling_relaxed.py", 5, "Relaxed Pseudo-Labeling"),
        ("exp6_explainability.py", 6, "Explainability Visualizations"),
    ]
    
    # Determine which experiments to run
    if args.exp:
        experiments = [(s, n, d) for s, n, d in all_experiments if n in args.exp]
        print(f"\nRunning experiments: {args.exp}")
    elif args.all:
        experiments = all_experiments
        print(f"\nRunning all {len(experiments)} experiments")
    else:
        print("\nNo experiments specified. Use --all or --exp N [N...]")
        print("\nAvailable experiments:")
        for script, num, desc in all_experiments:
            print(f"  {num}. {desc}")
        print("\nExamples:")
        print("  python run_experiments.py --all         # Run all experiments")
        print("  python run_experiments.py --exp 1 2 3   # Run experiments 1, 2, and 3")
        return
    
    results = []
    for script, exp_num, description in experiments:
        success = run_experiment(script, exp_num, description)
        results.append((exp_num, description, success))
        
        if not success:
            print(f"\n⚠️  Pipeline stopped at experiment {exp_num}")
            break
    
    # Summary
    end_time = datetime.now()
    duration = end_time - start_time
    
    print("\n" + "="*80)
    print("EXPERIMENTS SUMMARY")
    print("="*80)
    print(f"\nCompleted at: {end_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Total duration: {duration}")
    print(f"\nExperiments executed:")
    
    for exp_num, description, success in results:
        status = "✅ SUCCESS" if success else "❌ FAILED"
        print(f"  Exp {exp_num}: {description:40s} {status}")
    
    # Read and display key results
    print("\n" + "="*80)
    print("KEY RESULTS")
    print("="*80)
    
    result_files = {
        1: ('analysis/feature_importance/summary.txt', 'TOP 5 MOST IMPORTANT FEATURES'),
        2: ('analysis/error_analysis/summary.txt', 'ERROR BY WARD'),
        3: ('results/exp3_external_data.txt', 'PERFORMANCE COMPARISON'),
        4: ('results/exp4_gnn_fixed.txt', 'PERFORMANCE'),
        5: ('results/exp5_pseudo_labeling_relaxed.txt', 'Pseudo-Labeled Added'),
        6: ('analysis/explainability/summary.txt', 'KEY INSIGHTS'),
    }
    
    for exp_num, (filepath, section) in result_files.items():
        if any(r[0] == exp_num and r[2] for r in results):
            try:
                print(f"\n📊 Experiment {exp_num}:")
                with open(filepath, 'r') as f:
                    content = f.read()
                    in_section = False
                    line_count = 0
                    for line in content.split('\n'):
                        if section in line:
                            in_section = True
                        if in_section:
                            print(f"  {line}")
                            line_count += 1
                            if line_count > 8:  # Show first 8 lines of section
                                break
            except FileNotFoundError:
                print(f"  (Results file not found)")
    
    print("\n" + "="*80)
    print("Experiments complete! Check analysis/ and results/ directories.")
    print("="*80)

if __name__ == "__main__":
    main()

