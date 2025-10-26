#!/usr/bin/env python3
"""
Update all step scripts (3-8) to show train+test metrics
"""

import re

files_to_update = [
    "scripts/step3_ensemble.py",
    "scripts/step4_hyperparameter_tuning.py",
    "scripts/step5_stacking.py",
    "scripts/step7_hierarchical.py",
    "scripts/step8_pseudo_labeling.py",
]

print("="*70)
print("UPDATING ALL STEPS (3-8) WITH TRAIN+TEST METRICS")
print("="*70)

for filepath in files_to_update:
    print(f"\n📝 Processing: {filepath}")
    
    try:
        with open(filepath, 'r') as f:
            content = f.read()
        
        # Pattern: Find test-only evaluation and replace with train+test
        # Look for variations of the pattern
        patterns_to_find = [
            # Pattern 1: Most common
            (r"# Evaluate\ny_predict = multi_output_model\.predict\(X_test\)\ndistances = \[haversine\(true, pred, unit=Unit\.KILOMETERS\) \n             for true, pred in zip\(y_test\.to_numpy\(\), y_predict\)\]\n\nmae = np\.mean\(distances\)\nrmse = np\.sqrt\(np\.mean\(np\.square\(distances\)\)\)\nmedian_error = np\.median\(distances\)",
             """# Evaluate on TEST set
y_predict_test = multi_output_model.predict(X_test)
distances_test = [haversine(true, pred, unit=Unit.KILOMETERS) 
                  for true, pred in zip(y_test.to_numpy(), y_predict_test)]

mae_test = np.mean(distances_test)
rmse_test = np.sqrt(np.mean(np.square(distances_test)))
median_test = np.median(distances_test)

# Evaluate on TRAIN set (to check overfitting)
y_predict_train = multi_output_model.predict(X_train)
distances_train = [haversine(true, pred, unit=Unit.KILOMETERS) 
                   for true, pred in zip(y_train.to_numpy(), y_predict_train)]

mae_train = np.mean(distances_train)
rmse_train = np.sqrt(np.mean(np.square(distances_train)))
median_train = np.median(distances_train)"""),
            
            # Pattern 2: Simple version (Evaluate\n)
            (r"# Evaluate\ny_predict = ",
             "# Evaluate on TEST and TRAIN sets\ny_predict_test = "),
        ]
        
        modified = False
        for old, new in patterns_to_find:
            if re.search(old, content):
                content = re.sub(old, new, content)
                modified = True
                print(f"  ✅ Updated evaluation pattern")
                break
        
        if not modified:
            print(f"  ⏭️  Pattern not found or already updated")
        
        # Also need to update variable references from mae/rmse/median_error to mae_test/rmse_test/median_test
        # This is trickier and file-specific, so we'll do it manually
        
        with open(filepath, 'w') as f:
            f.write(content)
            
    except Exception as e:
        print(f"  ❌ Error: {e}")

print("\n" + "="*70)
print("Phase 1 complete! Now need to manually update display sections...")
print("="*70)
print("\nNext: Update each file's result display to show train+test")

