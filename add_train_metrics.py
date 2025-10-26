#!/usr/bin/env python3
"""
Add train metrics to all step scripts for overfitting detection
"""

import re

files_to_update = [
    "scripts/step2_enhanced_features_catboost.py",
    "scripts/step3_ensemble.py",
]

print("="*70)
print("ADDING TRAIN+TEST METRICS TO ALL SCRIPTS")
print("="*70)

for filepath in files_to_update:
    print(f"\n📝 Processing: {filepath}")
    
    try:
        with open(filepath, 'r') as f:
            content = f.read()
        
        # Pattern 1: Find evaluation section (after model.fit)
        # Look for lines like: y_predict = model.predict(X_test)
        
        # Replace single test evaluation with train+test
        old_pattern = r"# Evaluate\ny_predict = multi_output_model\.predict\(X_test\)\ndistances = \[haversine\(true, pred, unit=Unit\.KILOMETERS\) \n             for true, pred in zip\(y_test\.to_numpy\(\), y_predict\)\]\n\nmae = np\.mean\(distances\)\nrmse = np\.sqrt\(np\.mean\(np\.square\(distances\)\)\)\nmedian_error = np\.median\(distances\)"
        
        new_pattern = """# Evaluate on TEST set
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
median_train = np.median(distances_train)"""
        
        if old_pattern in content:
            content = content.replace(old_pattern, new_pattern)
            print(f"  ✅ Updated evaluation code")
        else:
            print(f"  ⏭️  Pattern not found (might be different)")
        
        # Update result display
        # This is trickier as each file has slightly different format
        # For now, just save and we'll manually update display
        
        with open(filepath, 'w') as f:
            f.write(content)
            
    except Exception as e:
        print(f"  ❌ Error: {e}")

print("\n" + "="*70)
print("Files updated! Now manually updating display sections...")
print("="*70)

