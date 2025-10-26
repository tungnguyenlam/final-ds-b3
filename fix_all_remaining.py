#!/usr/bin/env python3
"""
Fix data leakage in ALL remaining files
"""

import os

files = [
    "scripts/step3_ensemble.py",
    "scripts/step4_hyperparameter_tuning.py",
    "scripts/step5_stacking.py",
    "scripts/step8_pseudo_labeling.py",
    "scripts/exp5_pseudo_labeling_relaxed.py",
]

OLD = """def add_ward_target_encoding(train_df, test_df):
    ward_stats = train_df.groupby('ward').agg({
        'latitude': ['mean', 'std', 'count'],
        'longitude': ['mean', 'std']
    })
    ward_stats.columns = ['ward_mean_lat', 'ward_std_lat', 'ward_sample_count',
                          'ward_mean_lon', 'ward_std_lon']
    ward_stats.reset_index(inplace=True)
    
    train_df = train_df.merge(ward_stats, on='ward', how='left')
    test_df = test_df.merge(ward_stats, on='ward', how='left')
    
    for df in [train_df, test_df]:
        df['ward_mean_lat'].fillna(train_df['latitude'].mean(), inplace=True)
        df['ward_mean_lon'].fillna(train_df['longitude'].mean(), inplace=True)
        df['ward_std_lat'].fillna(0.01, inplace=True)
        df['ward_std_lon'].fillna(0.01, inplace=True)
        df['ward_sample_count'].fillna(1, inplace=True)
    
    return train_df, test_df"""

NEW = """def add_ward_target_encoding(train_df, test_df):
    \"\"\"Ward encoding with NON-TARGET features only (fix for data leakage)\"\"\"
    # Use NON-TARGET features: price, area, amenity counts
    ward_stats = train_df.groupby('ward').agg({
        'price_per_m2': ['mean', 'std'],
        'area': ['mean', 'std'],
        'amenity_500': ['sum']  # Total amenities in this ward
    })
    ward_stats.columns = ['ward_mean_price', 'ward_std_price',
                          'ward_mean_area', 'ward_std_area', 
                          'ward_amenity_count']
    ward_stats.reset_index(inplace=True)
    
    # Add sample count
    ward_counts = train_df.groupby('ward').size().reset_index(name='ward_sample_count')
    ward_stats = ward_stats.merge(ward_counts, on='ward', how='left')
    
    train_df = train_df.merge(ward_stats, on='ward', how='left')
    test_df = test_df.merge(ward_stats, on='ward', how='left')
    
    # Fill missing with global stats
    for df in [train_df, test_df]:
        df['ward_mean_price'].fillna(train_df['price_per_m2'].mean(), inplace=True)
        df['ward_std_price'].fillna(train_df['price_per_m2'].std(), inplace=True)
        df['ward_mean_area'].fillna(train_df['area'].mean(), inplace=True)
        df['ward_std_area'].fillna(train_df['area'].std(), inplace=True)
        df['ward_amenity_count'].fillna(0, inplace=True)
        df['ward_sample_count'].fillna(1, inplace=True)
    
    return train_df, test_df"""

print("="*70)
print("FIXING DATA LEAKAGE IN ALL REMAINING FILES")
print("="*70)

fixed = []
skipped = []
errors = []

for filepath in files:
    if not os.path.exists(filepath):
        skipped.append(f"{filepath} (not found)")
        continue
    
    try:
        with open(filepath, 'r') as f:
            content = f.read()
        
        if OLD in content:
            new_content = content.replace(OLD, NEW)
            with open(filepath, 'w') as f:
                f.write(new_content)
            fixed.append(filepath)
            print(f"✅ FIXED: {filepath}")
        else:
            skipped.append(f"{filepath} (pattern not found or already fixed)")
            print(f"⏭️  SKIPPED: {filepath}")
    except Exception as e:
        errors.append(f"{filepath}: {e}")
        print(f"❌ ERROR: {filepath} - {e}")

print("\n" + "="*70)
print("SUMMARY")
print("="*70)
print(f"Fixed: {len(fixed)}")
print(f"Skipped: {len(skipped)}")
print(f"Errors: {len(errors)}")

if fixed:
    print(f"\n✅ Successfully fixed {len(fixed)} files!")
    for f in fixed:
        print(f"   - {f}")

if errors:
    print(f"\n❌ Errors in {len(errors)} files:")
    for e in errors:
        print(f"   - {e}")

print("\n" + "="*70)
print("NEXT: Run 'git diff' to review changes")
print("="*70)

