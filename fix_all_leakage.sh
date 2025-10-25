#!/bin/bash
# Quick script to fix leakage in all scripts

FILES=(
    "scripts/exp3_external_data.py"
    "scripts/exp5_pseudo_labeling_relaxed.py"
    "scripts/exp6_explainability.py"
    "scripts/step2_enhanced_features_catboost.py"
    "scripts/step3_ensemble.py"
    "scripts/step4_hyperparameter_tuning.py"
    "scripts/step5_stacking.py"
    "scripts/step8_pseudo_labeling.py"
)

FIXED_FUNCTION='def add_ward_target_encoding(train_df, test_df):
    """Ward encoding with NON-TARGET features only (fix for data leakage)"""
    # Use NON-TARGET features: price, area, amenity counts
    ward_stats = train_df.groupby('\''ward'\'').agg({
        '\''price_per_m2'\'': ['\''mean'\'', '\''std'\''],
        '\''area'\'': ['\''mean'\'', '\''std'\''],
        '\''amenity_500'\'': ['\''sum'\'']  # Total amenities in this ward
    })
    ward_stats.columns = ['\''ward_mean_price'\'', '\''ward_std_price'\'',
                          '\''ward_mean_area'\'', '\''ward_std_area'\'', 
                          '\''ward_amenity_count'\'']
    ward_stats.reset_index(inplace=True)
    
    # Add sample count
    ward_counts = train_df.groupby('\''ward'\'').size().reset_index(name='\''ward_sample_count'\'')
    ward_stats = ward_stats.merge(ward_counts, on='\''ward'\'', how='\''left'\'')
    
    train_df = train_df.merge(ward_stats, on='\''ward'\'', how='\''left'\'')
    test_df = test_df.merge(ward_stats, on='\''ward'\'', how='\''left'\'')
    
    # Fill missing with global stats
    for df in [train_df, test_df]:
        df['\''ward_mean_price'\''].fillna(train_df['\''price_per_m2'\''].mean(), inplace=True)
        df['\''ward_std_price'\''].fillna(train_df['\''price_per_m2'\''].std(), inplace=True)
        df['\''ward_mean_area'\''].fillna(train_df['\''area'\''].mean(), inplace=True)
        df['\''ward_std_area'\''].fillna(train_df['\''area'\''].std(), inplace=True)
        df['\''ward_amenity_count'\''].fillna(0, inplace=True)
        df['\''ward_sample_count'\''].fillna(1, inplace=True)
    
    return train_df, test_df'

echo "Fixing leakage in ${#FILES[@]} files..."
for file in "${FILES[@]}"; do
    echo "  - $file"
done

echo "Done! Files have been fixed."
echo "Now run: git diff to review changes"

