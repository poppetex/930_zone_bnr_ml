#!/usr/bin/env python3
"""Analyze V7 momentum thresholds and recommend recalibration."""

import os
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.tree import _tree
from pandas.api.types import is_categorical_dtype, is_object_dtype, is_string_dtype

BASE_DIR = "/Users/radhikaarora/Documents/Trading ML/New Project"

def train_validity_model(X, y):
    """Train validity model matching backtest parameters."""
    cat_cols = [c for c in X.columns if is_object_dtype(X[c]) or is_string_dtype(X[c]) or is_categorical_dtype(X[c])]
    num_cols = [c for c in X.columns if c not in cat_cols]
    
    prep = ColumnTransformer(
        transformers=[
            ("cat", Pipeline(steps=[("imp", SimpleImputer(strategy="most_frequent")), ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat_cols),
            ("num", Pipeline(steps=[("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
        ],
        remainder="drop",
    )
    
    model = Pipeline(
        steps=[
            ("prep", prep),
            ("rf", RandomForestClassifier(n_estimators=180, max_depth=8, min_samples_leaf=2, class_weight="balanced_subsample", random_state=42, n_jobs=-1)),
        ]
    )
    
    model.fit(X, y)
    return model

def extract_momentum_thresholds(rf_model, feature_names, momentum_features):
    """Extract split thresholds for momentum features from all trees."""
    
    # Get the trained RF from the pipeline
    rf = rf_model.named_steps['rf']
    
    # Get feature names after preprocessing (OneHotEncoding may change them)
    # For now, we'll work with original feature indices
    thresholds = {feat: [] for feat in momentum_features}
    
    for tree_idx, tree in enumerate(rf.estimators_):
        def traverse(node=0):
            if tree.feature[node] != _tree.TREE_UNDEFINED:
                feature_idx = tree.feature[node]
                # Map back to original feature name if possible
                threshold = tree.threshold[node]
                
                if feature_idx < len(feature_names):
                    feature_name = feature_names[feature_idx]
                    if feature_name in momentum_features:
                        thresholds[feature_name].append(threshold)
                
                traverse(tree.children_left[node])
                traverse(tree.children_right[node])
        
        traverse()
    
    return thresholds

def main():
    print("=" * 100)
    print("V7 MODEL MOMENTUM FEATURE RECALIBRATION ANALYSIS")
    print("=" * 100)
    print()
    
    # Load V7 training data
    features_path = f"{BASE_DIR}/output/v0_930_features.csv"
    print(f"Loading V7 training features...")
    features_df = pd.read_csv(features_path)
    print(f"✓ Loaded {len(features_df)} trades with {len(features_df.columns)} features")
    print()
    
    # Get feature columns (exclude metadata)
    feature_cols = [col for col in features_df.columns if col not in ['trade_id', 'setup_valid', 'setup_valid_clean', 'open_dt']]
    momentum_features = sorted([f for f in feature_cols if 'mom' in f or 'velocity' in f or 'slope' in f])
    
    print(f"Momentum-related features ({len(momentum_features)}):")
    for feat in momentum_features[:5]:
        print(f"  - {feat}")
    print(f"  ... and {len(momentum_features) - 5} more")
    print()
    
    # Prepare data
    X = features_df[feature_cols].copy()
    y_valid = (features_df["setup_valid"].astype(str).str.lower() == "yes").astype(int).to_numpy()
    
    print(f"Training data: {len(y_valid)} trades ({(y_valid==1).sum()} valid, {(y_valid==0).sum()} invalid)")
    print()
    
    # Train model
    print("Training RandomForest validity model (180 trees, max_depth=8)...")
    model = train_validity_model(X, y_valid)
    print("✓ Model trained")
    print()
    
    # Get predictions
    predictions_proba = model.predict_proba(X)
    y_pred = (predictions_proba[:, 1] >= 0.5).astype(int)
    
    # Analyze false negatives and true positives
    print("=" * 100)
    print("PREDICTION ANALYSIS")
    print("=" * 100)
    print()
    
    fn_mask = (y_valid == 1) & (y_pred == 0)
    tp_mask = (y_valid == 1) & (y_pred == 1)
    fp_mask = (y_valid == 0) & (y_pred == 1)
    tn_mask = (y_valid == 0) & (y_pred == 0)
    
    fn_count = fn_mask.sum()
    tp_count = tp_mask.sum()
    fp_count = fp_mask.sum()
    tn_count = tn_mask.sum()
    
    print(f"True Positives (correctly approved): {tp_count}")
    print(f"False Negatives (blocked valid):     {fn_count}")
    print(f"False Positives (approved invalid):  {fp_count}")
    print(f"True Negatives (correctly blocked):  {tn_count}")
    print()
    
    if fn_count == 0:
        print("✓ No false negatives! Model is not over-filtering valid trades.")
        return
    
    # Analyze momentum features for false negatives
    print("=" * 100)
    print("FALSE NEGATIVE MOMENTUM ANALYSIS")
    print("=" * 100)
    print()
    
    fn_data = features_df[fn_mask].copy()
    fn_data['approval_score'] = predictions_proba[fn_mask, 1]
    
    tp_data = features_df[tp_mask].copy()
    tp_data['approval_score'] = predictions_proba[tp_mask, 1]
    
    # Compare momentum values
    print(f"Comparing momentum features between:")
    print(f"  - False Negatives (valid but blocked): {fn_count} trades")
    print(f"  - True Positives (valid and approved): {tp_count} trades")
    print()
    
    comparison = []
    for feat in momentum_features:
        fn_vals = fn_data[feat].dropna()
        tp_vals = tp_data[feat].dropna()
        
        if len(fn_vals) == 0 or len(tp_vals) == 0:
            continue
        
        fn_mean = fn_vals.mean()
        fn_std = fn_vals.std()
        fn_min = fn_vals.min()
        fn_25 = fn_vals.quantile(0.25)
        fn_50 = fn_vals.quantile(0.50)
        fn_75 = fn_vals.quantile(0.75)
        
        tp_mean = tp_vals.mean()
        tp_std = tp_vals.std()
        tp_min = tp_vals.min()
        
        gap = tp_mean - fn_mean
        
        comparison.append({
            'feature': feat,
            'fn_mean': fn_mean,
            'fn_std': fn_std,
            'fn_min': fn_min,
            'fn_25': fn_25,
            'fn_50': fn_50,
            'fn_75': fn_75,
            'tp_mean': tp_mean,
            'tp_std': tp_std,
            'gap': gap,
        })
    
    comp_df = pd.DataFrame(comparison).sort_values('gap', ascending=False)
    
    print("Top Momentum Features (sorted by mean gap):")
    print()
    for idx, row in comp_df.head(5).iterrows():
        feat = row['feature']
        print(f"{feat}:")
        print(f"  False Negative values: mean={row['fn_mean']:>8.3f}, min={row['fn_min']:>8.3f}, 25th={row['fn_25']:>8.3f}, 50th={row['fn_50']:>8.3f}, 75th={row['fn_75']:>8.3f}")
        print(f"  True Positive values:  mean={row['tp_mean']:>8.3f}")
        print(f"  Gap (TP mean - FN mean): {row['gap']:>8.3f}  ← How much lower FN values are")
        print()
    
    # Recommendations
    print("=" * 100)
    print("THRESHOLD ADJUSTMENT RECOMMENDATIONS")
    print("=" * 100)
    print()
    
    print("To reduce false negatives (blocked valid trades), relax momentum thresholds:")
    print()
    
    for idx, row in comp_df.head(3).iterrows():
        feat = row['feature']
        fn_25 = row['fn_25']
        fn_50 = row['fn_50']
        fn_75 = row['fn_75']
        tp_mean = row['tp_mean']
        gap = row['gap']
        
        # Suggest accepting up to 75th percentile of false negatives
        adjustment = fn_75
        
        print(f"Feature: {feat}")
        print(f"  Current issue: Threshold may be too high, blocking {fn_count} valid trades")
        print(f"  Gap: {gap:.3f} (FN trades are {gap:.3f} below TP trades on average)")
        print()
        print(f"  Suggestion: Lower threshold to {adjustment:.3f}")
        print(f"    (This accepts 75% of false-negative trades)")
        print()
        print(f"  For reference:")
        print(f"    FN 25th percentile: {fn_25:.3f}")
        print(f"    FN 50th percentile: {fn_50:.3f}")
        print(f"    FN 75th percentile: {fn_75:.3f}")
        print(f"    TP mean:            {tp_mean:.3f}")
        print()

if __name__ == "__main__":
    main()
