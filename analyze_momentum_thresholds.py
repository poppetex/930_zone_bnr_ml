#!/usr/bin/env python3
"""Analyze momentum feature thresholds in validity model's decision trees."""

import os
import sys
import pickle
import numpy as np
import pandas as pd
from sklearn.tree import _tree

BASE_DIR = "/Users/radhikaarora/Documents/Trading ML/New Project"
SNAPSHOT_DIR = f"{BASE_DIR}/snapshots/v1_pre_scalein_2026-02-28"

def load_model(model_path: str):
    """Load pickled model."""
    with open(model_path, 'rb') as f:
        return pickle.load(f)

def extract_tree_thresholds(tree, feature_names, momentum_features):
    """Extract all split thresholds for momentum features from a decision tree."""
    thresholds = {feat: [] for feat in momentum_features}
    
    def traverse(node=0):
        if tree.feature[node] != _tree.TREE_UNDEFINED:
            feature_name = feature_names[tree.feature[node]]
            threshold = tree.threshold[node]
            
            if feature_name in momentum_features:
                thresholds[feature_name].append(threshold)
            
            # Recurse
            traverse(tree.children_left[node])
            traverse(tree.children_right[node])
    
    traverse()
    return thresholds

def analyze_false_negatives(predictions_proba, y_true, features_df, feature_names, momentum_features, threshold=0.5):
    """Identify false negatives and analyze their momentum values."""
    
    # Get predicted labels
    y_pred = (predictions_proba[:, 1] >= threshold).astype(int)
    
    # False negatives: y_true=1 but y_pred=0 (valid trade but model rejected)
    fn_mask = (y_true == 1) & (y_pred == 0)
    fn_indices = np.where(fn_mask)[0]
    
    print(f"False Negatives: {len(fn_indices)} trades out of {len(y_true)} ({100*len(fn_indices)/len(y_true):.1f}%)")
    print()
    
    fn_data = features_df.iloc[fn_indices].copy()
    fn_data['approval_score'] = predictions_proba[fn_indices, 1]
    
    return fn_data, fn_indices

def main():
    print("=" * 100)
    print("MOMENTUM FEATURE THRESHOLD ANALYSIS")
    print("=" * 100)
    print()
    
    # Load model
    model_path = f"{SNAPSHOT_DIR}/models/validity_model.pkl"
    print(f"Loading validity model from: {model_path}")
    validity_model = load_model(model_path)
    print(f"✓ Loaded RandomForest with {validity_model.n_estimators} trees")
    print()
    
    # Load training data
    features_path = f"{BASE_DIR}/output/v0_930_features.csv"
    print(f"Loading training features from: {features_path}")
    features_df = pd.read_csv(features_path)
    print(f"✓ Loaded {len(features_df)} trades with {len(features_df.columns)} features")
    print()
    
    # Get feature names and identify momentum features
    feature_names = [col for col in features_df.columns if col not in ['trade_id', 'setup_valid', 'setup_valid_clean']]
    momentum_features = [f for f in feature_names if 'mom' in f or 'velocity' in f or 'slope' in f]
    
    print(f"Momentum-related features ({len(momentum_features)}):")
    for feat in sorted(momentum_features):
        print(f"  - {feat}")
    print()
    
    # Get labels
    y_true = features_df['setup_valid'].values
    
    # Get predictions
    X = features_df[feature_names].values
    predictions_proba = validity_model.predict_proba(X)
    
    print("=" * 100)
    print("DECISION TREE THRESHOLD ANALYSIS")
    print("=" * 100)
    print()
    
    # Collect thresholds from all trees
    all_thresholds = {feat: [] for feat in momentum_features}
    
    for tree_idx, tree in enumerate(validity_model.estimators_):
        thresholds = extract_tree_thresholds(tree.tree_, feature_names, momentum_features)
        for feat, vals in thresholds.items():
            all_thresholds[feat].extend(vals)
    
    # Analyze thresholds
    print("Momentum Feature Threshold Summary (from all decision trees):")
    print()
    
    threshold_summary = {}
    for feat in sorted(momentum_features):
        if all_thresholds[feat]:
            vals = np.array(all_thresholds[feat])
            threshold_summary[feat] = {
                'count': len(vals),
                'min': vals.min(),
                'max': vals.max(),
                'mean': vals.mean(),
                'median': np.median(vals),
                'std': vals.std()
            }
            
            print(f"{feat}:")
            print(f"  Appears in {len(vals)} tree splits")
            print(f"  Range: [{vals.min():.3f}, {vals.max():.3f}]")
            print(f"  Mean threshold: {vals.mean():.3f}")
            print(f"  Median threshold: {np.median(vals):.3f}")
            print()
    
    # Analyze false negatives
    print("=" * 100)
    print("FALSE NEGATIVE ANALYSIS")
    print("=" * 100)
    print()
    
    fn_data, fn_indices = analyze_false_negatives(predictions_proba, y_true, features_df, feature_names, momentum_features, threshold=0.5)
    
    # Show momentum values for false negatives vs true positives
    print("Momentum Values: False Negatives vs True Positives")
    print()
    
    tp_mask = y_true == 1
    tp_indices = np.where(tp_mask)[0]
    tp_pred = (predictions_proba[tp_indices, 1] >= 0.5).astype(int)
    tp_approved = tp_indices[tp_pred == 1]
    
    comparison_data = []
    
    for feat in sorted(momentum_features):
        fn_vals = fn_data[feat].values
        tp_vals = features_df.iloc[tp_approved][feat].values
        
        if len(fn_vals) > 0 and len(tp_vals) > 0:
            fn_mean = fn_vals.mean()
            tp_mean = tp_vals.mean()
            fn_std = fn_vals.std()
            tp_std = tp_vals.std()
            fn_min = fn_vals.min()
            tp_min = tp_vals.min()
            
            gap = tp_mean - fn_mean
            
            comparison_data.append({
                'feature': feat,
                'fn_count': len(fn_vals),
                'fn_mean': fn_mean,
                'fn_std': fn_std,
                'fn_min': fn_min,
                'tp_count': len(tp_vals),
                'tp_mean': tp_mean,
                'tp_std': tp_std,
                'tp_min': tp_min,
                'mean_gap': gap,
            })
    
    comparison_df = pd.DataFrame(comparison_data)
    comparison_df = comparison_df.sort_values('mean_gap', ascending=False)
    
    print(f"False Negatives: {len(fn_data)} trades that should have been approved")
    print(f"True Positives (Approved): {len(tp_approved)} trades that were correctly approved")
    print()
    
    for _, row in comparison_df.iterrows():
        feat = row['feature']
        print(f"{feat}:")
        print(f"  FN (blocked valid):     mean={row['fn_mean']:>8.3f}, min={row['fn_min']:>8.3f}, std={row['fn_std']:.3f}")
        print(f"  TP (approved):          mean={row['tp_mean']:>8.3f}, min={row['tp_min']:>8.3f}, std={row['tp_std']:.3f}")
        print(f"  Gap (TP mean - FN mean): {row['mean_gap']:>8.3f} ← How far FN are below approved trades")
        print()
    
    # Threshold adjustment recommendation
    print("=" * 100)
    print("THRESHOLD ADJUSTMENT RECOMMENDATIONS")
    print("=" * 100)
    print()
    
    print("Analysis of most restrictive momentum features:")
    print()
    
    # Focus on features where FN values are significantly lower
    top_restrictive = comparison_df.head(3)
    
    for _, row in top_restrictive.iterrows():
        feat = row['feature']
        fn_data_feat = fn_data[[feat, 'approval_score']].copy()
        
        # Get the current thresholds
        if feat in threshold_summary:
            summary = threshold_summary[feat]
            current_median = summary['median']
            
            # Calculate what threshold adjustment would help
            fn_mean = row['fn_mean']
            fn_10th = np.percentile(fn_data[feat].values, 10)
            fn_25th = np.percentile(fn_data[feat].values, 25)
            
            print(f"{feat} (MOST RESTRICTIVE)")
            print(f"  Current median threshold in trees: {current_median:.3f}")
            print(f"  False Negative mean value:         {fn_mean:.3f}")
            print(f"  False Negative 10th percentile:    {fn_10th:.3f}")
            print(f"  False Negative 25th percentile:    {fn_25th:.3f}")
            print()
            print(f"  Recommendation: Relax threshold from {current_median:.3f} → {fn_25th:.3f}")
            print(f"    (This would accept 75% of false negatives while blocking worst 25%)")
            print()

if __name__ == "__main__":
    main()
