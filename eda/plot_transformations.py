import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import sys
import os

def plot_transformations(data_path):
    sns.set_theme(style="ticks", palette="muted")
    out_dir = 'eda/plots/transformations'
    os.makedirs(out_dir, exist_ok=True)

    try:
        df = pd.read_csv(data_path)
    except FileNotFoundError:
        print(f"Error: The file at {data_path} was not found.")
        sys.exit(1)

    stress_col = 'Max Hotspot Stress'
    if stress_col in df.columns:
        df = df[df[stress_col] < 10000].copy()

    cols_to_drop = ['load_case']
    df_numeric = df.drop(columns=[c for c in cols_to_drop if c in df.columns])

    skewness = df_numeric.skew()
    
    highly_skewed = skewness[abs(skewness) > 1.0].sort_values(ascending=False)
    
    print(f"Found {len(highly_skewed)} highly skewed features. Generating comparison plots...")
    
    for feature, skew_val in highly_skewed.items():
        original_data = df_numeric[feature]
        
        if original_data.min() >= 0:
            transformed_data = np.log1p(original_data)
            transform_name = "Log1p Transformation"
        else:
            transformed_data = np.arcsinh(original_data)
            transform_name = "ArcSinh Transformation"
            
        trans_skew = transformed_data.skew()
        
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        fig.suptitle(f'Transformation Effect on: {feature}', fontsize=14, fontweight='bold')
        
        sns.histplot(original_data, bins=50, kde=True, ax=axes[0], color='#e76f51')
        axes[0].set_title(f'Original\nSkewness: {skew_val:.3f}', fontsize=12)
        axes[0].set_xlabel('Value')
        axes[0].grid(False)
        
        sns.histplot(transformed_data, bins=50, kde=True, ax=axes[1], color='#2a9d8f')
        axes[1].set_title(f'{transform_name}\nSkewness: {trans_skew:.3f}', fontsize=12)
        axes[1].set_xlabel('Transformed Value')
        axes[1].grid(False)
        
        sns.despine()
        plt.tight_layout()
        
        safe_name = feature.replace(' ', '_').replace('/', '_').replace('#', 'Num')
        save_path = os.path.join(out_dir, f"{safe_name}_transformation.svg")
        plt.savefig(save_path, format='svg', bbox_inches='tight')
        plt.close()
        
        print(f"Saved: {save_path} (Skew improved from {skew_val:.3f} -> {trans_skew:.3f})")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot distribution transformations for highly skewed data.")
    parser.add_argument("data_path", type=str, nargs='?', default="data/bwb_structures_dataset.csv", help="Path to the dataset CSV file")
    
    args = parser.parse_args()
    plot_transformations(args.data_path)
