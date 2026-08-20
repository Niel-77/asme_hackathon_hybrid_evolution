"""EDA for the BWB structures dataset"""
import sys
import os
import argparse
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def generate_plots(data_path):
    """
    Generate EDA plots for the BWB structures dataset.

    Args:
        data_path: Path to the dataset CSV file (e.g., bwb_structures_dataset.csv)
    """
    sns.set_theme(style="ticks", palette="muted")
    os.makedirs('eda/plots', exist_ok=True)

    try:
        df = pd.read_csv(data_path)
        print(f"Successfully loaded dataset with shape: {df.shape}")
    except FileNotFoundError:
        print(f"Error: The file at {data_path} was not found.")
        sys.exit(1)

    stress_col = 'Max Hotspot Stress'
    if stress_col not in df.columns:
        print(
            f"Error: Expected column '{stress_col}' not found in the dataset.")
        sys.exit(1)

    df_clean = df[df[stress_col] < 10000].copy()

    allowable_stress = 335.0
    df_clean['Feasible'] = df_clean[stress_col] <= allowable_stress

    outputs = ['Aircraft Empty Weight', stress_col,
               'Payload Volume', 'Fuel Volume']

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    for i, col in enumerate(outputs):
        ax = axes[i//2, i % 2]
        sns.histplot(data=df_clean, x=col, bins=50,
                     kde=True, ax=ax, color='steelblue')
        if col == stress_col:
            ax.axvline(allowable_stress, color='red', linestyle='--',
                       linewidth=2, label=f'Allowable: {allowable_stress} MPa')
            ax.legend()
        ax.set_ylabel('Count')
        ax.grid(False)

    sns.despine()
    plt.tight_layout()
    plt.savefig('eda/plots/output_distributions.svg',
                format='svg', bbox_inches='tight')
    print("Saved: eda/plots/output_distributions.svg")
    plt.close()

    plt.figure(figsize=(10, 6))
    ax = sns.scatterplot(
        data=df_clean,
        x=stress_col,
        y='Aircraft Empty Weight',
        hue='Feasible',
        palette={True: '#2ca02c', False: '#d62728'},
        alpha=0.6,
        s=20
    )
    plt.axvline(allowable_stress, color='black', linestyle='--',
                linewidth=2, label=f'Constraint ({allowable_stress} MPa)')
    plt.title('Design Space Exploration: Aircraft Empty Weight vs. Stress',
              fontsize=14, fontweight='bold')
    plt.xlabel('Max Hotspot Stress (MPa)', fontsize=12)
    plt.ylabel('Aircraft Empty Weight (kg)', fontsize=12)
    plt.legend(title='Stress Feasible')
    ax.grid(False)
    sns.despine()

    plt.tight_layout()
    plt.savefig('eda/plots/mass_vs_stress_pareto.svg',
                format='svg', bbox_inches='tight')
    print("Saved: eda/plots/mass_vs_stress_pareto.svg")
    plt.close()

    plt.figure(figsize=(12, 10))

    all_vars = [c for c in df_clean.columns if c not in [
        'load_case', 'Feasible']]
    corr_matrix = df_clean[all_vars].corr()

    input_cols = [c for c in all_vars if c not in outputs]
    corr_io = corr_matrix.loc[input_cols, outputs]

    ax = sns.heatmap(corr_io, annot=True, fmt=".2f", cmap='coolwarm',
                     center=0, cbar_kws={'label': 'Pearson Correlation'})
    plt.title('Correlation Matrix: Design Parameters vs. Outputs',
              fontsize=14, fontweight='bold')
    plt.ylabel('Design Parameters')
    plt.xlabel('Target Outputs')

    plt.tight_layout()
    plt.savefig('eda/plots/input_output_correlation.svg',
                format='svg', bbox_inches='tight')
    print("Saved: eda/plots/input_output_correlation.svg")
    plt.close()

    fig, axes = plt.subplots(4, 6, figsize=(16, 10))
    fig.suptitle('Input coverage: geometry, mission, and structural variables', fontsize=16, fontweight='bold', y=1.02)
    
    for i, col in enumerate(input_cols):
        ax = axes.flat[i]
        sns.histplot(data=df_clean, x=col, bins=min(25, df_clean[col].nunique()), ax=ax, color='#4c78a8', edgecolor='white')
        ax.set_title(col, fontsize=8, fontweight='bold')
        ax.set_xlabel('')
        ax.set_ylabel('')
        ax.tick_params(axis='both', labelsize=7)
        ax.grid(False)

    for i in range(len(input_cols), len(axes.flat)):
        fig.delaxes(axes.flat[i])
        
    sns.despine()
    plt.tight_layout()
    plt.savefig('eda/plots/input_distributions.svg', format='svg', bbox_inches='tight')
    print("Saved: eda/plots/input_distributions.svg")
    plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate EDA plots")
    parser.add_argument("data_path", type=str,
                        help="Path to the dataset CSV file (e.g., bwb_structures_dataset.csv)")

    args = parser.parse_args()

    generate_plots(args.data_path)
