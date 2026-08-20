import argparse
import pandas as pd
import sys
import json

def analyze_skewness(data_path):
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

    skewness = df_numeric.skew().sort_values(ascending=False)

    output_data = {
        "description": "Skewness measures the asymmetry of a distribution around its mean.",
        "interpretation": {
            "highly_skewed": "A skewness value > 1 or < -1",
            "relatively_symmetric": "A skewness value between -0.5 and 0.5"
        },
        "all_features": {},
        "highly_skewed_features": {}
    }
    
    for feature, skew_val in skewness.items():
        output_data["all_features"][feature] = skew_val
        if abs(skew_val) > 1.0:
            direction = "Right-skewed (long upper tail)" if skew_val > 0 else "Left-skewed (long lower tail)"
            output_data["highly_skewed_features"][feature] = {
                "skewness": skew_val,
                "direction": direction
            }
            
    output_path = "eda/skewness.json"
    with open(output_path, "w") as f:
        json.dump(output_data, f, indent=4)
        
    print(f"Saved skewness analysis to {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyze the skewness of the features in the dataset.")
    parser.add_argument("data_path", type=str, help="Path to the dataset CSV file")
    
    args = parser.parse_args()
    analyze_skewness(args.data_path)
