
import pandas as pd
import numpy as np

def diagnose():
    try:
        df = pd.read_parquet('data/processed/labeled_2023_with_wqi.parquet')
        print(f"Total rows: {len(df)}")
        print("\nLabel counts:")
        print(df['Label'].value_counts())
        
        print("\nCoordinate Stats:")
        print(df[['Latitude', 'Longitude']].describe())
        
        print("\nMissing Coordinates:")
        print(df[['Latitude', 'Longitude']].isnull().sum())
        
        # Check for outliers that might mess up scaling
        print("\nCoordinate Outliers (outside India approx [5-40, 65-100]):")
        outliers = df[(df['Latitude'] < 5) | (df['Latitude'] > 40) | (df['Longitude'] < 65) | (df['Longitude'] > 100)]
        print(f"Number of coordinate outliers: {len(outliers)}")
        if len(outliers) > 0:
            print(outliers[['Latitude', 'Longitude']].head())

    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    diagnose()
