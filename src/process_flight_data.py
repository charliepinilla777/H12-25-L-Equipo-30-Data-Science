import os
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from data_prep.cleaning import (
    standardize_columns, filter_cancelled_diverted, drop_duplicates,
    coerce_numeric, clean_hhmm_column, basic_validity_filters,
    clip_outliers_quantile, group_rare_categories, drop_leakage_columns,
    downcast_dtypes
)
from data_prep.features import add_time_blocks, add_route, add_weekend_flag, create_target_delay15

def load_flight_data(data_dir):
    """Load and combine all flight data CSV files."""
    data_dir = Path(data_dir)
    all_files = list(data_dir.glob('ONTIME_REPORTING_*.csv'))
    
    print(f"Found {len(all_files)} data files to process...")
    
    # Read and combine all files
    dfs = []
    for file in tqdm(all_files, desc="Loading files"):
        try:
            df = pd.read_csv(file, low_memory=False)
            dfs.append(df)
        except Exception as e:
            print(f"Error reading {file}: {e}")
    
    if not dfs:
        raise ValueError("No data files were successfully read.")
    
    return pd.concat(dfs, ignore_index=True)

def clean_flight_data(df):
    """Clean and preprocess the flight data."""
    print("Cleaning data...")
    
    # Standardize column names
    df = standardize_columns(df)
    
    # Filter out cancelled and diverted flights
    df = filter_cancelled_diverted(df, keep_diverted=False)
    
    # Remove duplicates
    df = drop_duplicates(df)
    
    # Apply basic validity filters
    df = basic_validity_filters(df)
    
    # Clean time columns
    time_columns = ['CRS_DEP_TIME', 'DEP_TIME', 'CRS_ARR_TIME', 'ARR_TIME']
    for col in time_columns:
        if col in df.columns:
            clean_hhmm_column(df, col, f"{col}_MIN")
    
    # Handle numeric columns
    numeric_cols = ['DEP_DELAY', 'ARR_DELAY', 'DISTANCE', 'AIR_TIME']
    numeric_cols = [col for col in numeric_cols if col in df.columns]
    df = coerce_numeric(df, numeric_cols)
    
    # Clip outliers
    for col in ['DEP_DELAY', 'ARR_DELAY']:
        if col in df.columns:
            df = clip_outliers_quantile(df, col, q_low=0.01, q_high=0.99)
    
    # Group rare categories
    categorical_cols = ['OP_CARRIER', 'ORIGIN', 'DEST']
    for col in categorical_cols:
        if col in df.columns:
            df = group_rare_categories(df, col, min_count=500)
    
    # Drop leakage columns
    df = drop_leakage_columns(df)
    
    # Add features
    if 'FL_DATE' in df.columns:
        df = add_weekend_flag(df, 'FL_DATE')
        df = add_time_blocks(df, 'FL_DATE')
    
    if all(col in df.columns for col in ['ORIGIN', 'DEST']):
        df = add_route(df)
    
    # Add target variable
    if 'ARR_DELAY' in df.columns:
        df = create_target_delay15(df, 'ARR_DELAY')
    
    # Optimize memory usage
    df = downcast_dtypes(df)
    
    return df

def main():
    # Set up paths
    base_dir = Path(__file__).parent.parent
    raw_data_dir = base_dir / 'data' / 'raw' / 'extracted' / 'raw_data'
    processed_dir = base_dir / 'data' / 'processed'
    
    # Create output directory if it doesn't exist
    processed_dir.mkdir(parents=True, exist_ok=True)
    
    # Load and process the data
    print("Starting data processing...")
    try:
        # Load the data
        df = load_flight_data(raw_data_dir)
        print(f"Loaded {len(df):,} rows of data.")
        
        # Clean and preprocess the data
        df_clean = clean_flight_data(df)
        
        # Save the processed data
        output_file = processed_dir / 'flights_clean.parquet'
        df_clean.to_parquet(output_file, index=False)
        print(f"\nProcessing complete! Cleaned data saved to: {output_file}")
        print(f"Final dataset shape: {df_clean.shape}")
        
    except Exception as e:
        print(f"An error occurred: {e}")
        raise

if __name__ == "__main__":
    main()
