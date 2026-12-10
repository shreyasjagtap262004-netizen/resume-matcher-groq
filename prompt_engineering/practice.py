import pandas as pd
import numpy as np

def import_and_clean_data(path):
    # 1. Safe file loading
    try:
        df = pd.read_excel(path)
    except FileNotFoundError:
        print(f"Error: File not found at '{path}'. Please check the file path.")
        return None
    except Exception as e:
        print(f"Error loading file: {e}")
        return None
    
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

    # 3. Check & report nulls (Fixed: using .items() instead of .columns)
    null_values = df.isnull().sum()
    if null_values.any():
        print("Warning: Null values found:")
        for col, count in null_values.items():
            if count > 0:
                print(f"  - Column '{col}' has {count} null values.")
    else:
        print("No null values found.")

    # 4. Check & remove duplicate rows
    duplicates = df.duplicated().sum()
    if duplicates > 0:
        print(f"Warning: Removed {duplicates} duplicate rows.")
        df = df.drop_duplicates().reset_index(drop=True)
    else:
        print("No duplicate rows found.")

    # 5. Clean text columns (remove extra spaces that break groupby/pivot tables)
    text_cols = df.select_dtypes(include=["object", "string"]).columns
    for col in text_cols:
        df[col] = df[col].astype(str).str.strip()
        # Convert string 'nan' back to actual NaN if astype(str) converted it
        df[col] = df[col].replace({"nan": np.nan, "": np.nan})

    # 6. Handle missing values
    # Numeric columns -> fill with median (safer than mean if outliers exist)
    num_cols = df.select_dtypes(include=[np.number]).columns
    for col in num_cols:
        if df[col].isnull().any():
            df[col] = df[col].fillna(df[col].median())

    # Categorical/text columns -> fill with 'Unknown' (or mode)
    for col in text_cols:
        if df[col].isnull().any():
            df[col] = df[col].fillna("Unknown")

    print("Data cleaning completed successfully.")
    return df

# Example usage:
# clean_df = import_and_clean_data("sales_data.xlsx")

if __name__ == "__main__":
    path = input("Enter the path to the Excel file: ")
    cleaned_df = import_and_clean_data(path)
    print(cleaned_df.head())
