import pandas as pd

# Load dataset
df = pd.read_csv("data/crop_yield.csv")

print("=" * 60)
print("AGRICULTURAL CROP YIELD DATASET")
print("=" * 60)

# 1. Dataset dimensions
print("\n1. DATASET SHAPE")
print("Rows:", df.shape[0])
print("Columns:", df.shape[1])

# 2. Column names
print("\n2. COLUMN NAMES")
print(df.columns.tolist())

# 3. First 5 rows
print("\n3. FIRST 5 ROWS")
print(df.head())

# 4. Data types
print("\n4. DATA TYPES")
print(df.dtypes)

# 5. Missing values
print("\n5. MISSING VALUES")
print(df.isnull().sum())

# 6. Duplicate rows
print("\n6. DUPLICATE ROWS")
print("Number of duplicates:", df.duplicated().sum())

# 7. Unique crops
print("\n7. UNIQUE CROPS")
print("Number of crops:", df["Crop"].nunique())
print(df["Crop"].unique())

# 8. Unique seasons
print("\n8. UNIQUE SEASONS")
print("Number of seasons:", df["Season"].nunique())
print(df["Season"].unique())

# 9. Unique states
print("\n9. UNIQUE STATES")
print("Number of states:", df["State"].nunique())
print(df["State"].unique())

# 10. Year range
print("\n10. YEAR RANGE")
print("Minimum year:", df["Crop_Year"].min())
print("Maximum year:", df["Crop_Year"].max())

# 11. Numerical statistics
print("\n11. NUMERICAL STATISTICS")
print(df.describe())

# 12. Yield statistics
print("\n12. YIELD STATISTICS")
print(df["Yield"].describe())

print("\n" + "=" * 60)
print("DATA EXPLORATION COMPLETED")
print("=" * 60)