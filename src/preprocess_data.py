import pandas as pd
from sklearn.model_selection import train_test_split

# ============================================================
# 1. LOAD DATASET
# ============================================================

df = pd.read_csv("data/crop_yield.csv")

print("=" * 60)
print("DATA PREPROCESSING")
print("=" * 60)

print("\nOriginal shape:", df.shape)


# ============================================================
# 2. CLEAN COLUMN NAMES
# ============================================================

df.columns = df.columns.str.strip()

print("\nCleaned columns:")
print(df.columns.tolist())


# ============================================================
# 3. CLEAN CATEGORICAL VALUES
# ============================================================

categorical_columns = ["Crop", "Season", "State"]

for column in categorical_columns:
    df[column] = df[column].astype(str).str.strip()


# ============================================================
# 4. CHECK MISSING VALUES
# ============================================================

print("\nMissing values:")
print(df.isnull().sum())


# ============================================================
# 5. REMOVE DUPLICATES
# ============================================================

duplicates = df.duplicated().sum()

print("\nDuplicate rows found:", duplicates)

if duplicates > 0:
    df = df.drop_duplicates()

print("Shape after duplicate removal:", df.shape)


# ============================================================
# 6. REMOVE PRODUCTION
# ============================================================

df = df.drop(columns=["Production"])

print("\nRemoved column: Production")


# ============================================================
# 7. SEPARATE FEATURES AND TARGET
# ============================================================

X = df.drop(columns=["Yield"])
y = df["Yield"]

print("\nFeature columns:")
print(X.columns.tolist())

print("\nTarget column:")
print("Yield")


# ============================================================
# 8. ONE-HOT ENCODE CATEGORICAL VARIABLES
# ============================================================

X = pd.get_dummies(
    X,
    columns=categorical_columns,
    drop_first=True
)

print("\nShape after one-hot encoding:", X.shape)


# ============================================================
# 9. TRAIN / TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nTraining samples:", X_train.shape[0])
print("Testing samples:", X_test.shape[0])


# ============================================================
# 10. SAVE PROCESSED DATA
# ============================================================

X_train.to_csv("data/X_train.csv", index=False)
X_test.to_csv("data/X_test.csv", index=False)

y_train.to_csv("data/y_train.csv", index=False)
y_test.to_csv("data/y_test.csv", index=False)

print("\nProcessed datasets saved successfully.")

print("\n" + "=" * 60)
print("PREPROCESSING COMPLETED")
print("=" * 60)