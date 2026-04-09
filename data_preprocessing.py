import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

# Set display options
pd.set_option('display.max_columns', None)
pd.set_option('display.width', None)

print("="*80)
print("ONLINE REVIEW RATING ANALYTICS - DATA PREPROCESSING")
print("="*80)

# 1. DATA SOURCE
print("\n1. DATA SOURCE")
print("-" * 80)
df = pd.read_csv('swadu_cafe_reviews.csv')
print(f"Dataset loaded: swadu_cafe_reviews.csv")
print(f"Source: Swadu Cafe customer reviews")
print(f"Initial shape: {df.shape[0]} rows × {df.shape[1]} columns")

# 2. INITIAL DATA EXPLORATION
print("\n2. INITIAL DATA EXPLORATION")
print("-" * 80)
print("\nColumn names and types:")
print(df.dtypes)
print("\nFirst few rows:")
print(df.head())
print("\nBasic statistics:")
print(df.describe())

# 3. DATA CLEANING DECISIONS
print("\n3. DATA CLEANING DECISIONS")
print("-" * 80)

# 3.1 Missing Values
print("\n3.1 Missing Values Analysis:")
missing_values = df.isnull().sum()
missing_percent = (missing_values / len(df)) * 100
missing_df = pd.DataFrame({
    'Missing_Count': missing_values,
    'Percentage': missing_percent
})
print(missing_df[missing_df['Missing_Count'] > 0])

if missing_df['Missing_Count'].sum() == 0:
    print("✓ No missing values found in the dataset")
else:
    print("\nDecision: Handle missing values appropriately")
    # Handle missing values if any exist
    df = df.dropna()
    print(f"After removing missing values: {df.shape}")

# 3.2 Duplicate Records
print("\n3.2 Duplicate Records:")
duplicates = df.duplicated().sum()
print(f"Number of duplicate rows: {duplicates}")
if duplicates > 0:
    df = df.drop_duplicates()
    print(f"✓ Removed {duplicates} duplicate rows")
    print(f"Shape after removing duplicates: {df.shape}")
else:
    print("✓ No duplicate records found")

# 3.3 Data Type Conversions
print("\n3.3 Data Type Conversions:")
df['visit_date'] = pd.to_datetime(df['visit_date'])
df['would_recommend'] = df['would_recommend'].map({'Yes': 1, 'No': 0})
print("✓ Converted visit_date to datetime")
print("✓ Converted would_recommend to binary (Yes=1, No=0)")

# 3.4 Outlier Detection
print("\n3.4 Outlier Detection:")
numeric_cols = ['bill_amount_inr', 'overall_rating', 'food_quality', 
                'value_for_money', 'service_speed']

outliers_summary = []
for col in numeric_cols:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    outliers = df[(df[col] < lower_bound) | (df[col] > upper_bound)]
    outliers_summary.append({
        'Column': col,
        'Q1': Q1,
        'Q3': Q3,
        'IQR': IQR,
        'Lower_Bound': lower_bound,
        'Upper_Bound': upper_bound,
        'Outliers_Count': len(outliers),
        'Outliers_Percent': (len(outliers) / len(df)) * 100
    })

outliers_df = pd.DataFrame(outliers_summary)
print(outliers_df.to_string(index=False))

print("\nDecision: Retain outliers as they represent valid extreme ratings/prices")
print("Rationale: Rating scales (1-5) have natural bounds, bill amounts vary by item")

# 4. FEATURE ENGINEERING
print("\n4. FEATURE ENGINEERING")
print("-" * 80)

# Extract temporal features
df['day_of_week'] = df['visit_date'].dt.day_name()
df['week_number'] = df['visit_date'].dt.isocalendar().week
df['day_of_month'] = df['visit_date'].dt.day

# Create composite score
df['service_quality_score'] = (df['food_quality'] + df['value_for_money'] + 
                                df['service_speed']) / 3

print("✓ Created temporal features: day_of_week, week_number, day_of_month")
print("✓ Created service_quality_score (average of food_quality, value_for_money, service_speed)")

# 5. SCALING AND TRANSFORMATIONS
print("\n5. SCALING AND TRANSFORMATIONS")
print("-" * 80)

from sklearn.preprocessing import StandardScaler, MinMaxScaler

# Create scaled versions for analysis
scaler_standard = StandardScaler()
scaler_minmax = MinMaxScaler()

# Columns to scale
scale_cols = ['bill_amount_inr', 'overall_rating', 'food_quality', 
              'value_for_money', 'service_speed', 'service_quality_score']

# Standard scaling (z-score normalization)
df_scaled_standard = df.copy()
df_scaled_standard[scale_cols] = scaler_standard.fit_transform(df[scale_cols])

# Min-Max scaling (0-1 normalization)
df_scaled_minmax = df.copy()
df_scaled_minmax[scale_cols] = scaler_minmax.fit_transform(df[scale_cols])

print("✓ Applied Standard Scaling (z-score normalization)")
print("✓ Applied Min-Max Scaling (0-1 normalization)")
print("\nScaling Statistics (Standard Scaler):")
print(df_scaled_standard[scale_cols].describe())

# 6. FINAL DATASET SHAPE
print("\n6. FINAL DATASET SHAPE")
print("-" * 80)
print(f"Final dataset dimensions: {df.shape[0]} rows × {df.shape[1]} columns")
print(f"\nColumn breakdown:")
print(f"  - Original columns: 11")
print(f"  - Engineered features: {df.shape[1] - 11}")
print(f"  - Total columns: {df.shape[1]}")

print("\nFinal column list:")
for i, col in enumerate(df.columns, 1):
    print(f"  {i:2d}. {col} ({df[col].dtype})")

# 7. SAVE PROCESSED DATA
print("\n7. SAVING PROCESSED DATA")
print("-" * 80)
df.to_csv('swadu_cafe_reviews_processed.csv', index=False)
df_scaled_standard.to_csv('swadu_cafe_reviews_scaled_standard.csv', index=False)
df_scaled_minmax.to_csv('swadu_cafe_reviews_scaled_minmax.csv', index=False)

print("✓ Saved: swadu_cafe_reviews_processed.csv")
print("✓ Saved: swadu_cafe_reviews_scaled_standard.csv")
print("✓ Saved: swadu_cafe_reviews_scaled_minmax.csv")

# 8. SUMMARY STATISTICS
print("\n8. SUMMARY STATISTICS")
print("-" * 80)
print("\nRating Distribution:")
print(df['overall_rating'].value_counts().sort_index())
print(f"\nAverage Overall Rating: {df['overall_rating'].mean():.2f}")
print(f"Average Food Quality: {df['food_quality'].mean():.2f}")
print(f"Average Value for Money: {df['value_for_money'].mean():.2f}")
print(f"Average Service Speed: {df['service_speed'].mean():.2f}")
print(f"Recommendation Rate: {df['would_recommend'].mean()*100:.1f}%")
print(f"Average Bill Amount: ₹{df['bill_amount_inr'].mean():.2f}")

print("\n" + "="*80)
print("DATA PREPROCESSING COMPLETED SUCCESSFULLY")
print("="*80)
