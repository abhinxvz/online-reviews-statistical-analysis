import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.size'] = 10

print("="*80)
print("DESCRIPTIVE STATISTICS & EXPLORATORY DATA ANALYSIS")
print("="*80)

# Load data
df = pd.read_csv('swadu_cafe_reviews.csv')
df['visit_date'] = pd.to_datetime(df['visit_date'])
df['would_recommend'] = df['would_recommend'].map({'Yes': 1, 'No': 0})

# 1. CORE DESCRIPTIVE STATISTICS TABLE
print("\n1. CORE DESCRIPTIVE STATISTICS TABLE")
print("-" * 80)

numeric_cols = ['bill_amount_inr', 'overall_rating', 'food_quality', 
                'value_for_money', 'service_speed']

desc_stats = pd.DataFrame()
for col in numeric_cols:
    desc_stats[col] = [
        df[col].count(),
        df[col].mean(),
        df[col].median(),
        df[col].mode()[0],
        df[col].std(),
        df[col].var(),
        df[col].min(),
        df[col].quantile(0.25),
        df[col].quantile(0.75),
        df[col].max(),
        df[col].skew(),
        df[col].kurtosis()
    ]

desc_stats.index = ['Count', 'Mean', 'Median', 'Mode', 'Std Dev', 'Variance',
                    'Min', 'Q1 (25%)', 'Q3 (75%)', 'Max', 'Skewness', 'Kurtosis']

print("\nDescriptive Statistics Summary:")
print(desc_stats.round(2))

# Additional categorical statistics
print("\n\nCategorical Variable Summary:")
print(f"Total Reviews: {len(df)}")
print(f"Unique Items Ordered: {df['item_ordered'].nunique()}")
print(f"Date Range: {df['visit_date'].min().date()} to {df['visit_date'].max().date()}")
print(f"Recommendation Rate: {df['would_recommend'].mean()*100:.1f}%")

# 2. DISTRIBUTION PLOTS
print("\n2. DISTRIBUTION PLOTS")
print("-" * 80)

# Create distribution plots
fig, axes = plt.subplots(2, 3, figsize=(15, 10))
fig.suptitle('Distribution Analysis of Key Variables', fontsize=16, fontweight='bold')

# Plot 1: Overall Rating Distribution
ax1 = axes[0, 0]
rating_counts = df['overall_rating'].value_counts().sort_index()
ax1.bar(rating_counts.index, rating_counts.values, color='steelblue', edgecolor='black')
ax1.set_xlabel('Overall Rating')
ax1.set_ylabel('Frequency')
ax1.set_title('Overall Rating Distribution')
ax1.set_xticks([1, 2, 3, 4, 5])
for i, v in enumerate(rating_counts.values):
    ax1.text(rating_counts.index[i], v + 2, str(v), ha='center', fontweight='bold')

# Plot 2: Bill Amount Distribution
ax2 = axes[0, 1]
ax2.hist(df['bill_amount_inr'], bins=20, color='coral', edgecolor='black', alpha=0.7)
ax2.axvline(df['bill_amount_inr'].mean(), color='red', linestyle='--', 
            linewidth=2, label=f'Mean: ₹{df["bill_amount_inr"].mean():.0f}')
ax2.axvline(df['bill_amount_inr'].median(), color='green', linestyle='--', 
            linewidth=2, label=f'Median: ₹{df["bill_amount_inr"].median():.0f}')
ax2.set_xlabel('Bill Amount (INR)')
ax2.set_ylabel('Frequency')
ax2.set_title('Bill Amount Distribution')
ax2.legend()

# Plot 3: Food Quality Distribution
ax3 = axes[0, 2]
food_counts = df['food_quality'].value_counts().sort_index()
ax3.bar(food_counts.index, food_counts.values, color='lightgreen', edgecolor='black')
ax3.set_xlabel('Food Quality Rating')
ax3.set_ylabel('Frequency')
ax3.set_title('Food Quality Distribution')
ax3.set_xticks([1, 2, 3, 4, 5])

# Plot 4: Value for Money Distribution
ax4 = axes[1, 0]
value_counts = df['value_for_money'].value_counts().sort_index()
ax4.bar(value_counts.index, value_counts.values, color='gold', edgecolor='black')
ax4.set_xlabel('Value for Money Rating')
ax4.set_ylabel('Frequency')
ax4.set_title('Value for Money Distribution')
ax4.set_xticks([1, 2, 3, 4, 5])

# Plot 5: Service Speed Distribution
ax5 = axes[1, 1]
service_counts = df['service_speed'].value_counts().sort_index()
ax5.bar(service_counts.index, service_counts.values, color='plum', edgecolor='black')
ax5.set_xlabel('Service Speed Rating')
ax5.set_ylabel('Frequency')
ax5.set_title('Service Speed Distribution')
ax5.set_xticks([1, 2, 3, 4, 5])

# Plot 6: Recommendation Distribution
ax6 = axes[1, 2]
rec_counts = df['would_recommend'].value_counts()
colors = ['#ff6b6b', '#51cf66']
ax6.pie(rec_counts.values, labels=['No', 'Yes'], autopct='%1.1f%%', 
        colors=colors, startangle=90, textprops={'fontsize': 12, 'fontweight': 'bold'})
ax6.set_title('Would Recommend Distribution')

plt.tight_layout()
plt.savefig('distribution_plots.png', dpi=300, bbox_inches='tight')
print("✓ Saved: distribution_plots.png")
plt.close()

# 3. CORRELATION ANALYSIS
print("\n3. CORRELATION ANALYSIS")
print("-" * 80)

# Correlation matrix
corr_cols = ['overall_rating', 'food_quality', 'value_for_money', 
             'service_speed', 'bill_amount_inr', 'would_recommend']
corr_matrix = df[corr_cols].corr()

print("\nCorrelation Matrix:")
print(corr_matrix.round(3))

# Correlation with overall rating
print("\n\nCorrelation with Overall Rating (sorted):")
corr_with_rating = corr_matrix['overall_rating'].sort_values(ascending=False)
for var, corr_val in corr_with_rating.items():
    if var != 'overall_rating':
        strength = 'Strong' if abs(corr_val) > 0.7 else 'Moderate' if abs(corr_val) > 0.4 else 'Weak'
        print(f"  {var:20s}: {corr_val:6.3f} ({strength})")

# Correlation heatmap
plt.figure(figsize=(10, 8))
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(corr_matrix, annot=True, fmt='.3f', cmap='coolwarm', center=0,
            square=True, linewidths=1, cbar_kws={"shrink": 0.8},
            mask=mask, vmin=-1, vmax=1)
plt.title('Correlation Heatmap - Rating Variables', fontsize=14, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig('correlation_heatmap.png', dpi=300, bbox_inches='tight')
print("\n✓ Saved: correlation_heatmap.png")
plt.close()

# 4. ADDITIONAL EDA VISUALIZATIONS
print("\n4. ADDITIONAL EDA VISUALIZATIONS")
print("-" * 80)

# Box plots for rating variables
fig, axes = plt.subplots(1, 4, figsize=(16, 5))
fig.suptitle('Box Plots - Rating Variables', fontsize=14, fontweight='bold')

rating_vars = ['overall_rating', 'food_quality', 'value_for_money', 'service_speed']
colors = ['steelblue', 'lightgreen', 'gold', 'plum']

for idx, (var, color) in enumerate(zip(rating_vars, colors)):
    bp = axes[idx].boxplot(df[var], patch_artist=True, widths=0.5)
    bp['boxes'][0].set_facecolor(color)
    bp['boxes'][0].set_edgecolor('black')
    axes[idx].set_ylabel('Rating')
    axes[idx].set_title(var.replace('_', ' ').title())
    axes[idx].set_ylim(0, 6)
    axes[idx].grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('boxplots_ratings.png', dpi=300, bbox_inches='tight')
print("✓ Saved: boxplots_ratings.png")
plt.close()

# Scatter plot: Bill Amount vs Overall Rating
plt.figure(figsize=(10, 6))
scatter = plt.scatter(df['bill_amount_inr'], df['overall_rating'], 
                     c=df['overall_rating'], cmap='RdYlGn', 
                     s=100, alpha=0.6, edgecolors='black', linewidth=0.5)
plt.colorbar(scatter, label='Overall Rating')
plt.xlabel('Bill Amount (INR)', fontsize=12)
plt.ylabel('Overall Rating', fontsize=12)
plt.title('Bill Amount vs Overall Rating', fontsize=14, fontweight='bold')
plt.grid(alpha=0.3)

# Add trend line
z = np.polyfit(df['bill_amount_inr'], df['overall_rating'], 1)
p = np.poly1d(z)
plt.plot(df['bill_amount_inr'].sort_values(), 
         p(df['bill_amount_inr'].sort_values()), 
         "r--", linewidth=2, label=f'Trend: y={z[0]:.4f}x+{z[1]:.2f}')
plt.legend()
plt.tight_layout()
plt.savefig('scatter_bill_vs_rating.png', dpi=300, bbox_inches='tight')
print("✓ Saved: scatter_bill_vs_rating.png")
plt.close()

# 5. THREE KEY EDA INSIGHTS
print("\n" + "="*80)
print("5. THREE KEY EDA INSIGHTS")
print("="*80)

# Insight 1: Rating Distribution Analysis
print("\n📊 INSIGHT 1: RATING DISTRIBUTION PATTERN")
print("-" * 80)
rating_dist = df['overall_rating'].value_counts(normalize=True).sort_index() * 100
print(f"Rating Distribution:")
for rating, pct in rating_dist.items():
    print(f"  {rating} stars: {pct:.1f}%")

positive_ratings = df[df['overall_rating'] >= 4].shape[0]
positive_pct = (positive_ratings / len(df)) * 100
print(f"\n✓ {positive_pct:.1f}% of reviews are positive (4-5 stars)")
print(f"✓ Mean rating: {df['overall_rating'].mean():.2f}/5.0")
print(f"✓ Most common rating: {df['overall_rating'].mode()[0]} stars")
print(f"\nInterpretation: The cafe has a {df['overall_rating'].mean():.2f} average rating with")
print(f"a {'positive' if df['overall_rating'].mean() >= 3.5 else 'mixed'} customer sentiment.")

# Insight 2: Rating Drivers
print("\n📊 INSIGHT 2: KEY RATING DRIVERS")
print("-" * 80)
drivers = corr_matrix['overall_rating'].drop('overall_rating').sort_values(ascending=False)
print("Correlation with Overall Rating:")
for driver, corr_val in drivers.items():
    print(f"  {driver:20s}: {corr_val:6.3f}")

top_driver = drivers.idxmax()
top_corr = drivers.max()
print(f"\n✓ Strongest driver: {top_driver} (r = {top_corr:.3f})")
print(f"✓ All rating dimensions show {'strong' if top_corr > 0.7 else 'moderate'} positive correlation")
print(f"\nInterpretation: {top_driver.replace('_', ' ').title()} is the most influential factor")
print(f"in determining overall customer satisfaction.")

# Insight 3: Recommendation Behavior
print("\n📊 INSIGHT 3: RECOMMENDATION BEHAVIOR ANALYSIS")
print("-" * 80)
rec_rate = df['would_recommend'].mean() * 100
print(f"Overall Recommendation Rate: {rec_rate:.1f}%")

# Recommendation by rating
print("\nRecommendation Rate by Overall Rating:")
rec_by_rating = df.groupby('overall_rating')['would_recommend'].agg(['mean', 'count'])
rec_by_rating['mean'] = rec_by_rating['mean'] * 100
rec_by_rating.columns = ['Recommendation_Rate_%', 'Count']
print(rec_by_rating)

# Average ratings for recommenders vs non-recommenders
recommenders = df[df['would_recommend'] == 1]
non_recommenders = df[df['would_recommend'] == 0]

print(f"\nAverage Ratings Comparison:")
print(f"{'Metric':<25} {'Recommenders':<15} {'Non-Recommenders':<15} {'Difference':<10}")
print("-" * 70)
for col in ['overall_rating', 'food_quality', 'value_for_money', 'service_speed']:
    rec_avg = recommenders[col].mean()
    non_rec_avg = non_recommenders[col].mean()
    diff = rec_avg - non_rec_avg
    print(f"{col:<25} {rec_avg:<15.2f} {non_rec_avg:<15.2f} {diff:<10.2f}")

print(f"\n✓ Customers rating 4-5 stars have {rec_by_rating.loc[4:5, 'Recommendation_Rate_%'].mean():.1f}% recommendation rate")
print(f"✓ Customers rating 1-2 stars have {rec_by_rating.loc[1:2, 'Recommendation_Rate_%'].mean():.1f}% recommendation rate")
print(f"\nInterpretation: Strong alignment between ratings and recommendations,")
print(f"with a clear threshold around 3-4 stars for recommendation likelihood.")

# 6. SUMMARY STATISTICS TABLE
print("\n" + "="*80)
print("6. SUMMARY STATISTICS TABLE")
print("="*80)

summary_table = pd.DataFrame({
    'Variable': numeric_cols,
    'Mean': [df[col].mean() for col in numeric_cols],
    'Median': [df[col].median() for col in numeric_cols],
    'Std_Dev': [df[col].std() for col in numeric_cols],
    'Min': [df[col].min() for col in numeric_cols],
    'Max': [df[col].max() for col in numeric_cols],
    'Skewness': [df[col].skew() for col in numeric_cols]
})

print(summary_table.to_string(index=False))

# Save summary to CSV
summary_table.to_csv('descriptive_statistics_summary.csv', index=False)
print("\n✓ Saved: descriptive_statistics_summary.csv")

print("\n" + "="*80)
print("DESCRIPTIVE STATISTICS & EDA COMPLETED")
print("="*80)
print("\nGenerated Files:")
print("  1. distribution_plots.png")
print("  2. correlation_heatmap.png")
print("  3. boxplots_ratings.png")
print("  4. scatter_bill_vs_rating.png")
print("  5. descriptive_statistics_summary.csv")
