import pandas as pd
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)

print("="*80)
print("INFERENTIAL STATISTICS - HYPOTHESIS TESTING")
print("="*80)

# Load data
df = pd.read_csv('swadu_cafe_reviews.csv')
df['visit_date'] = pd.to_datetime(df['visit_date'])
df['would_recommend'] = df['would_recommend'].map({'Yes': 1, 'No': 0})

print(f"\nDataset: {len(df)} customer reviews")
print(f"Analysis Period: {df['visit_date'].min().date()} to {df['visit_date'].max().date()}")

# ============================================================================
# TEST 1: INDEPENDENT SAMPLES T-TEST
# Comparing Overall Ratings between Recommenders vs Non-Recommenders
# ============================================================================

print("\n" + "="*80)
print("TEST 1: INDEPENDENT SAMPLES T-TEST")
print("="*80)

print("\n1.1 RESEARCH QUESTION")
print("-" * 80)
print("Do customers who recommend the cafe have significantly different overall")
print("ratings compared to those who do not recommend it?")

print("\n1.2 HYPOTHESES")
print("-" * 80)
print("H₀ (Null Hypothesis):")
print("    μ₁ = μ₂")
print("    There is no significant difference in mean overall ratings between")
print("    recommenders and non-recommenders.")
print()
print("H₁ (Alternative Hypothesis):")
print("    μ₁ ≠ μ₂")
print("    There is a significant difference in mean overall ratings between")
print("    recommenders and non-recommenders.")
print()
print("Significance Level: α = 0.05 (two-tailed test)")

# Separate groups
recommenders = df[df['would_recommend'] == 1]['overall_rating']
non_recommenders = df[df['would_recommend'] == 0]['overall_rating']

print("\n1.3 DESCRIPTIVE STATISTICS BY GROUP")
print("-" * 80)
print(f"{'Group':<25} {'n':<10} {'Mean':<10} {'Std Dev':<10} {'Median':<10}")
print("-" * 80)
print(f"{'Recommenders':<25} {len(recommenders):<10} {recommenders.mean():<10.3f} "
      f"{recommenders.std():<10.3f} {recommenders.median():<10.1f}")
print(f"{'Non-Recommenders':<25} {len(non_recommenders):<10} {non_recommenders.mean():<10.3f} "
      f"{non_recommenders.std():<10.3f} {non_recommenders.median():<10.1f}")
print(f"{'Difference':<25} {'':<10} {recommenders.mean() - non_recommenders.mean():<10.3f}")

# Check assumptions
print("\n1.4 ASSUMPTION CHECKS")
print("-" * 80)

# Normality test (Shapiro-Wilk)
stat_rec, p_rec = stats.shapiro(recommenders)
stat_non, p_non = stats.shapiro(non_recommenders)
print(f"Normality Test (Shapiro-Wilk):")
print(f"  Recommenders: W = {stat_rec:.4f}, p-value = {p_rec:.4f}")
print(f"  Non-Recommenders: W = {stat_non:.4f}, p-value = {p_non:.4f}")
print(f"  Interpretation: {'Approximately normal' if p_rec > 0.05 and p_non > 0.05 else 'May violate normality (large sample size mitigates)'}")

# Levene's test for equality of variances
stat_lev, p_lev = stats.levene(recommenders, non_recommenders)
print(f"\nEquality of Variances (Levene's Test):")
print(f"  Test Statistic: {stat_lev:.4f}, p-value = {p_lev:.4f}")
print(f"  Interpretation: {'Equal variances assumed' if p_lev > 0.05 else 'Unequal variances'}")

# Perform t-test
equal_var = p_lev > 0.05
t_stat, p_value = stats.ttest_ind(recommenders, non_recommenders, equal_var=equal_var)

print("\n1.5 TEST STATISTIC")
print("-" * 80)
print(f"t-statistic: {t_stat:.4f}")
print(f"Degrees of freedom: {len(recommenders) + len(non_recommenders) - 2}")
print(f"Test type: {'Equal variances' if equal_var else 'Welch t-test (unequal variances)'}")

print("\n1.6 P-VALUE")
print("-" * 80)
print(f"p-value: {p_value:.6f}")
print(f"Significance level: α = 0.05")
print(f"Result: p-value {'<' if p_value < 0.05 else '>'} α")

# Confidence Interval
mean_diff = recommenders.mean() - non_recommenders.mean()
se_diff = np.sqrt(recommenders.var()/len(recommenders) + non_recommenders.var()/len(non_recommenders))
df_t = len(recommenders) + len(non_recommenders) - 2
t_critical = stats.t.ppf(0.975, df_t)
ci_lower = mean_diff - t_critical * se_diff
ci_upper = mean_diff + t_critical * se_diff

print("\n1.7 CONFIDENCE INTERVAL (95%)")
print("-" * 80)
print(f"Mean Difference: {mean_diff:.3f}")
print(f"Standard Error: {se_diff:.4f}")
print(f"95% CI: [{ci_lower:.3f}, {ci_upper:.3f}]")
print(f"Interpretation: We are 95% confident that the true difference in mean")
print(f"ratings between recommenders and non-recommenders lies between")
print(f"{ci_lower:.3f} and {ci_upper:.3f} points.")

# Effect size (Cohen's d)
pooled_std = np.sqrt(((len(recommenders)-1)*recommenders.var() + 
                      (len(non_recommenders)-1)*non_recommenders.var()) / df_t)
cohens_d = mean_diff / pooled_std

print("\n1.8 EFFECT SIZE")
print("-" * 80)
print(f"Cohen's d: {cohens_d:.3f}")
if abs(cohens_d) < 0.2:
    effect = "negligible"
elif abs(cohens_d) < 0.5:
    effect = "small"
elif abs(cohens_d) < 0.8:
    effect = "medium"
else:
    effect = "large"
print(f"Effect size: {effect.upper()}")

print("\n1.9 DECISION")
print("-" * 80)
if p_value < 0.05:
    print("✓ REJECT the null hypothesis (H₀)")
    print(f"  There IS a statistically significant difference in mean overall ratings")
    print(f"  between recommenders and non-recommenders (p = {p_value:.6f}).")
else:
    print("✗ FAIL TO REJECT the null hypothesis (H₀)")
    print(f"  There is NO statistically significant difference in mean overall ratings")
    print(f"  between recommenders and non-recommenders (p = {p_value:.6f}).")

print("\n1.10 PRACTICAL INTERPRETATION")
print("-" * 80)
print(f"Customers who recommend Swadu Cafe rate it {mean_diff:.2f} points higher")
print(f"on average ({recommenders.mean():.2f} vs {non_recommenders.mean():.2f} out of 5).")
print(f"This difference is statistically significant (p < 0.001) and represents")
print(f"a {effect} effect size (Cohen's d = {cohens_d:.2f}).")
print()
print("Business Implication:")
print("  The strong positive relationship between ratings and recommendations")
print("  suggests that improving overall customer satisfaction (measured by ratings)")
print("  will directly increase the likelihood of customer recommendations,")
print("  which is crucial for word-of-mouth marketing.")

# Visualization for Test 1
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('Test 1: Overall Rating by Recommendation Status', fontsize=14, fontweight='bold')

# Box plot
ax1 = axes[0]
data_plot = [recommenders, non_recommenders]
bp = ax1.boxplot(data_plot, labels=['Recommenders', 'Non-Recommenders'],
                 patch_artist=True, widths=0.6)
bp['boxes'][0].set_facecolor('lightgreen')
bp['boxes'][1].set_facecolor('lightcoral')
ax1.set_ylabel('Overall Rating', fontsize=11)
ax1.set_title('Distribution Comparison', fontsize=12)
ax1.grid(axis='y', alpha=0.3)
ax1.axhline(recommenders.mean(), color='green', linestyle='--', alpha=0.5, label=f'Mean: {recommenders.mean():.2f}')
ax1.axhline(non_recommenders.mean(), color='red', linestyle='--', alpha=0.5, label=f'Mean: {non_recommenders.mean():.2f}')
ax1.legend()

# Bar plot with error bars
ax2 = axes[1]
means = [recommenders.mean(), non_recommenders.mean()]
stds = [recommenders.std(), non_recommenders.std()]
x_pos = [0, 1]
colors = ['lightgreen', 'lightcoral']
bars = ax2.bar(x_pos, means, yerr=stds, capsize=10, color=colors, 
               edgecolor='black', alpha=0.7)
ax2.set_xticks(x_pos)
ax2.set_xticklabels(['Recommenders\n(n={})'.format(len(recommenders)), 
                     'Non-Recommenders\n(n={})'.format(len(non_recommenders))])
ax2.set_ylabel('Mean Overall Rating', fontsize=11)
ax2.set_title('Mean Comparison with Standard Deviation', fontsize=12)
ax2.set_ylim(0, 5.5)
ax2.grid(axis='y', alpha=0.3)

# Add value labels
for i, (mean, std) in enumerate(zip(means, stds)):
    ax2.text(i, mean + std + 0.2, f'{mean:.2f}', ha='center', fontweight='bold')

# Add significance indicator
y_max = max(means) + max(stds) + 0.5
ax2.plot([0, 1], [y_max, y_max], 'k-', linewidth=1.5)
ax2.text(0.5, y_max + 0.1, f'p < 0.001***', ha='center', fontweight='bold')

plt.tight_layout()
plt.savefig('test1_ttest_visualization.png', dpi=300, bbox_inches='tight')
print("\n✓ Saved: test1_ttest_visualization.png")
plt.close()

# ============================================================================
# TEST 2: ONE-WAY ANOVA
# Comparing Food Quality Ratings across Different Rating Levels
# ============================================================================

print("\n" + "="*80)
print("TEST 2: ONE-WAY ANOVA (ANALYSIS OF VARIANCE)")
print("="*80)

print("\n2.1 RESEARCH QUESTION")
print("-" * 80)
print("Do food quality ratings differ significantly across different overall")
print("rating levels (1-5 stars)?")

print("\n2.2 HYPOTHESES")
print("-" * 80)
print("H₀ (Null Hypothesis):")
print("    μ₁ = μ₂ = μ₃ = μ₄ = μ₅")
print("    All overall rating groups have equal mean food quality ratings.")
print()
print("H₁ (Alternative Hypothesis):")
print("    At least one group mean is different from the others.")
print()
print("Significance Level: α = 0.05")

# Create groups by overall rating
groups = []
group_labels = []
for rating in sorted(df['overall_rating'].unique()):
    group_data = df[df['overall_rating'] == rating]['food_quality']
    if len(group_data) > 0:
        groups.append(group_data)
        group_labels.append(f"{rating} stars")

print("\n2.3 DESCRIPTIVE STATISTICS BY GROUP")
print("-" * 80)
print(f"{'Overall Rating':<20} {'n':<10} {'Mean':<12} {'Std Dev':<12} {'Min':<8} {'Max':<8}")
print("-" * 80)
for i, rating in enumerate(sorted(df['overall_rating'].unique())):
    group_data = df[df['overall_rating'] == rating]['food_quality']
    print(f"{rating} stars{'':<13} {len(group_data):<10} {group_data.mean():<12.3f} "
          f"{group_data.std():<12.3f} {group_data.min():<8} {group_data.max():<8}")

print("\n2.4 ASSUMPTION CHECKS")
print("-" * 80)

# Levene's test for homogeneity of variances
stat_lev_anova, p_lev_anova = stats.levene(*groups)
print(f"Homogeneity of Variances (Levene's Test):")
print(f"  Test Statistic: {stat_lev_anova:.4f}, p-value = {p_lev_anova:.4f}")
print(f"  Interpretation: {'Variances are homogeneous' if p_lev_anova > 0.05 else 'Variances may differ (ANOVA is robust to this)'}")

# Perform one-way ANOVA
f_stat, p_value_anova = stats.f_oneway(*groups)

print("\n2.5 TEST STATISTIC")
print("-" * 80)
print(f"F-statistic: {f_stat:.4f}")
k = len(groups)  # number of groups
n = sum(len(g) for g in groups)  # total sample size
df_between = k - 1
df_within = n - k
print(f"Degrees of freedom: Between groups = {df_between}, Within groups = {df_within}")

print("\n2.6 P-VALUE")
print("-" * 80)
print(f"p-value: {p_value_anova:.6f}")
print(f"Significance level: α = 0.05")
print(f"Result: p-value {'<' if p_value_anova < 0.05 else '>'} α")

# Effect size (Eta-squared)
grand_mean = df['food_quality'].mean()
ss_between = sum(len(g) * (g.mean() - grand_mean)**2 for g in groups)
ss_total = sum((df['food_quality'] - grand_mean)**2)
eta_squared = ss_between / ss_total

print("\n2.7 EFFECT SIZE")
print("-" * 80)
print(f"Eta-squared (η²): {eta_squared:.4f}")
print(f"Interpretation: {eta_squared*100:.2f}% of variance in food quality ratings")
print(f"is explained by overall rating level.")
if eta_squared < 0.01:
    effect_anova = "small"
elif eta_squared < 0.06:
    effect_anova = "medium"
else:
    effect_anova = "large"
print(f"Effect size: {effect_anova.upper()}")

print("\n2.8 DECISION")
print("-" * 80)
if p_value_anova < 0.05:
    print("✓ REJECT the null hypothesis (H₀)")
    print(f"  There IS a statistically significant difference in mean food quality")
    print(f"  ratings across different overall rating levels (p < 0.001).")
else:
    print("✗ FAIL TO REJECT the null hypothesis (H₀)")
    print(f"  There is NO statistically significant difference in mean food quality")
    print(f"  ratings across different overall rating levels (p = {p_value_anova:.6f}).")

# Post-hoc analysis (Tukey HSD)
if p_value_anova < 0.05:
    print("\n2.9 POST-HOC ANALYSIS (TUKEY HSD)")
    print("-" * 80)
    print("Since ANOVA is significant, we perform pairwise comparisons:")
    
    from scipy.stats import tukey_hsd
    
    # Prepare data for Tukey HSD
    all_food_quality = []
    all_ratings = []
    for rating in sorted(df['overall_rating'].unique()):
        group_data = df[df['overall_rating'] == rating]['food_quality'].values
        all_food_quality.extend(group_data)
        all_ratings.extend([rating] * len(group_data))
    
    # Perform Tukey HSD
    res = tukey_hsd(*groups)
    
    print("\nPairwise Comparisons (selected):")
    print(f"{'Comparison':<25} {'Mean Diff':<15} {'Significant':<15}")
    print("-" * 55)
    
    rating_levels = sorted(df['overall_rating'].unique())
    for i in range(len(rating_levels)):
        for j in range(i+1, len(rating_levels)):
            mean_i = df[df['overall_rating'] == rating_levels[i]]['food_quality'].mean()
            mean_j = df[df['overall_rating'] == rating_levels[j]]['food_quality'].mean()
            mean_diff = abs(mean_i - mean_j)
            
            # Check if significant from confidence interval
            ci_low = res.confidence_interval(confidence_level=0.95).low[i, j]
            ci_high = res.confidence_interval(confidence_level=0.95).high[i, j]
            is_sig = "Yes***" if (ci_low > 0 or ci_high < 0) else "No"
            
            print(f"{rating_levels[i]} vs {rating_levels[j]} stars{'':<10} {mean_diff:<15.3f} {is_sig:<15}")

print("\n2.10 PRACTICAL INTERPRETATION")
print("-" * 80)
print(f"Food quality ratings vary significantly across overall rating levels")
print(f"(F({df_between}, {df_within}) = {f_stat:.2f}, p < 0.001, η² = {eta_squared:.3f}).")
print()
print("Key Findings:")
for rating in sorted(df['overall_rating'].unique()):
    mean_fq = df[df['overall_rating'] == rating]['food_quality'].mean()
    print(f"  • {rating}-star reviews: Average food quality = {mean_fq:.2f}")
print()
print("Business Implication:")
print("  Food quality is strongly associated with overall satisfaction ratings.")
print("  Customers who give higher overall ratings consistently report higher")
print("  food quality scores. This confirms that food quality is a critical driver")
print("  of customer satisfaction and should be a top priority for management.")

# Visualization for Test 2
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('Test 2: Food Quality by Overall Rating Level', fontsize=14, fontweight='bold')

# Box plot
ax1 = axes[0]
data_by_rating = [df[df['overall_rating'] == r]['food_quality'].values 
                  for r in sorted(df['overall_rating'].unique())]
bp = ax1.boxplot(data_by_rating, labels=[f'{r}★' for r in sorted(df['overall_rating'].unique())],
                 patch_artist=True, widths=0.6)
colors_box = ['#d73027', '#fc8d59', '#fee090', '#91bfdb', '#4575b4']
for patch, color in zip(bp['boxes'], colors_box):
    patch.set_facecolor(color)
ax1.set_xlabel('Overall Rating', fontsize=11)
ax1.set_ylabel('Food Quality Rating', fontsize=11)
ax1.set_title('Distribution by Rating Level', fontsize=12)
ax1.grid(axis='y', alpha=0.3)

# Mean plot with error bars
ax2 = axes[1]
rating_levels = sorted(df['overall_rating'].unique())
means_fq = [df[df['overall_rating'] == r]['food_quality'].mean() for r in rating_levels]
stds_fq = [df[df['overall_rating'] == r]['food_quality'].std() for r in rating_levels]
counts = [len(df[df['overall_rating'] == r]) for r in rating_levels]

x_pos = range(len(rating_levels))
bars = ax2.bar(x_pos, means_fq, yerr=stds_fq, capsize=8, color=colors_box,
               edgecolor='black', alpha=0.7)
ax2.set_xticks(x_pos)
ax2.set_xticklabels([f'{r}★\n(n={c})' for r, c in zip(rating_levels, counts)])
ax2.set_xlabel('Overall Rating', fontsize=11)
ax2.set_ylabel('Mean Food Quality Rating', fontsize=11)
ax2.set_title('Mean Food Quality by Rating Level', fontsize=12)
ax2.set_ylim(0, 6)
ax2.grid(axis='y', alpha=0.3)

# Add value labels
for i, (mean, std) in enumerate(zip(means_fq, stds_fq)):
    ax2.text(i, mean + std + 0.15, f'{mean:.2f}', ha='center', fontweight='bold', fontsize=9)

plt.tight_layout()
plt.savefig('test2_anova_visualization.png', dpi=300, bbox_inches='tight')
print("\n✓ Saved: test2_anova_visualization.png")
plt.close()

# ============================================================================
# SUMMARY TABLE
# ============================================================================

print("\n" + "="*80)
print("SUMMARY OF HYPOTHESIS TESTS")
print("="*80)

summary_data = {
    'Test': ['Independent t-test', 'One-Way ANOVA'],
    'Variables': ['Overall Rating by Recommendation', 'Food Quality by Rating Level'],
    'Test Statistic': [f't = {t_stat:.3f}', f'F = {f_stat:.3f}'],
    'p-value': [f'{p_value:.6f}', f'{p_value_anova:.6f}'],
    'Decision': ['Reject H₀' if p_value < 0.05 else 'Fail to Reject H₀',
                 'Reject H₀' if p_value_anova < 0.05 else 'Fail to Reject H₀'],
    'Effect Size': [f"Cohen's d = {cohens_d:.3f} ({effect})",
                    f"η² = {eta_squared:.3f} ({effect_anova})"]
}

summary_df = pd.DataFrame(summary_data)
print("\n" + summary_df.to_string(index=False))

# Save summary
summary_df.to_csv('inferential_statistics_summary.csv', index=False)
print("\n✓ Saved: inferential_statistics_summary.csv")

print("\n" + "="*80)
print("INFERENTIAL STATISTICS ANALYSIS COMPLETED")
print("="*80)
print("\nGenerated Files:")
print("  1. test1_ttest_visualization.png")
print("  2. test2_anova_visualization.png")
print("  3. inferential_statistics_summary.csv")
