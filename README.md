# Swadu Cafe Review Analytics Report

**Project Type:** Statistical Analysis & Data Science  
**Dataset:** `swadu_cafe_reviews.csv` (300 customer reviews)  
**Analysis Scope:** Data Preprocessing, Descriptive Analytics, Inferential Statistics  
**Tools:** Python, Pandas, NumPy, Matplotlib, Seaborn, SciPy, Scikit-learn

---

## Executive Summary

This report analyzes customer reviews for Swadu Cafe to identify what drives satisfaction and recommendation behavior.  
Across 300 reviews, the cafe performs positively overall (**mean rating = 3.83/5.0**) with a strong recommendation rate (**78.3%**).  

The analysis shows that:

- **Food quality is the strongest driver of overall rating**.
- **Service speed and value for money** are also highly influential.
- **Recommendation behavior is strongly tied to overall satisfaction**.
- **Bill amount has negligible correlation** with overall rating.

Inferential testing confirms statistically significant group differences with large practical effect sizes.

---

## 1) Data & Methodology

### 1.1 Dataset Overview
The original dataset contains 11 fields:

1. `student_name`
2. `phone_number`
3. `visit_date`
4. `item_ordered`
5. `bill_amount_inr`
6. `overall_rating`
7. `food_quality`
8. `value_for_money`
9. `service_speed`
10. `review_comment`
11. `would_recommend`

### 1.2 Preprocessing Performed

- Parsed date values (`visit_date`) to datetime.
- Encoded recommendation flag (`would_recommend`: Yes/No → 1/0).
- Added engineered fields:
  - `day_of_week`
  - `week_number`
  - `day_of_month`
  - `service_quality_score` = average(`food_quality`, `value_for_money`, `service_speed`)
- Generated scaled datasets:
  - Standard scaling (z-score)
  - Min-Max scaling (0–1)

### 1.3 Produced Artifacts

- Cleaned data:
  - `swadu_cafe_reviews_processed.csv`
  - `swadu_cafe_reviews_scaled_standard.csv`
  - `swadu_cafe_reviews_scaled_minmax.csv`
- Summaries:
  - `descriptive_statistics_summary.csv`
  - `inferential_statistics_summary.csv`
- Visual outputs:
  - `distribution_plots.png`
  - `correlation_heatmap.png`
  - `boxplots_ratings.png`
  - `scatter_bill_vs_rating.png`
  - `test1_ttest_visualization.png`
  - `test2_anova_visualization.png`

---

## 2) Descriptive Findings

### 2.1 Core Metrics Snapshot

| Variable | Mean | Median | Std Dev | Min | Max | Skewness |
|---|---:|---:|---:|---:|---:|---:|
| bill_amount_inr | 98.38 | 90.00 | 33.95 | 15 | 170 | 0.02 |
| overall_rating | 3.83 | 4.00 | 1.04 | 1 | 5 | -0.82 |
| food_quality | 3.82 | 4.00 | 1.11 | 1 | 5 | -0.74 |
| value_for_money | 3.73 | 4.00 | 1.07 | 1 | 5 | -0.55 |
| service_speed | 3.72 | 4.00 | 1.11 | 1 | 5 | -0.59 |

**Interpretation:**
- Median ratings of 4 across quality dimensions indicate generally positive customer sentiment.
- Negative skewness in rating-related variables indicates concentration toward higher ratings.
- Billing distribution is almost symmetric and does not show strong rating-linked bias.

---

## 3) Visual Analysis

### 3.1 Distribution Overview

![Distribution Plots](distribution_plots.png)

**Generated insights:**
- Rating dimensions are left-skewed (higher-end concentration), consistent with a favorable customer experience.
- The 4-star region appears as a central quality threshold.
- Extreme low ratings exist but are relatively infrequent.

---

### 3.2 Correlation Structure

![Correlation Heatmap](correlation_heatmap.png)

**Generated insights:**
- Strong positive correlations with overall rating:
  - `food_quality` (strongest)
  - `service_speed`
  - `value_for_money`
- Very weak relationship between `bill_amount_inr` and `overall_rating`.
- Operational quality variables move together, suggesting consistent customer-perceived experience dimensions.

---

### 3.3 Ratings Spread by Dimension

![Rating Boxplots](boxplots_ratings.png)

**Generated insights:**
- Rating variability is moderate with a concentration in 3–5 range.
- Lower whiskers indicate occasional poor experiences, but central tendency remains strong.
- Food quality shows clearer upper-end concentration than other dimensions.

---

### 3.4 Spending vs Satisfaction

![Bill Amount vs Overall Rating](scatter_bill_vs_rating.png)

**Generated insights:**
- No meaningful trend between bill amount and overall rating.
- Satisfaction appears to be quality-driven rather than price-driven.
- Both low and high bills can result in high or low ratings, depending on execution quality.

---

## 4) Inferential Analysis

### 4.1 Test A — Independent Samples t-test  
**Question:** Do recommenders and non-recommenders differ in overall rating?

From `inferential_statistics_summary.csv`:

- **Test statistic:** `t = 9.573`
- **p-value:** `0.000000`
- **Decision:** Reject H₀
- **Effect size:** `Cohen's d = 1.702` (large)

![T-test Visualization](test1_ttest_visualization.png)

**Conclusion:**  
Customers who recommend the cafe rate it significantly higher than those who do not. The effect size is large, indicating strong practical significance.

---

### 4.2 Test B — One-Way ANOVA  
**Question:** Does food quality differ across overall rating levels?

From `inferential_statistics_summary.csv`:

- **Test statistic:** `F = 195.061`
- **p-value:** `0.000000`
- **Decision:** Reject H₀
- **Effect size:** `η² = 0.726` (large)

![ANOVA Visualization](test2_anova_visualization.png)

**Conclusion:**  
Food quality differs significantly across rating groups and explains a large share of variance in overall ratings.

---

## 5) Business Insights (Generated)

1. **Food quality is the primary lever.**  
   Improvements here likely produce the highest gain in overall ratings and recommendation intent.

2. **Service speed and value should be managed as co-drivers.**  
   These variables are strongly tied to satisfaction and should be monitored with food quality under one quality program.

3. **Price is not the central satisfaction factor.**  
   Since bill amount is weakly related to ratings, experience execution matters more than spend level.

4. **Recommendation behavior can be predicted via rating thresholds.**  
   Lifting more customers into the 4–5 star band should materially increase recommendation rates.

5. **Operational consistency is key.**  
   Variability at lower tails suggests occasional service failures; reducing these failures can improve brand reliability.

---

## 6) Recommended Action Plan

### Immediate (0–30 days)
- Introduce a **daily food quality checklist** for consistency.
- Track **service speed SLA** during peak hours.
- Flag and review all 1–2 star feedback within 24 hours.

### Short Term (1–3 months)
- Build a **rating driver dashboard** with weekly trend alerts.
- Run targeted interventions on shifts/items linked to low ratings.
- Pilot feedback-loop scripts for front-of-house teams.

### Medium Term (3–6 months)
- Standardize best-performing preparation/service workflows.
- Implement quality scorecards at team and shift level.
- Re-test with the same inferential framework to measure lift.

---

## 7) Reproducibility

Install dependencies:
```bash
pip install -r requirements.txt
```

Run analysis pipeline:
```bash
python data_preprocessing.py
python descriptive_eda.py
python inferential_statistics.py
```

---

## 8) Repository Structure

```text
stats-project/
├── README.md
├── requirements.txt
├── swadu_cafe_reviews.csv
├── data_preprocessing.py
├── descriptive_eda.py
├── inferential_statistics.py
├── swadu_cafe_reviews_processed.csv
├── swadu_cafe_reviews_scaled_standard.csv
├── swadu_cafe_reviews_scaled_minmax.csv
├── descriptive_statistics_summary.csv
├── inferential_statistics_summary.csv
├── distribution_plots.png
├── correlation_heatmap.png
├── boxplots_ratings.png
├── scatter_bill_vs_rating.png
├── test1_ttest_visualization.png
└── test2_anova_visualization.png
```

---

## 9) Final Conclusion

Swadu Cafe is positioned positively with customers, but the path to stronger advocacy is clear:  
**prioritize food quality consistency, support it with service speed and value delivery, and systematically reduce low-end experience failures.**  

Both descriptive and inferential evidence point to these factors as the most impactful strategy for moving overall ratings and recommendation outcomes upward.