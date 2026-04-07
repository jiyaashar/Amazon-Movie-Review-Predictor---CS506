"""
CS506 Midterm - Data Exploration & Model Evaluation Plots
Run: python visualize.py (with train.csv in same directory)
Saves all plots to plots/ directory
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, confusion_matrix
from sklearn.linear_model import Ridge
from scipy.sparse import hstack, csr_matrix
import warnings
import os
warnings.filterwarnings("ignore")

os.makedirs("plots", exist_ok=True)

print("Loading data...")
df = pd.read_csv("train.csv")
labeled = df[df["Score"].notna()].copy()
labeled["Summary"] = labeled["Summary"].fillna("")
labeled["Text"] = labeled["Text"].fillna("")
y = labeled["Score"].values

# --- 1. Score Distribution ---
print("1. Score distribution...")
fig, ax = plt.subplots(figsize=(8, 5))
counts = labeled["Score"].value_counts().sort_index()
colors = ["#e74c3c", "#e67e22", "#f1c40f", "#2ecc71", "#27ae60"]
counts.plot(kind="bar", color=colors, edgecolor="black", ax=ax)
ax.set_title("Distribution of Review Scores", fontsize=14, fontweight="bold")
ax.set_xlabel("Score (Stars)")
ax.set_ylabel("Count")
for i, v in enumerate(counts.values):
    ax.text(i, v + 500, f"{v:,}\n({v/len(labeled)*100:.1f}%)", ha="center", fontsize=9)
ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
plt.tight_layout()
plt.savefig("plots/1_score_distribution.png", dpi=150)
plt.close()

# --- 2. Text Length vs Score ---
print("2. Text length by score...")
labeled["text_len"] = labeled["Text"].str.len()
fig, ax = plt.subplots(figsize=(8, 5))
labeled.boxplot(column="text_len", by="Score", ax=ax, showfliers=False)
ax.set_title("Review Text Length by Score", fontsize=14, fontweight="bold")
ax.set_xlabel("Score")
ax.set_ylabel("Character Count")
plt.suptitle("")
plt.tight_layout()
plt.savefig("plots/2_text_length_by_score.png", dpi=150)
plt.close()

# --- 3. User Bias Distribution ---
print("3. User bias...")
user_avgs = labeled.groupby("UserId")["Score"].mean()
fig, ax = plt.subplots(figsize=(8, 5))
ax.hist(user_avgs, bins=50, color="#3498db", edgecolor="black", alpha=0.8)
ax.axvline(user_avgs.mean(), color="red", linestyle="--", label=f"Mean: {user_avgs.mean():.2f}")
ax.set_title("Distribution of User Average Scores", fontsize=14, fontweight="bold")
ax.set_xlabel("Average Score Given by User")
ax.set_ylabel("Number of Users")
ax.legend()
plt.tight_layout()
plt.savefig("plots/3_user_bias.png", dpi=150)
plt.close()

# --- 4. Product Bias Distribution ---
print("4. Product bias...")
product_avgs = labeled.groupby("ProductId")["Score"].mean()
fig, ax = plt.subplots(figsize=(8, 5))
ax.hist(product_avgs, bins=50, color="#9b59b6", edgecolor="black", alpha=0.8)
ax.axvline(product_avgs.mean(), color="red", linestyle="--", label=f"Mean: {product_avgs.mean():.2f}")
ax.set_title("Distribution of Product Average Scores", fontsize=14, fontweight="bold")
ax.set_xlabel("Average Score for Product")
ax.set_ylabel("Number of Products")
ax.legend()
plt.tight_layout()
plt.savefig("plots/4_product_bias.png", dpi=150)
plt.close()

# --- 5. Helpfulness vs Score ---
print("5. Helpfulness by score...")
labeled["help_ratio"] = np.where(
    labeled["HelpfulnessDenominator"] > 0,
    labeled["HelpfulnessNumerator"] / labeled["HelpfulnessDenominator"], np.nan)
fig, ax = plt.subplots(figsize=(8, 5))
labeled[labeled["help_ratio"].notna()].boxplot(column="help_ratio", by="Score", ax=ax, showfliers=False)
ax.set_title("Helpfulness Ratio by Score", fontsize=14, fontweight="bold")
ax.set_xlabel("Score")
ax.set_ylabel("Helpfulness Ratio")
plt.suptitle("")
plt.tight_layout()
plt.savefig("plots/5_helpfulness_by_score.png", dpi=150)
plt.close()

# --- 6. LSA 2D Projection ---
print("6. LSA projection (10K sample)...")
sample = labeled.sample(10000, random_state=42)
tfidf_vis = TfidfVectorizer(max_features=10000, ngram_range=(1,2), stop_words="english", sublinear_tf=True)
X_vis = tfidf_vis.fit_transform(sample["Summary"] + " " + sample["Text"])
svd = TruncatedSVD(n_components=2, random_state=42)
X_2d = svd.fit_transform(X_vis)

fig, ax = plt.subplots(figsize=(10, 7))
scatter = ax.scatter(X_2d[:, 0], X_2d[:, 1], c=sample["Score"].values, cmap="RdYlGn", alpha=0.4, s=8)
cbar = plt.colorbar(scatter, ax=ax)
cbar.set_label("Score")
ax.set_title("LSA 2D Projection of Reviews (colored by score)", fontsize=14, fontweight="bold")
ax.set_xlabel(f"Component 1 ({svd.explained_variance_ratio_[0]:.1%} variance)")
ax.set_ylabel(f"Component 2 ({svd.explained_variance_ratio_[1]:.1%} variance)")
plt.tight_layout()
plt.savefig("plots/6_lsa_projection.png", dpi=150)
plt.close()

# --- 7. Feature Ablation ---
print("7. Feature ablation study...")
labeled["ct"] = labeled["Summary"] + " " + labeled["Summary"] + " " + labeled["Summary"] + " " + labeled["Text"] + " " + labeled["Summary"]
global_mean = y.mean()
user_sum = labeled.groupby("UserId")["Score"].transform("sum")
user_count = labeled.groupby("UserId")["Score"].transform("count")
train_user_avg = np.where(user_count > 1, (user_sum - y) / (user_count - 1), global_mean)
product_sum = labeled.groupby("ProductId")["Score"].transform("sum")
product_count = labeled.groupby("ProductId")["Score"].transform("count")
train_product_avg = np.where(product_count > 1, (product_sum - y) / (product_count - 1), global_mean)
help_num = labeled["HelpfulnessNumerator"].fillna(0).values
help_den = labeled["HelpfulnessDenominator"].fillna(0).values
help_ratio_arr = np.where(help_den > 0, help_num / help_den, 0.0)

tr, va = train_test_split(range(len(y)), test_size=0.2, random_state=42, stratify=y.astype(int))
tfidf_abl = TfidfVectorizer(max_features=50000, ngram_range=(1,3), min_df=5, max_df=0.9, stop_words="english", sublinear_tf=True, dtype=np.float32)
X_tfidf_abl = tfidf_abl.fit_transform(labeled["ct"].values)

results = {}
model = Ridge(alpha=3)

model.fit(X_tfidf_abl[tr], y[tr])
results["TF-IDF only"] = np.sqrt(mean_squared_error(y[va], np.clip(model.predict(X_tfidf_abl[va]), 1, 5)))

s1 = StandardScaler()
n1 = s1.fit_transform(np.column_stack([train_user_avg, train_product_avg]))
X1 = hstack([X_tfidf_abl, csr_matrix(n1)], format="csr")
model.fit(X1[tr], y[tr])
results["+ User/Product bias"] = np.sqrt(mean_squared_error(y[va], np.clip(model.predict(X1[va]), 1, 5)))

s2 = StandardScaler()
n2 = s2.fit_transform(np.column_stack([train_user_avg, train_product_avg, help_ratio_arr, help_num, help_den]))
X2 = hstack([X_tfidf_abl, csr_matrix(n2)], format="csr")
model.fit(X2[tr], y[tr])
results["+ Helpfulness"] = np.sqrt(mean_squared_error(y[va], np.clip(model.predict(X2[va]), 1, 5)))

fig, ax = plt.subplots(figsize=(10, 4))
names = list(results.keys())
values = list(results.values())
bars = ax.barh(names, values, color=["#e74c3c", "#f39c12", "#2ecc71"], edgecolor="black")
for bar, v in zip(bars, values):
    ax.text(v + 0.002, bar.get_y() + bar.get_height()/2, f"{v:.4f}", va="center")
ax.set_xlabel("RMSE (lower is better)")
ax.set_title("Feature Ablation Study", fontsize=14, fontweight="bold")
ax.set_xlim(min(values) - 0.02, max(values) + 0.03)
plt.tight_layout()
plt.savefig("plots/7_ablation.png", dpi=150)
plt.close()

# --- 8. Model Progression ---
print("8. Model progression...")
model_results = {
    "Ridge (word TF-IDF)": 0.781,
    "Ridge (+ trigrams)": 0.753,
    "Ridge (+ all numeric)": 0.753,
    "Ridge + HistGBR stack": 0.693,
    "Prof benchmark": 0.553,
}
fig, ax = plt.subplots(figsize=(10, 5))
names = list(model_results.keys())
values = list(model_results.values())
colors = ["#bdc3c7", "#3498db", "#2980b9", "#27ae60", "#e74c3c"]
bars = ax.barh(names, values, color=colors, edgecolor="black")
for bar, v in zip(bars, values):
    ax.text(v + 0.005, bar.get_y() + bar.get_height()/2, f"{v:.3f}", va="center")
ax.set_xlabel("RMSE (lower is better)")
ax.set_title("Model Progression on Kaggle Public Leaderboard", fontsize=14, fontweight="bold")
ax.set_xlim(0.5, 0.85)
plt.tight_layout()
plt.savefig("plots/8_model_progression.png", dpi=150)
plt.close()

# --- 9. CV Stability ---
print("9. CV stability...")
cv_scores = {
    "Ridge word-only\n(0.756)": [0.75823, 0.75379, 0.75573, 0.75274, 0.76030],
    "Ridge + char TF-IDF\n(0.737)": [0.74226, 0.73343, 0.73645, 0.73165, 0.74028],
    "Ridge + HistGBR\n(0.693)": [0.70226, 0.69362, 0.68916, 0.69024, 0.69060],
}
fig, ax = plt.subplots(figsize=(8, 5))
bp = ax.boxplot(cv_scores.values(), positions=range(len(cv_scores)), widths=0.5, patch_artist=True)
for patch, color in zip(bp["boxes"], ["#3498db", "#2ecc71", "#e74c3c"]):
    patch.set_facecolor(color)
    patch.set_alpha(0.7)
ax.set_xticks(range(len(cv_scores)))
ax.set_xticklabels(cv_scores.keys())
ax.set_ylabel("RMSE")
ax.set_title("5-Fold Cross-Validation Stability", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("plots/9_cv_stability.png", dpi=150)
plt.close()

print("\nAll plots saved to plots/")
for f in sorted(os.listdir("plots")):
    print(f"  plots/{f}")
