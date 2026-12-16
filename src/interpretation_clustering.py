import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import chi2_contingency
from sklearn.tree import DecisionTreeClassifier, export_text

# 1. Chargement et séparation des 7 dimensions
CSV_PATH = "data/kprototypes_clusters_paris.csv"
CLUSTER_COL = "cluster"

df = pd.read_csv(CSV_PATH)
features = [c for c in df.columns if c != CLUSTER_COL]
num_cols = df[features].select_dtypes(include="number").columns.tolist()
cat_cols = [c for c in features if c not in num_cols]

print(f"Dimensions détectées ({len(features)}) : {len(num_cols)} numériques, {len(cat_cols)} catégorielles\n")

# 2. Effectifs et poids de chaque cluster
effectifs = (
    df[CLUSTER_COL]
    .value_counts()
    .sort_index()
    .rename("effectif")
    .to_frame()
)
effectifs["part_%"] = (effectifs["effectif"] / len(df) * 100).round(2)
print("=== 1. TAILLE DES CLUSTERS ===")
print(effectifs, "\n")

# 3. Profil des variables numériques (Médiane, Q25-Q75, Moyenne)
print("=== 2. PROFIL NUMÉRIQUE PAR CLUSTER (vs GLOBAL) ===")
for col in num_cols:
    stats = df.groupby(CLUSTER_COL)[col].agg(
        moyenne="mean",
        mediane="median",
        q25=lambda s: s.quantile(0.25),
        q75=lambda s: s.quantile(0.75),
    )
    stats.loc["GLOBAL"] = [
        df[col].mean(),
        df[col].median(),
        df[col].quantile(0.25),
        df[col].quantile(0.75),
    ]
    print(f"\n-- {col} --")
    print(stats.round(2))

# 4. Profil des variables catégorielles (% par cluster et Lift)
print("\n=== 3. PROFIL CATÉGORIEL : PARTS (%) ET LIFT ===")
for col in cat_cols:
    pct_cluster = pd.crosstab(df[CLUSTER_COL], df[col], normalize="index") * 100
    pct_global = df[col].value_counts(normalize=True) * 100
    lift = pct_cluster.div(pct_global, axis=1)

    print(f"\n-- {col} (Part % dans le cluster | Lift vs Global) --")
    resume = pd.DataFrame(index=pct_cluster.index)
    for cl in pct_cluster.index:
        top_mod = lift.loc[cl].idxmax()
        resume.loc[cl, "modalite_la_plus_specifique"] = top_mod
        resume.loc[cl, "part_cluster_%"] = round(pct_cluster.loc[cl, top_mod], 1)
        resume.loc[cl, "part_globale_%"] = round(pct_global[top_mod], 1)
        resume.loc[cl, "lift"] = round(lift.loc[cl, top_mod], 2)
    print(resume)

# 5. Pouvoir discriminant de chacune des 7 dimensions
scores = []
n = len(df)
for col in num_cols:
    # Rapport de corrélation Eta² (variance inter-clusters / variance totale)
    ss_total = ((df[col] - df[col].mean()) ** 2).sum()
    ss_between = sum(
        len(g) * (g[col].mean() - df[col].mean()) ** 2
        for _, g in df.groupby(CLUSTER_COL)
    )
    eta2 = ss_between / ss_total if ss_total > 0 else 0.0
    scores.append({"variable": col, "type": "numérique", "metrique": "Eta²", "score": round(eta2, 3)})

for col in cat_cols:
    # V de Cramér (0 = aucun lien, 1 = séparation parfaite)
    ct = pd.crosstab(df[CLUSTER_COL], df[col])
    chi2 = chi2_contingency(ct)[0]
    r, k = ct.shape
    v_cramer = np.sqrt(chi2 / (n * (min(r - 1, k - 1))))
    scores.append({"variable": col, "type": "catégorielle", "metrique": "V de Cramér", "score": round(v_cramer, 3)})

print("\n=== 4. HIÉRARCHIE DES VARIABLES STRUCTURANTES ===")
print(pd.DataFrame(scores).sort_values("score", ascending=False).to_string(index=False))

# 6. Arbre de décision interprétable (Surrogate Tree en 7D)
X_encoded = pd.get_dummies(df[features], drop_first=False)
tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=0.02, random_state=42)
tree.fit(X_encoded, df[CLUSTER_COL])

print(f"\n=== 5. RÈGLES LOGIQUES DES CLUSTERS (Fidélité arbre : {tree.score(X_encoded, df[CLUSTER_COL]):.1%}) ===")
print(export_text(tree, feature_names=list(X_encoded.columns)))

# 7. Visualisation synthétique (Boxplots numériques + Heatmap catégorielle)
fig, axes = plt.subplots(1, len(num_cols) + 1, figsize=(6 * (len(num_cols) + 1), 5))

for i, col in enumerate(num_cols):
    sns.boxplot(data=df, x=CLUSTER_COL, y=col, ax=axes[i], showfliers=False)
    axes[i].axhline(df[col].median(), color="red", linestyle="--", label="Médiane globale")
    axes[i].set_title(f"Distribution : {col}")
    axes[i].legend()

# Heatmap des modalités les plus discriminantes (toutes variables confondues)
mat_cat = pd.concat(
    [pd.crosstab(df[CLUSTER_COL], df[col], normalize="index") * 100 for col in cat_cols],
    axis=1,
)
# Sélectionne les 12 modalités qui varient le plus entre clusters
top_cols = mat_cat.std().sort_values(ascending=False).head(12).index
sns.heatmap(mat_cat[top_cols].T, annot=True, fmt=".0f", cmap="YlGnBu", ax=axes[-1])
axes[-1].set_title("Part (%) des modalités clés par cluster")

plt.tight_layout()
plt.show()