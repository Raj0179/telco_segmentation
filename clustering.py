"""Customer segmentation of the Telco Customer Churn data (K-Prototypes and comparisons).

Run once:  python clustering.py
Outputs are written to results/ and read by the Streamlit app (app.py).
"""
from pathlib import Path

import kmedoids
import numpy as np
import pandas as pd
from kmodes.kmodes import KModes
from kmodes.kprototypes import KPrototypes
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from data_utils import CAT, NUM, load_data

ROOT = Path(__file__).parent
OUT = ROOT / "results"
SEED = 42
K_RANGE = range(2, 9)
GAMMA = 0.5  # kmodes default for z-scored data: 0.5 x mean std = 0.5

def relabel(labels):
    """Number clusters 1..k from the largest to the smallest."""
    order = pd.Series(labels).value_counts().index
    return pd.Series(labels).map({old: i + 1 for i, old in enumerate(order)}).to_numpy()


def huang_matrix(Z, C, gamma):
    """Pairwise Huang dissimilarity: squared Euclidean + gamma x mismatches."""
    Z = Z.astype(np.float32)
    sq = (Z ** 2).sum(1)
    D = sq[:, None] + sq[None, :] - 2 * Z @ Z.T
    np.maximum(D, 0, out=D)
    for j in range(C.shape[1]):
        D += np.float32(gamma) * (C[:, j][:, None] != C[:, j][None, :])
    np.fill_diagonal(D, 0)
    return D


def gower_matrix(X_num, C):
    """Gower distance: range-scaled absolute difference and simple matching."""
    R = ((X_num - X_num.min(0)) / np.ptp(X_num, axis=0)).astype(np.float32)
    D = np.zeros((len(R), len(R)), dtype=np.float32)
    for j in range(R.shape[1]):
        D += np.abs(R[:, j][:, None] - R[:, j][None, :])
    for j in range(C.shape[1]):
        D += C[:, j][:, None] != C[:, j][None, :]
    D /= R.shape[1] + C.shape[1]
    return D


def fit_kproto(X, cat_idx, k, gamma, n_init=10):
    model = KPrototypes(n_clusters=k, gamma=gamma, init="Cao" if n_init == 1 else "Huang",
                        n_init=n_init, random_state=SEED, n_jobs=-1)
    labels = model.fit_predict(X, categorical=cat_idx)
    return relabel(labels), model.cost_


def main():
    OUT.mkdir(exist_ok=True)
    df = load_data()
    Z = StandardScaler().fit_transform(df[NUM])  # population std, as in the lecture
    C = np.column_stack([pd.factorize(df[c])[0] for c in CAT])
    X = np.column_stack([Z.astype(object), df[CAT].to_numpy(dtype=object)])
    cat_idx = list(range(len(NUM), len(NUM) + len(CAT)))

    D = huang_matrix(Z, C, GAMMA)
    assign = pd.DataFrame({"customerID": df["customerID"]})
    metrics = []
    for k in K_RANGE:
        labels, cost = fit_kproto(X, cat_idx, k, GAMMA)
        assign[f"k{k}"] = labels
        sil = silhouette_score(D, labels, metric="precomputed")
        metrics.append({"k": k, "cost": cost, "silhouette": sil,
                        "smallest_cluster": np.bincount(labels)[1:].min()})
        print(metrics[-1], flush=True)
    assign.to_csv(OUT / "assignments.csv", index=False)
    pd.DataFrame(metrics).to_csv(OUT / "k_selection.csv", index=False)

    base = assign["k3"].to_numpy()

    # Sensitivity to gamma at k = 3. Each silhouette uses the distance for its own gamma.
    rows = []
    for g in [0.1, 0.25, 0.5, 1.0, 2.0]:
        if g == GAMMA:
            labels = base
        else:
            labels, _ = fit_kproto(X, cat_idx, 3, g)
        Dg = huang_matrix(Z, C, g)
        rows.append({"gamma": g, "silhouette": silhouette_score(Dg, labels, metric="precomputed"),
                     "ari_vs_gamma_0.5": adjusted_rand_score(base, labels),
                     "sizes": " / ".join(map(str, np.bincount(labels)[1:]))})
        print(rows[-1], flush=True)
        del Dg
    pd.DataFrame(rows).to_csv(OUT / "gamma_sensitivity.csv", index=False)
    del D

    # The other K-family methods at k = 3, all scored on the same Gower distance.
    G = gower_matrix(df[NUM].to_numpy(float), C)
    methods = {
        "K-Prototypes": ("Mixed (all 19)", base),
        "K-Means": ("Numeric only (3)",
                    KMeans(3, n_init=10, random_state=SEED).fit_predict(Z)),
        "K-Modes": ("Categorical only (16)",
                    KModes(3, init="Huang", n_init=10, random_state=SEED,
                           n_jobs=-1).fit_predict(df[CAT].to_numpy(dtype=object))),
        "K-Medoids + Gower": ("Mixed (all 19)",
                              kmedoids.fasterpam(G, 3, random_state=SEED, n_cpu=1).labels),
    }
    rows = []
    for name, (feats, labels) in methods.items():
        labels = relabel(np.asarray(labels))
        assign[name] = labels
        churn = df.groupby(labels)["Churn"].apply(lambda s: (s == "Yes").mean())
        rows.append({"method": name, "features": feats,
                     "silhouette_gower": silhouette_score(G, labels, metric="precomputed"),
                     "ari_vs_kprototypes": adjusted_rand_score(base, labels),
                     "sizes": " / ".join(map(str, np.bincount(labels)[1:])),
                     "churn_by_cluster": " / ".join(f"{v:.1%}" for v in churn)})
        print(rows[-1], flush=True)
    assign.to_csv(OUT / "assignments.csv", index=False)
    pd.DataFrame(rows).to_csv(OUT / "method_comparison.csv", index=False)


if __name__ == "__main__":
    main()
