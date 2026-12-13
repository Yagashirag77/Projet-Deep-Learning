"""OLV-6 — figures de la validation régionale (lit outputs/validation_regionale/resultats/)."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import validation_regionale as vr  # noqa: E402

R, F = vr.OUT / "resultats", vr.OUT / "figures"
F.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#b5b4ae", "text.color": "#222",
                     "axes.labelcolor": "#444", "xtick.color": "#444", "ytick.color": "#444"})
M = [("deux_dates", "Siamese v2 (2 dates)", "#2a78d6", "o"), ("combine", "Siamese combiné", "#1baf7a", "D"),
     ("mlr_logistique", "Rég. logistique (recalage)", "#4a3aa7", "^"), ("mlra_logistique", "Rég. logistique (recalage + aug. forte)", "#eb6834", "s")]
d = pd.read_csv(R / "par_region.csv"); t = vr.table(vr.D)

# 1. régions + AP par région
fig, (a, b) = plt.subplots(1, 2, figsize=(10.2, 3.35), gridspec_kw={"width_ratios": [1, 1.35]}, layout="constrained")
gris = ["#d9d8d2", "#c3c2bb", "#e6e5e0", "#cfcec7", "#b9b8b0"]
for k in range(5):
    q = t[t.region == k]; a.scatter(q.x / 1000, q.y / 1000, s=.35, color=gris[k], linewidths=0, rasterized=True)
p = t[t.target == 1]; a.scatter(p.x / 1000, p.y / 1000, s=2.2, color="#c0392b", linewidths=0, rasterized=True)
for k in range(5):
    q = t[t.region == k]
    a.text(q.x.mean() / 1000, q.y.mean() / 1000, str(k), fontsize=15, weight="bold", ha="center", va="center", color="#222",
           bbox=dict(boxstyle="circle,pad=.18", fc="white", ec="#888", lw=.6))
a.set_aspect("equal"); a.set(xlabel="Est (km)", ylabel="Nord (km)", title="5 régions ; couronnes disparues en rouge"); a.title.set_fontsize(9.5)
for i, (v, n, c, m) in enumerate(M):
    q = d[d.variante == v].set_index("region").loc[range(5)]; x = np.arange(5) + (i - 1.5) * .17
    b.vlines(x, q.ic_bas, q.ic_haut, color=c, lw=1.4, alpha=.45); b.plot(x, q.ap_test, m, color=c, ms=6.5, mec="white", mew=.7, label=n)
prev = d[d.variante == "deux_dates"].set_index("region").loc[range(5)].prevalence
for k in range(5):
    b.hlines(prev[k], k - .38, k + .38, color="#777", lw=1, ls=":")
b.text(1, prev[1] + .015, "hasard", fontsize=7.5, color="#666", ha="center")
eff = pd.read_csv(R / "effectifs_test.csv").query("tache=='disparition'").set_index("region")
b.set_xticks(range(5), [f"Région {k}\n{eff.positifs[k]} disparues\n{eff.blocs_avec_positifs[k]} blocs" for k in range(5)], fontsize=8)
b.set(ylabel="AP au test (IC 95 % par blocs)", ylim=(0, 1.13), title="Chaque région est testée par des modèles qui ne l'ont jamais vue"); b.title.set_fontsize(9.5)
b.grid(axis="y", color="#ecebe6", lw=.7); b.set_axisbelow(True); b.legend(frameon=False, fontsize=8, loc="upper center", ncol=2)
fig.savefig(F / "regions_ap.png", dpi=220); plt.close(fig)

# 2. robustesse : AP et nombre d'alertes au seuil gelé
r = pd.read_csv(R / "robustesse.csv"); P = [("reference", "référence"), ("2021 plus claire (x1,2)", "plus claire ×1,2"), ("contraste 2021 x0,7", "contraste ×0,7"),
                                            ("2021 plus sombre (x0,8)", "plus sombre ×0,8"), ("ombre portee sur 2021", "ombre portée")]
fig, ax = plt.subplots(1, 2, figsize=(10.2, 2.9), layout="constrained", sharey=True)
for j, (col, titre) in enumerate((("ap", "AP (moyenne des 5 régions)"), ("b5_alertes", "Alertes au seuil gelé pour un budget de 5 %"))):
    for i, (v, n, c, m) in enumerate(M):
        q = r[r.variante == v].set_index("perturbation").loc[[x for x, _ in P]]
        ax[j].plot(q[col], np.arange(5)[::-1] - (i - 1.5) * .16, m, color=c, ms=6.5, mec="white", mew=.7, label=n)
    ax[j].set_yticks(range(5)[::-1], [y for _, y in P]); ax[j].set_title(titre, fontsize=9.5); ax[j].grid(axis="x", color="#ecebe6", lw=.7); ax[j].set_axisbelow(True); ax[j].set_xlim(0)
ax[1].axvline(0.05 * int(eff.arbres.sum()), color="#777", lw=1, ls=":"); ax[1].text(0.05 * int(eff.arbres.sum()) + 130, 3.5, "5 % des arbres", fontsize=7.5, color="#666")
ax[0].legend(frameon=False, fontsize=7.5, loc="center left", bbox_to_anchor=(0, .3)); ax[0].set_xlim(0, .45)
fig.savefig(F / "robustesse_eclairage.png", dpi=220)
