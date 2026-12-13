"""Étiquetage visuel par une IA (Claude Opus 5.5), déclaré comme tel. Voir « Modifications » dans outputs/pouilles/PROTOCOLE.md.

Ce ne sont PAS des étiquettes humaines. Les 2 400 arbres figés sont lus à l'aveugle : ni zone, ni rôle, ni score de modèle sur les planches.
Les 240 arbres prévus en double sont relus plus loin, dans un autre ordre : on mesure la constance de l'IA, pas un accord entre humains.

Usage : python scripts/pouilles_etiquetage_ia.py essai       une planche d'arbres hors tirage, zones d'entraînement
        python scripts/pouilles_etiquetage_ia.py planches    toutes les planches (24 arbres : 2013, 2016, 2019, 2023)
        python scripts/pouilles_etiquetage_ia.py fusionner   lit lectures_ia.txt, écrit etiquettes.csv et etiquetage_bilan.json

lectures_ia.txt : une ligne par planche, « numéro: 24 groupes ». Groupe = états 2016, 2019, 2023 (1 verte, 2 partielle, 3 sèche, 4 disparue,
5 illisible), ou 000 si ce n'est pas un olivier.
"""
import json, sys
from pathlib import Path
import cv2, numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import pouilles_arbres as pa
from pouilles_etiquetage import kappa, CLASSES, DATES

OUT = pa.OUT; D = pa.R / "data/nouvelles_donnees/etiquetage/planches_ia"; H, T, N = 60, 128, 24       # 24 m, 128 px, 24 arbres par planche


def bandes(e):
    B = {}
    for z, g in e.groupby("zone"):
        ims = [cv2.copyMakeBorder(pa.mosaique(z, a), H, H, H, H, cv2.BORDER_REFLECT) for a in [2013] + DATES]
        for t in g.itertuples():
            v = []
            for m in ims:
                c = cv2.resize(m[t.lig:t.lig + 2 * H, t.col:t.col + 2 * H], (T, T), interpolation=cv2.INTER_CUBIC)
                cv2.circle(c, (T // 2, T // 2), int(t.rayon_m / .2 * T / (2 * H)) + 6, (77, 225, 255), 1, cv2.LINE_AA); v.append(c)
            B[t.arbre] = np.hstack(v)
    return B


def planche(arbres, B, f):
    h = T + 14; I = np.full((8 * h, 3 * (4 * T + 8), 3), 255, np.uint8)
    for k, a in enumerate(arbres):
        y, x = (k // 3) * h, (k % 3) * (4 * T + 8); I[y + 14:y + h, x:x + 4 * T] = B[a]
        cv2.putText(I, f"{k+1}", (x + 2, y + 11), 0, .42, (0, 0, 200), 1, cv2.LINE_AA)
        for j, d in enumerate((13, 16, 19, 23)): cv2.putText(I, str(d), (x + j * T + 56, y + 11), 0, .36, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.imwrite(str(f), I, [cv2.IMWRITE_JPEG_QUALITY, 92])


def essai():
    e = pd.read_csv(OUT / "arbres_a_etiqueter.csv"); c = pd.read_csv(OUT / "arbres_reperes.csv"); z = e[e.role == "train"].zone.unique()[:6]
    c["arbre"] = [f"{a}-{i:05d}" for a, i in zip(c.zone, c.groupby("zone").cumcount())]
    c = c[c.zone.isin(z) & ~c.arbre.isin(e.arbre)].sample(N, random_state=1); D.mkdir(parents=True, exist_ok=True); planche(list(c.arbre), bandes(c), D / "essai.jpg")


def ordre(e):
    a = e.sample(frac=1, random_state=2026).arbre.tolist(); b = e[e.double > 0].sample(frac=1, random_state=4052).arbre.tolist()
    return a + b                                                                                          # relecture à la fin


def planches():
    e = pd.read_csv(OUT / "arbres_a_etiqueter.csv"); o = ordre(e); B = bandes(e); D.mkdir(parents=True, exist_ok=True)
    for k in range(0, len(o), N): planche(o[k:k + N], B, D / f"p{k // N + 1:03d}.jpg")
    print(len(o), "lectures,", len(o) // N, "planches")


def fusionner():
    e = pd.read_csv(OUT / "arbres_a_etiqueter.csv"); o = ordre(e); V = {}
    for l in (OUT / "lectures_ia.txt").read_text(encoding="utf8").splitlines():
        if not l.strip() or l.startswith("#"): continue
        n, g = l.split(":"); g = g.split(); assert len(g) == N and int(n) not in V, f"planche {n} : {len(g)} groupes"
        assert all(q == "000" or (len(q) == 3 and set(q) <= set("12345")) for q in g), f"planche {n}"; V[int(n)] = g
    assert sorted(V) == list(range(1, len(o) // N + 1)), f"planches manquantes : {sorted(set(range(1, len(o) // N + 1)) - set(V))[:10]}"
    q = [x for n in sorted(V) for x in V[n]]; n1 = len(e); lu = dict(zip(o[:n1], q[:n1])); re = dict(zip(o[n1:], q[n1:]))
    e["annotateur"] = "IA"; e["pas_olivier"] = [int(lu[a] == "000") for a in e.arbre]
    for j, y in enumerate(DATES): e[f"e{y}"] = [np.nan if lu[a] == "000" else int(lu[a][j]) for a in e.arbre]
    e[["arbre", "zone", "role", "x", "y", "col", "lig", "rayon_m", "annotateur", "pas_olivier", "e2016", "e2019", "e2023"]].to_csv(OUT / "etiquettes.csv", index=False)
    P = [(int(lu[a][j]), int(re[a][j])) for a in re for j in range(3) if "000" not in (lu[a], re[a]) and "5" not in (lu[a][j], re[a][j])]; A, B = np.array(P).T
    v = e[e.pas_olivier == 0]
    r = dict(source="étiquettes lues par une IA (Claude Opus 5.5), pas par des humains", arbres=len(e), relus=len(re), pas_olivier=int(e.pas_olivier.sum()),
             constance_de_l_ia=dict(olivier=round(float(np.mean([(lu[a] == "000") == (re[a] == "000") for a in re])), 3), etats_compares=len(P), accord_etat=round(float((A == B).mean()), 3),
                                    kappa_etat_lineaire=round(kappa(A, B, "lineaire"), 3), kappa_sec_ou_disparu=round(kappa(A >= 3, B >= 3), 3)),
             etats_par_date={str(y): {CLASSES[str(int(k))]: int(n) for k, n in v[f"e{y}"].value_counts().sort_index().items()} for y in DATES}, par_role=v.role.value_counts().to_dict())
    (OUT / "etiquetage_bilan.json").write_text(json.dumps(r, ensure_ascii=False, indent=2), encoding="utf8"); print(json.dumps(r, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    {"essai": essai, "planches": planches, "fusionner": fusionner}[sys.argv[1]]()
