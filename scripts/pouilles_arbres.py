"""Repérage des arbres isolés sur l'image 2013 (avant la plupart des dégâts), puis tirage au sort des arbres à étiqueter.

Le repérage est une détection de taches sombres et rondes (LoG multi-échelles). Il n'utilise aucune date postérieure, donc le choix des
arbres ne dépend pas de ce qu'ils deviennent. Il se trompe parfois (caroubiers, ombres, buissons) : l'annotateur les écarte.

Usage : python scripts/pouilles_arbres.py reperer | tirer | apercu ZONE
"""
import sys
from pathlib import Path
import cv2, numpy as np, pandas as pd

R = Path(__file__).resolve().parents[1]
IMG = R / "data/nouvelles_donnees/pouilles"; OUT = R / "outputs/pouilles"
PX, N_ZONE, GRAINE = 0.2, 100, 2026
RAYONS = [1.4, 1.8, 2.3, 2.9, 3.6, 4.5]          # rayon de couronne, en mètres


def mosaique(zone, an):
    """Zone entière (8000 x 8000), nord en haut. Origine : coin nord-ouest (x0, y0 + 1600)."""
    m = np.zeros((8000, 8000, 3), np.uint8)
    for i in (0, 1):
        for j in (0, 1):
            m[(1 - j) * 4000:(2 - j) * 4000, i * 4000:(i + 1) * 4000] = cv2.imread(str(IMG / zone / f"{an}_{i}{j}.jpg"))
    return m


def reperer(zone):
    m = cv2.resize(mosaique(zone, 2013), (4000, 4000), interpolation=cv2.INTER_AREA).astype(np.float32)   # 0,4 m
    b, g, r = cv2.split(m); L = (b + g + r) / 3
    fond = cv2.GaussianBlur(L, (0, 0), 20)
    C = L / (fond + 5)                                                       # contraste local, indépendant de l'exposition
    pile = []
    for rm in RAYONS:
        s = rm / 0.4 / np.sqrt(2)
        G = cv2.GaussianBlur(C, (0, 0), s)
        pile.append(cv2.Laplacian(G, cv2.CV_32F, ksize=1) * s * s)
    P = np.stack(pile); best = P.max(0); k = P.argmax(0)
    loc = best == cv2.dilate(best, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    y, x = np.nonzero(loc & (best > 0.10))
    ok = (x > 40) & (y > 40) & (x < 3960) & (y < 3960); x, y = x[ok], y[ok]
    rp = np.array(RAYONS)[k[y, x]] / 0.4
    lis = cv2.GaussianBlur(L, (0, 0), 1.2)
    centre = cv2.GaussianBlur(L, (0, 0), 2)[y, x]
    a = np.arange(16) * np.pi / 8
    xx = np.clip((x[:, None] + 1.9 * rp[:, None] * np.cos(a)).round().astype(int), 0, 3999)
    yy = np.clip((y[:, None] + 1.9 * rp[:, None] * np.sin(a)).round().astype(int), 0, 3999)
    isole = (lis[yy, xx] > centre[:, None] * 1.15 + 3).mean(1)                # part du tour nettement plus claire que le centre
    bg, gg, rg = (cv2.GaussianBlur(c, (0, 0), 2)[y, x] for c in (b, g, r))
    vert = (gg - rg) / (gg + rg + 1)                                          # écarte toits et ombres rouges
    garde = (isole >= .6) & (vert > 0.0) & (centre < fond[y, x] * .72) & (rp * .4 >= 1.8) & (best[y, x] >= .18)
    z = ZONES.loc[zone]
    d = pd.DataFrame(dict(zone=zone, col=(x * 2 + 1), lig=(y * 2 + 1), rayon_m=rp * .4, reponse=best[y, x]))[garde]
    d["x"] = z.x0 + d.col * PX; d["y"] = z.y0 + 1600 - d.lig * PX
    d = d.sort_values("reponse", ascending=False).reset_index(drop=True)      # un seul point par couronne
    pris, xy = [], d[["x", "y"]].to_numpy(); grille = {}
    for n, (px, py) in enumerate(xy):
        c = (int(px // 4), int(py // 4))
        if any(np.hypot(*(xy[q] - (px, py))) < 4 for u in (-1, 0, 1) for v in (-1, 0, 1) for q in grille.get((c[0] + u, c[1] + v), [])): continue
        grille.setdefault(c, []).append(n); pris.append(n)
    return d.loc[pris]


if __name__ == "__main__":
    ZONES = pd.read_csv(OUT / "zones.csv").set_index("zone")
    mode = sys.argv[1]
    if mode == "apercu":
        zone = sys.argv[2]; assert ZONES.loc[zone].role != "test", "zone scellée"
        d = reperer(zone); m = mosaique(zone, 2013); print(zone, len(d))
        for t in d.itertuples(): cv2.circle(m, (t.col, t.lig), int(t.rayon_m / PX), (0, 255, 255), 2)
        cv2.imwrite(sys.argv[3], np.hstack([m[2000:3000, 2000:3000], m[5000:6000, 5000:6000]]))
    if mode == "reperer":
        t = pd.concat([reperer(z) for z in ZONES.index]).round(3)
        t["arbre"] = [f"{z}-{i:05d}" for z, i in zip(t.zone, t.groupby("zone").cumcount())]
        t["role"] = t.zone.map(ZONES.role); t.to_csv(OUT / "arbres_reperes.csv", index=False)
        print(t.groupby(["role", "zone"]).size().to_string(), len(t))
    if mode == "tirer":
        f = OUT / "arbres_a_etiqueter.csv"; assert not f.exists(), "tirage déjà gelé"
        t = pd.read_csv(OUT / "arbres_reperes.csv"); rng = np.random.default_rng(GRAINE)
        e = t.groupby("zone", group_keys=False)[t.columns.tolist()].apply(lambda g: g.sample(min(N_ZONE, len(g)), random_state=GRAINE))
        e = e.sample(frac=1, random_state=GRAINE).reset_index(drop=True)      # ordre mélangé : la zone n'influence pas l'annotateur
        e["annotateur"] = np.arange(len(e)) % 3 + 1
        e["double"] = 0                                                       # 2e annotateur pour 10 % des arbres
        q = rng.choice(len(e), len(e) // 10, replace=False)
        e.loc[q, "double"] = e.loc[q, "annotateur"] % 3 + 1
        e.to_csv(f, index=False); print(len(e), e.role.value_counts().to_dict(), "doubles :", len(q))
