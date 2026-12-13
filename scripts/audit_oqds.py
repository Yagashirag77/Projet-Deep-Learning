"""Contrôle humain des étiquettes OQDS sur les orthophotos à 0,2 m.

Question : un arbre qu'OQDS déclare disparu en 2021 est-il encore debout sur l'orthophoto de 2023 ? Une couronne adulte ne repousse pas
en deux ans : si elle est là en 2023, l'étiquette « disparue en 2021 » est douteuse.

1. recaler    : image satellite 2019 (WorldView-2) sur l'orthophoto 2019, par corrélation sur 150 m, une fois par maille de 30 m.
                Seuls les arbres au recalage fiable (corrélation > 0,4) sont gardés.
2. creer      : 120 arbres « disparus » et 120 « présents » mélangés, dans un HTML. L'étiquette OQDS n'est pas montrée.
3. fusionner  : lit data/nouvelles_donnees/audit_oqds/audit_oqds.csv et publie les proportions avec leur intervalle.

Règle de lecture, écrite avant les réponses : si la borne basse de l'intervalle à 95 % de la part « encore debout » parmi les arbres déclarés
disparus dépasse 20 %, on écrit que les étiquettes positives d'OQDS sont bruitées sur l'échantillon contrôlé. Sinon, on écrit que ce n'est pas démontré.

Limites : un recalage imparfait peut désigner l'arbre voisin, ce qui gonfle la part « encore debout ». Seuls les arbres bien recalés sont tirés :
l'échantillon ne représente pas tout OQDS. Une replantation reste possible. L'orthophoto date de 2023, pas de 2021. Un arbre « présent » absent en 2023 peut avoir disparu entre les deux : ce n'est pas une erreur.
"""
import base64, json, sys
from pathlib import Path
import cv2, numpy as np, pandas as pd

R = Path(__file__).resolve().parents[1]; P = R / "data/nouvelles_donnees/pouilles/OQDS"; D = R / "data/nouvelles_donnees/audit_oqds"
OUT = R / "outputs/pouilles/audit_oqds"; X0, Y0, N = 706000, 4508400, (11200, 16000); Y1 = Y0 + 5600


def mosaique(a):
    m = np.zeros(N, np.uint8)                                              # 0,5 m, niveaux de gris
    for i in range(10):
        for j in range(7):
            m[(6 - j) * 1600:(7 - j) * 1600, i * 1600:(i + 1) * 1600] = cv2.resize(cv2.imread(str(P / f"{a}_{i}{j}.jpg"), 0), (1600, 1600), interpolation=cv2.INTER_AREA)
    return m


def contraste(a):
    f = cv2.GaussianBlur(a.astype(np.float32), (0, 0), 1); h = f - cv2.GaussianBlur(f, (0, 0), 12)
    return np.clip(h / (cv2.GaussianBlur(np.abs(h), (0, 0), 25) + 4), -3, 3)


def recaler():
    import rasterio
    from rasterio.windows import from_bounds
    with rasterio.open(next((R / "data/raw").rglob("2019_WV2_RGB.tif"))) as s:
        w = s.read([1, 2, 3], window=from_bounds(X0, Y0, X0 + 8000, Y1, s.transform), boundless=True, fill_value=0, out_shape=(3, *N)).mean(0).astype(np.uint8)
    ho, hw = contraste(mosaique(2019)), contraste(w); S, B = 150, 60       # gabarit de 150 m, recherche à 30 m près
    t = pd.read_csv(R / "outputs/validation_regionale/partitions_disparition.csv")[["tree_id", "x", "y", "region", "target"]]
    t = t[t.target >= 0].reset_index(drop=True); c, l = ((t.x - X0) / .5).to_numpy(), ((Y1 - t.y) / .5).to_numpy(); Q = np.full((len(t), 3), np.nan)
    for (a, b), q in pd.DataFrame(dict(a=(c // 60).astype(int), b=(l // 60).astype(int))).groupby(["a", "b"]):
        x, y = a * 60 + 30, b * 60 + 30
        if min(x, y) < S + B or x > N[1] - S - B or y > N[0] - S - B or (w[y - S:y + S, x - S:x + S] == 0).mean() > .7: continue
        r = cv2.matchTemplate(ho[y - S - B:y + S + B, x - S - B:x + S + B], hw[y - S:y + S, x - S:x + S], cv2.TM_CCOEFF_NORMED)
        _, v, _, (mx, my) = cv2.minMaxLoc(r); Q[q.index] = (mx - B) * .5, (my - B) * .5, v
    t["xr"], t["yr"], t["correlation"] = t.x + Q[:, 0], t.y - Q[:, 1], Q[:, 2]
    D.mkdir(parents=True, exist_ok=True); t.round(3).to_csv(D / "oqds_recale.csv", index=False)
    print("décalage médian (m) :", np.nanmedian(np.hypot(Q[:, 0], Q[:, 1])).round(1), "; fiables :", t[t.correlation > .4].target.value_counts().to_dict(), "sur", t.target.value_counts().to_dict())


def creer():
    sys.path.insert(0, str(Path(__file__).parent)); from pouilles_etiquetage import PAGE
    t = pd.read_csv(D / "oqds_recale.csv"); b = t[t.correlation > .4].copy()
    b["i"], b["j"] = ((b.xr - X0) // 800).astype(int), ((b.yr - Y0) // 800).astype(int)
    b["c"], b["l"] = ((b.xr - X0 - 800 * b.i) / .2).astype(int), (4000 - (b.yr - Y0 - 800 * b.j) / .2).astype(int)
    b = b[b.c.between(80, 3920) & b.l.between(80, 3920)].sample(frac=1, random_state=2026)
    b = b.loc[~pd.DataFrame(dict(a=b.xr // 15, b=b.yr // 15, t=b.target)).duplicated()]                     # un arbre par maille de 15 m
    e = pd.concat([g.head(120) for _, g in b.groupby("target")]).sample(frac=1, random_state=7).reset_index(drop=True); e["code"] = [f"oqds{k:04d}" for k in e.index]
    OUT.mkdir(parents=True, exist_ok=True); e[["code", "tree_id", "target", "region", "correlation"]].to_csv(OUT / "tirage.csv", index=False); A = []
    for q in e.itertuples():
        v = np.hstack([cv2.imread(str(P / f"{a}_{q.i}{q.j}.jpg"))[q.l - 75:q.l + 75, q.c - 75:q.c + 75] for a in (2019, 2023)])
        A.append(dict(id=q.code, r=14, j=base64.b64encode(cv2.imencode(".jpg", v, [cv2.IMWRITE_JPEG_QUALITY, 88])[1]).decode()))
    h = PAGE
    def rep(a, n, k=1):
        nonlocal h; assert h.count(a) == k, (h.count(a), a); h = h.replace(a, n)
    i, j = h.index("<p>Regardez"), h.index("</details>")
    h = h[:i] + """<p>Regardez l'arbre <b>au centre du cercle en 2019</b>. Est-il encore là en 2023 ? Aidez-vous des murs et des arbres voisins :
les images peuvent être décalées de 2 à 3 m.</p><table><tr><td><kbd>1</kbd></td><td><b>Présent</b> : la même couronne est encore là, même taillée ou en partie sèche.</td></tr>
<tr><td><kbd>2</kbd></td><td><b>Disparu</b> : plus de couronne, sol nu, souche, ou bâtiment.</td></tr><tr><td><kbd>3</kbd></td><td><b>Impossible à dire</b> : image illisible, ou cercle entre deux arbres sans savoir lequel est visé.</td></tr>
<tr><td><kbd>0</kbd></td><td><b>Pas d'arbre</b> au centre du cercle en 2019.</td></tr></table><p><kbd>←</kbd> revenir. <kbd>C</kbd> cacher le cercle.</p>""" + h[j:]
    rep("annotateur __N__", "contrôle OQDS", 2); rep("DATES=[2016,2019,2023]", "DATES=[2023]"); rep('CL=["","Verte","Partielle","Sèche","Disparue","Illisible"]', 'CL=["","Présent","Disparu","Impossible à dire"]')
    rep('"olv6-pouilles-v1-"', '"olv6-audit-oqds-v1-"'); rep("[2013,...DATES]", "[2019,...DATES]"); rep("[1,2,3,4,5].map", "[1,2,3].map"); rep("[0,1,2,3].forEach", "[0,1].forEach", 2)
    rep("k===d&&d<2", "k===d&&d<0"); rep("([0-5])", "([0-3])"); rep("/^[1-5]$/", "/^[1-3]$/"); rep("0 Pas un olivier", "0 Pas d'arbre"); rep("repeat(4,1fr)", "repeat(2,minmax(0,520px))")
    rep('"arbre,annotateur,pas_olivier,e2016,e2019,e2023,secondes,quand"', '"code,pas_arbre,etat,secondes"'); rep('[a.id,N,e.non?1:0,e[2016]||"",e[2019]||"",e[2023]||"",e.s||"",e.q||""]', '[a.id,e.non?1:0,e[2023]||"",e.s||""]')
    rep('"etiquettes_annotateur_"+N+".csv"', '"audit_oqds.csv"')
    (D / "controle_oqds.html").write_text(h.replace("__N__", "1").replace("__DATA__", json.dumps(A)), encoding="utf8"); print(len(A), e.target.value_counts().to_dict())


def wilson(k, n):
    z = 1.96; p = k / n; c = (p + z * z / 2 / n) / (1 + z * z / n); d = z * np.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / (1 + z * z / n)
    return [round(float(c - d), 3), round(float(c + d), 3)]


def fusionner():
    m = pd.read_csv(D / "audit_oqds.csv").merge(pd.read_csv(OUT / "tirage.csv"), on="code", validate="1:1"); r = {}
    for t, nom in ((1, "declares_disparus_en_2021"), (0, "declares_presents_en_2021")):
        g = m[m.target == t]; u = g[(g.pas_arbre == 0) & g.etat.isin([1, 2])]; k = int((u.etat == 1).sum())
        r[nom] = dict(vus=len(g), pas_arbre=int(g.pas_arbre.sum()), impossible=int((g.etat == 3).sum()), juges=len(u), encore_debout_2023=k,
                      part_debout=round(k / max(1, len(u)), 3), ic95=wilson(k, len(u)) if len(u) else None)
    m.to_csv(OUT / "reponses.csv", index=False); (OUT / "bilan.json").write_text(json.dumps(r, indent=2), encoding="utf8"); print(json.dumps(r, indent=2))


if __name__ == "__main__":
    {"recaler": recaler, "creer": creer, "fusionner": fusionner}[sys.argv[1]]()
