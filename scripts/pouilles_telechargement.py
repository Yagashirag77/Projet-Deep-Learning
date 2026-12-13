"""Nouvelles données : orthophotos des Pouilles (SIT Puglia), 24 zones, 4 dates.

1. Choix des zones par une règle fixe (aucune image regardée) : 6 bandes nord-sud, 4 zones par bande, là où il y a le plus
   d'oliviers déclarés infectés par Xylella (Figshare 22220872, CC BY 4.0), à 7 km au moins les unes des autres et 10 km d'OQDS.
2. Rôle de chaque zone tiré au sort (graine fixe) : test scellé, validation, entraînement, sans étiquette.
3. Téléchargement WMS, deux requêtes à la fois, reprise possible, empreinte SHA-256 de chaque fichier.

Les images restent en local : leur licence de redistribution n'est pas confirmée.
Usage : python scripts/pouilles_telechargement.py zones | images | oqds
"""
import glob, hashlib, io, json, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image
from rasterio.warp import transform

R = Path(__file__).resolve().parents[1]
D = R / "data/nouvelles_donnees"; IMG = D / "pouilles"; OUT = R / "outputs/pouilles"
ANNEES = [2013, 2016, 2019, 2023]
COTE, PX = 1600, 0.2                      # zone de 1,6 km ; 4 tuiles de 800 m à 0,2 m
BANDES = [4405000, 4430000, 4450000, 4470000, 4490000, 4510000, 4540000]
ROLES = ["test", "val", "train", "train"]  # dans chaque bande : 1 test, 1 val, 2 train
URL = ("https://webapps.sit.puglia.it/arcgis/services/BaseMaps/Ortofoto{a}/ImageServer/WMSServer?service=WMS&version=1.3.0"
       "&request=GetMap&layers=0&styles=&crs=EPSG:32633&bbox={x},{y},{x2},{y2}&width=4000&height=4000&format=image/jpeg")


def points():
    d = []
    for f in sorted(glob.glob(str(D / "xylella/*.csv"))):
        x = pd.read_csv(f, sep=";", encoding="latin1", dtype=str).iloc[:, :5]
        x.columns = ["id", "espece", "lat", "lon", "annee"]; d.append(x)
    d = pd.concat(d)
    for c in ("lat", "lon"):
        d[c] = pd.to_numeric(d[c].str.replace(",", "."), errors="coerce")
    d = d[d.espece.str.contains("Olea|Olivo", na=False) & d.lat.between(39.7, 41.5) & d.lon.between(16.5, 18.6)]
    d["x"], d["y"] = transform("EPSG:4326", "EPSG:32633", d.lon.tolist(), d.lat.tolist())
    return d


def zones():
    p = points(); q = pd.read_csv(R / "data/processed/oqds_splits.csv").spatial_block.str.split("_", expand=True).astype(float) * 250
    ox, oy = q[0].to_numpy(), q[1].to_numpy()
    c = p.assign(cx=(p.x // COTE) * COTE, cy=(p.y // COTE) * COTE).groupby(["cx", "cy"]).size().rename("n").reset_index()
    c = c.sort_values(["n", "cx", "cy"], ascending=[False, True, True])
    choix, rng = [], np.random.default_rng(2026)
    for b, (y0, y1) in enumerate(zip(BANDES[:-1], BANDES[1:])):
        k = []
        for r in c[(c.cy >= y0) & (c.cy < y1)].itertuples():
            if len(k) == 4: break
            if np.hypot(ox - r.cx - 800, oy - r.cy - 800).min() < 10000: continue
            if any(np.hypot(z["x0"] - r.cx, z["y0"] - r.cy) < 7000 for z in choix + k): continue
            k.append(dict(bande=b, x0=int(r.cx), y0=int(r.cy), points_xylella=int(r.n)))
        for z, o in zip(k, rng.permutation(ROLES[:len(k)])): z["role"] = str(o)
        choix += k
    for i, z in enumerate(choix): z["zone"] = f"Z{i+1:02d}"
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / "zones.csv"
    assert not f.exists(), "zones.csv existe déjà : le découpage est gelé"
    t = pd.DataFrame(choix)[["zone", "role", "bande", "x0", "y0", "points_xylella"]]
    t["lon"], t["lat"] = [np.round(v, 5) for v in transform("EPSG:32633", "EPSG:4326", (t.x0 + 800).tolist(), (t.y0 + 800).tolist())]
    t.to_csv(f, index=False); print(t.to_string(index=False)); print(t.role.value_counts().to_dict())


def une(t):
    z, a, i, j = t; x, y = z.x0 + 800 * i, z.y0 + 800 * j
    f = IMG / z.zone / f"{a}_{i}{j}.jpg"; f.parent.mkdir(parents=True, exist_ok=True)
    u = URL.format(a=a, x=x, y=y, x2=x + 800, y2=y + 800)
    for essai in range(5):
        try:
            b = f.read_bytes() if f.exists() else urllib.request.urlopen(u, timeout=180).read()
            im = Image.open(io.BytesIO(b)); im.load(); assert im.size == (4000, 4000)
            g = np.asarray(im.convert("L").resize((200, 200)))
            if not f.exists(): f.write_bytes(b)
            return dict(zone=z.zone, annee=a, tuile=f"{i}{j}", x0=x, y0=y, octets=len(b), sha256=hashlib.sha256(b).hexdigest(),
                        part_vide=round(float(((g > 252) | (g < 3)).mean()), 4), url=u)
        except Exception as e:
            f.unlink(missing_ok=True); err = repr(e); time.sleep(5 * (essai + 1))
    return dict(zone=z.zone, annee=a, tuile=f"{i}{j}", x0=x, y0=y, erreur=err, url=u)


def images():
    Z = list(pd.read_csv(OUT / "zones.csv").itertuples())
    T = [(z, a, i, j) for z in Z for a in ANNEES for i in (0, 1) for j in (0, 1)]
    t0, L = time.time(), []
    with ThreadPoolExecutor(2) as ex:
        for n, r in enumerate(ex.map(une, T), 1):
            L.append(r)
            if n % 16 == 0 or "erreur" in r: print(n, "/", len(T), r["zone"], r.get("erreur", "ok"), f"{time.time()-t0:.0f}s", flush=True)
    m = pd.DataFrame(L); m.to_csv(OUT / "manifeste_images.csv", index=False)
    print("FINI", len(m), "images", round(m.octets.sum() / 1e9, 2), "Go ; erreurs :", int(m.get("erreur", pd.Series(dtype=str)).notna().sum()),
          "; tuiles vides > 5 % :", int((m.part_vide > .05).sum()))


def oqds():
    """Même secteur qu'OQDS, à 0,2 m : sert à apprendre le repérage des oliviers (positions OQDS), jamais au test."""
    from types import SimpleNamespace as N
    T = [(N(zone="OQDS", x0=706000, y0=4508400), a, i, j) for a in (2019, 2023, 2016) for i in range(10) for j in range(7)]
    with ThreadPoolExecutor(2) as ex: m = pd.DataFrame(ex.map(une, T))
    m.to_csv(OUT / "manifeste_oqds.csv", index=False)
    print("FINI OQDS", len(m), "images ; erreurs :", int(m.get("erreur", pd.Series(dtype=str)).notna().sum()))


{"zones": zones, "images": images, "oqds": oqds}[sys.argv[1]]()
