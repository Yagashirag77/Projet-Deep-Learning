"""OLV-6 — validation de la plateforme sur des régions non utilisées pour l'entraînement (remarques du professeur, §3).

    python scripts/validation_application.py reconcilier       # 10 205 / 10 199 arbres et 473 / 449 alertes, arbre par arbre
    python scripts/validation_application.py noyau             # les 5 régions : modèles du pli → ONNX → chaîne complète d'inférence
    python scripts/validation_application.py rest --region 4   # Spring Boot → FastAPI → ONNX sur une région, preuves REST, cas refusés

Pour la région k, l'application est chargée avec les 3 modèles « deux_dates » du pli k : ni l'entraînement, ni le seuil, ni les
garde-fous n'ont vu cette région. Les garde-fous sont recalibrés avec les règles d'origine (carte_et_garde_fous.py).
Sorties : outputs/validation_regionale/application/. « rest » exige FastAPI lancé avec
OLIVESMART_MODELE_DIR=outputs/validation_regionale/application/modele_region_<k>, et Spring Boot.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import validation_regionale as vr  # noqa: E402

# Connexion à l'application : OLIVESMART_MDP_AGRONOME doit avoir la même valeur que pour Spring Boot
AUTH = ("agronome", os.environ.get("OLIVESMART_MDP_AGRONOME", ""))

ROOT = vr.ROOT
APP = vr.OUT / "application"
RAW = ROOT / "data" / "raw" / "repository" / "raster_data"
V = "deux_dates"


def js(chemin, d):
    Path(chemin).write_text(json.dumps(d, ensure_ascii=False, indent=2, default=float), encoding="utf-8")


def arbres_geojson(t, chemin):
    import geopandas as gpd
    g = gpd.GeoDataFrame({"tree_id": t.tree_id.astype(int).to_numpy()}, geometry=gpd.points_from_xy(t.x, t.y), crs=32633).to_crs(4326)
    g.to_file(chemin, driver="GeoJSON", COORDINATE_PRECISION=12)
    return g


# ------------------------------------------------------------------------------------------------ réconciliation
def reconcilier():
    import olv6_inference as core
    APP.mkdir(parents=True, exist_ok=True)
    f = pd.read_csv(ROOT / "data/processed/oqds_features_splits.csv"); t = f[f.split == "test"]
    ref = pd.read_csv(ROOT / "outputs/runs/improved_v1/results/test_predictions.csv").set_index("tree_id")
    arbres_geojson(t, APP / "_arbres_test.geojson")
    trees, resume = core.analyser(core.charger_modele(), RAW / "2019_WV2_RGB.tif", RAW / "2021_WV2_RGB.tif", APP / "_arbres_test.geojson")
    trees["tree_id"] = trees.tree_id.astype(int)
    d = t[["tree_id", "x", "y", "row", "col", "spatial_block", "target"]].assign(tree_id=t.tree_id.astype(int)).merge(
        trees[["tree_id", "score", "decision", "G1", "G2", "G5", "noir_max"]], on="tree_id", how="left")
    d["score_benchmark"] = ref.loc[d.tree_id, "score_ensemble"].to_numpy(); thr = core.charger_modele().seuil
    d["alerte_benchmark"] = d.score_benchmark >= thr
    d["alerte_application"] = d.decision.isin(["alerte_forte", "alerte_a_verifier"])
    d["statut"] = np.select([d.score.isna(), d.alerte_benchmark & d.alerte_application, d.alerte_benchmark & ~d.alerte_application],
                            ["hors_emprise_patch_32px", "alerte_conservee", "alerte_ecartee_" + d.decision.fillna("")], "pas_d_alerte")
    d.to_csv(APP / "reconciliation_par_arbre.csv", index=False)
    hors = d[d.score.isna()]; ec = d[d.alerte_benchmark & ~d.alerte_application & d.score.notna()]
    r = {"benchmark_arbres": len(d), "application_arbres": int(d.score.notna().sum()), "hors_emprise": len(hors),
         "hors_emprise_ids": hors.tree_id.tolist(), "hors_emprise_positifs": int(hors.target.sum()), "hors_emprise_alertes_benchmark": int(hors.alerte_benchmark.sum()),
         "hors_emprise_ligne_colonne": hors[["row", "col"]].values.tolist(),
         "alertes_benchmark": int(d.alerte_benchmark.sum()), "alertes_application": int(d.alerte_application.sum()),
         "alertes_ecartees_par_motif": ec.decision.value_counts().to_dict(), "positifs_parmi_alertes_ecartees": int(ec.target.sum()),
         "vrais_positifs_benchmark": int(d[d.alerte_benchmark].target.sum()), "vrais_positifs_application": int(d[d.alerte_application].target.sum()),
         "non_evaluables_par_motif": d[d.decision.isin(["image_non_exploitable", "bloc_atypique", "recalage_douteux"])].decision.value_counts().to_dict(),
         "ecart_max_score": float((d.score - d.score_benchmark).abs().max()), "seuil": thr}
    js(APP / "reconciliation.json", r); print(json.dumps(r, indent=1, ensure_ascii=False))


# ------------------------------------------------------------------------------------------------ modèles du pli
def luminance(a):
    w = np.array([0.299, 0.587, 0.114], np.float32).reshape(1, 3, 1, 1)
    return np.concatenate([(a[i:i + 8192] * w).sum(1).mean((1, 2)) for i in range(0, len(a), 8192)])


def paquet(k):
    import torch
    import validation_regionale_eval as ev
    d = APP / f"modele_region_{k}"; d.mkdir(parents=True, exist_ok=True)
    t = vr.table(vr.D); part = t[f"pli_{k}"].to_numpy(); x = ev.charger(V, k); thr = ev.seuil_f1(x["yv"], x["sv"])
    cks = [torch.load(vr.MODELES / f"{V}_r{k}_g{g}.pt", weights_only=False, map_location="cpu") for g in range(vr.N_GRAINES)]
    for g, c in enumerate(cks):
        m = vr.creer_modele(c["cfg"]); m.load_state_dict(c["etat"]); m.eval()

        class Paire(torch.nn.Module):
            def __init__(self, net):
                super().__init__(); self.net = net

            def forward(self, a, b):
                return self.net([a, b])
        torch.onnx.export(Paire(m).eval(), (torch.zeros(2, 3, 32, 32), torch.zeros(2, 3, 32, 32)), str(d / f"siamese_v2_seed{g}.onnx"),
                          input_names=["patch_2019", "patch_2021"], output_names=["logit"], opset_version=17, dynamo=False,
                          dynamic_axes={"patch_2019": {0: "n"}, "patch_2021": {0: "n"}, "logit": {0: "n"}})
    tr = part == "train"; pi = t.patch_index.to_numpy()[tr]
    dl = luminance(np.load(vr.PATCHES / "oqds_rgb32_2021.npy", mmap_mode="r")[pi]) - luminance(np.load(vr.PATCHES / "oqds_rgb32_2019.npy", mmap_mode="r")[pi])
    g2 = np.percentile(pd.Series(dl).groupby(t.spatial_block.to_numpy()[tr]).median(), [1, 99])
    demi = float(np.quantile(np.abs(x["sv"] - thr), 0.10)); taux = float((x["sv"] >= thr).mean())
    js(d / "garde_fous.json", {"seuil": thr, "G1_noir_max": 0.2, "G2_dlum_bloc": g2.tolist(), "G3_bande": [thr - demi, thr + demi],
                               "G4_taux_alerte_lot": [taux / 3, 2 * taux], "taux_alerte_validation": taux})
    torch.save({"nom": f"Siamese v2 deux dates — validation régionale, région {k} exclue de l'entraînement (3 graines)", "config": {"width": 16, "dropout": 0.3},
                "rgb_mean": np.asarray(cks[0]["mean"]), "rgb_std": np.asarray(cks[0]["std"]), "thresholds": {"f1_opt": thr}}, d / "modele.pt")
    return d


def noyau(_):
    """Un sous-processus par région : le dossier du modèle est lu à l'import du noyau d'inférence."""
    import subprocess
    for k in range(vr.N_REGIONS):
        d = paquet(k)
        subprocess.run([sys.executable, __file__, "une_region", "--region", str(k)], env=os.environ | {"OLIVESMART_MODELE_DIR": str(d)}, check=True)
    L = [json.load(open(APP / f"region_{k}" / "bilan.json", encoding="utf-8")) for k in range(vr.N_REGIONS)]
    d = pd.DataFrame(L); d.to_csv(APP / "chaine_par_region.csv", index=False); print(d.T.to_string())


def une_region(a):
    import olv6_inference as core
    k = a.region; S = APP / f"region_{k}"; S.mkdir(exist_ok=True)
    t = vr.table(vr.D); t = t[t[f"pli_{k}"] == "test"].copy(); t["tree_id"] = t.tree_id.astype(int)
    arbres_geojson(t, S / "_arbres.geojson")
    mod = core.charger_modele(); t0 = time.perf_counter()
    tr, res = core.analyser(mod, RAW / "2019_WV2_RGB.tif", RAW / "2021_WV2_RGB.tif", S / "_arbres.geojson"); dur = time.perf_counter() - t0
    core.ecrire_sorties(tr, res, S)
    z = [np.load(vr.SCORES / f"{V}_r{k}_g{g}.npz") for g in range(vr.N_GRAINES)]
    hl = pd.Series(np.mean([q["test"] for q in z], 0), index=z[0]["id_test"].astype(int))
    tr["tree_id"] = tr.tree_id.astype(int); tr = tr.merge(t[["tree_id", "target"]], on="tree_id")
    n, al = tr.target >= 0, tr.score >= mod.seuil
    dec = tr.decision_hors_G4; auto = dec.isin(["alerte_forte", "alerte_a_verifier"]); pos = tr.target == 1
    f = lambda m: (int((m & n).sum()), int((m & pos).sum()))  # noqa: E731
    b = {"region": k, "arbres_importes": len(t), "arbres_analyses": len(tr), "hors_emprise": res["hors_emprise"], "positifs": int(pos.sum()),
         "seuil": mod.seuil, "alertes_sans_garde_fou": f(al)[0], "vp_sans_garde_fou": f(al)[1], "alertes_avec_G1_G2_G5": f(auto)[0], "vp_avec_G1_G2_G5": f(auto)[1],
         "alertes_fortes": f(dec == "alerte_forte")[0], "vp_fortes": f(dec == "alerte_forte")[1],
         "G1_arbres": int(tr.G1.sum()), "G1_positifs": f(tr.G1)[1], "G2_arbres": int(tr.G2.sum()), "G2_positifs": f(tr.G2)[1],
         "G5_arbres": int(tr.G5.sum()), "positifs_alertes_puis_ecartes": f(al & ~auto)[1], "taux_alerte_lot": res["taux_alerte_lot"],
         "G4_min": mod.calib["G4_taux_alerte_lot"][0], "G4_max": mod.calib["G4_taux_alerte_lot"][1], "lot_suspendu": res["G4_lot_suspendu"],
         "ecart_max_score_vs_hors_ligne": float((tr.score - hl.loc[tr.tree_id].to_numpy()).abs().max()),
         "ecart_median_score": float((tr.score - hl.loc[tr.tree_id].to_numpy()).abs().median()), "duree_s": dur}
    js(S / "bilan.json", b); print(json.dumps(b, ensure_ascii=False), flush=True)


# ------------------------------------------------------------------------------------------------ parcours REST
def rest(a):
    import rasterio
    import requests
    from rasterio.windows import Window, from_bounds
    sys.path.insert(0, str(ROOT / "services" / "demo"))
    import demo_bout_en_bout as demo
    k = a.region; S = APP / f"rest_region_{k}"; S.mkdir(parents=True, exist_ok=True)
    st = ROOT / "storage" / "demo"; st.mkdir(parents=True, exist_ok=True)
    t = vr.table(vr.D); t = t[t[f"pli_{k}"] == "test"]; arbres_geojson(t, st / f"region{k}_arbres.geojson")
    ext = {}
    for an in (2019, 2021):
        with rasterio.open(RAW / f"{an}_WV2_RGB.tif") as src:
            w = from_bounds(t.x.min() - 300, t.y.min() - 300, t.x.max() + 300, t.y.max() + 300, src.transform)
            r0, c0 = max(0, int(w.row_off)), max(0, int(w.col_off))
            w = Window(c0, r0, min(src.width, int(w.col_off + w.width) + 1) - c0, min(src.height, int(w.row_off + w.height) + 1) - r0)
            z = src.read(window=w); prof = src.profile | {"width": z.shape[2], "height": z.shape[1], "transform": src.window_transform(w), "compress": "deflate"}
        ext[an] = (z, prof)
    def ecrire(nom, z, prof):
        with rasterio.open(st / nom, "w", **prof) as o:
            o.write(z)
        return st / nom
    im = {an: ecrire(f"region{k}_{an}.tif", *ext[an]) for an in ext}
    z, prof = ext[2021]; y = z.astype(np.float32) * 1.2
    claire = ecrire(f"region{k}_2021_eclaircie.tif", np.where(z == 0, 0, np.clip(y, 0, 255)).astype(np.uint8), prof)
    refl = ecrire(f"region{k}_2021_reflectance.tif", (z / 255).astype(np.float32), prof | {"dtype": "float32", "nodata": None})
    preuves, api = [], demo.Api(a.api)

    def appel(titre, meth, chemin, **kw):
        r = requests.request(meth, a.api + chemin, timeout=900, auth=AUTH, **kw)
        try:
            corps = r.json()
        except ValueError:
            corps = r.text[:300]
        court = corps if not isinstance(corps, dict) else {x: y for x, y in corps.items() if x not in ("arbres", "resume", "profil")}
        preuves.append({"etape": titre, "requete": f"{meth} {chemin}", "statut_http": r.status_code, "reponse": court if not isinstance(court, list) else court[:2]})
        print(f"{r.status_code} {titre}", flush=True)
        return r.status_code, corps
    _, e = appel("état du service", "GET", "/api/inference/etat")
    assert f"région {k} exclue" in e["modele"]["nom"], "FastAPI n'est pas chargé avec le modèle du pli"
    _, ex = appel("créer l'exploitation", "POST", "/api/exploitations", json={"nom": f"Région OQDS {k} (non vue à l'entraînement)", "region": "Pouilles (Italie)", "description": demo.MENTION})
    _, p = appel("créer la parcelle", "POST", f"/api/exploitations/{ex['id']}/parcelles", json={"nom": f"Région {k}", "variete": "inconnue"})
    with open(st / f"region{k}_arbres.geojson", "rb") as fh:
        appel("importer les positions", "POST", f"/api/parcelles/{p['id']}/oliviers/import", files={"fichier": ("arbres.geojson", fh)})

    def image(titre, chemin, date):
        with open(chemin, "rb") as fh:
            return appel(titre, "POST", f"/api/parcelles/{p['id']}/images", files={"fichier": (chemin.name, fh)}, data={"dateAcquisition": date, "capteur": "WorldView-2"})[1]
    i19, i21 = image("importer l'image 2019", im[2019], "2019-06-01"), image("importer l'image 2021", im[2021], "2021-06-01")

    def analyse(titre, avant, apres):
        code, an = appel(titre, "POST", f"/api/parcelles/{p['id']}/analyses", json={"imageAvantId": avant["id"], "imageApresId": apres["id"]})
        if code >= 400 or "id" not in an:
            return an, None
        fin = demo.attendre(api, an["id"]); appel(titre + " : état final", "GET", f"/api/analyses/{an['id']}")
        return fin, (appel(titre + " : résultats", "GET", f"/api/analyses/{an['id']}/resultats")[1] if fin["statut"] == "TERMINEE" else None)
    fin, r = analyse("analyse complète", i19, i21); res = pd.DataFrame(r["arbres"])
    noy = pd.read_csv(APP / f"region_{k}" / "alertes.csv"); res["tree_id"] = res.identifiant.astype(float).astype(int)
    m = res.merge(noy.assign(tree_id=noy.tree_id.astype(int)), on="tree_id", suffixes=("", "_noyau"))
    g = requests.get(f"{a.fastapi}/analyses/{fin['inferenceId']}/results.geojson", timeout=300); (S / "alertes.geojson").write_bytes(g.content)
    preuves.append({"etape": "export GeoJSON (FastAPI)", "requete": f"GET /analyses/{fin['inferenceId']}/results.geojson", "statut_http": g.status_code, "reponse": {"objets": len(g.json()["features"])}})
    res.to_csv(S / "resultats.csv", index=False)
    bilan = {"region": k, "statut": fin["statut"], "lot": fin["statutLot"], "arbres": len(res), "alertes": fin["nbAlertes"], "non_evaluables": fin["nbNonEvaluables"],
             "taux_alerte_lot": fin["tauxAlerteLot"], "ecart_max_vs_noyau": float((m.score - m.score_noyau).abs().max()), "arbres_compares": len(m), "objets_geojson": len(g.json()["features"])}
    ic = image("importer une image 2021 éclaircie ×1,2", claire, "2021-06-01"); f2, _ = analyse("image éclaircie", i19, ic)
    bilan["eclaircie"] = {x: f2.get(x) for x in ("statut", "statutLot", "nbAlertes", "nbNonEvaluables", "tauxAlerteLot", "messageLot")}
    ir = image("importer une image en réflectance", refl, "2021-06-01"); f3, _ = analyse("image en réflectance", i19, ir) if "id" in ir else (ir, None)
    bilan["reflectance"] = {x: f3.get(x) for x in ("statut", "erreurType", "erreurMessage", "route", "code", "message")}
    f4, _ = analyse("dates inversées", i21, i19); bilan["dates_inversees"] = {x: f4.get(x) for x in ("code", "message", "statut")}
    js(S / "bilan.json", bilan); js(S / "preuves_rest.json", preuves); print(json.dumps(bilan, indent=1, ensure_ascii=False, default=float))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["reconcilier", "noyau", "une_region", "rest"])
    ap.add_argument("--region", type=int, default=4); ap.add_argument("--api", default="http://localhost:8081"); ap.add_argument("--fastapi", default="http://localhost:8000")
    a = ap.parse_args()
    {"reconcilier": lambda _: reconcilier(), "noyau": noyau, "une_region": une_region, "rest": rest}[a.mode](a)
