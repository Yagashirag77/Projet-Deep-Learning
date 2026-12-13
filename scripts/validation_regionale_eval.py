"""OLV-6 — évaluation de la validation régionale (voir validation_regionale.py).

    python scripts/validation_regionale_eval.py scores        # tables par région, comparaisons appariées, choix sur validation
    python scripts/validation_regionale_eval.py robustesse    # perturbations synthétiques du test, seuils gelés sur validation
    python scripts/validation_regionale_eval.py recalage      # déplacement et résidu par région

Score d'une variante = moyenne des 3 graines (ensemble). AP = average precision discrète. Seuils et budgets sont fixés sur la
validation du pli puis appliqués au test. Les arbres ambigus (target = -1) sont exclus des métriques.
IC95 : bootstrap des blocs de 250 m à l'intérieur de chaque région ; les tirages sans positif sont comptés puis écartés.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import validation_regionale as vr  # noqa: E402

RES = vr.OUT / "resultats"
K, G, B = vr.N_REGIONS, vr.N_GRAINES, 1000
ML = ["logistique", "foret", "boosting"]
BUDGETS = {"disparition": (0.02, 0.05), "precoce": (0.02, 0.05, 0.20)}


def noms(tache):
    v = [n for n, c in vr.VARIANTES.items() if c["tache"] == tache]
    return v + [("ml_" if tache == vr.D else "p_ml_") + m for m in ML] + (["mlr_" + m for m in ML] + ["mlra_logistique"] if tache == vr.D else [])


def charger(v, k):
    """(val, test) : scores d'ensemble, étiquettes, identifiants ; + AP de chaque graine."""
    z = [np.load(vr.SCORES / f"{v}_r{k}_g{g}.npz") for g in range(G)]
    sv, st = np.mean([q["val"] for q in z], 0), np.mean([q["test"] for q in z], 0)
    yv, yt = z[0]["y_val"], z[0]["y_test"]; m = yt >= 0
    return {"sv": sv, "st": st, "yv": yv, "yt": yt, "m": m, "id": z[0]["id_test"],
            "ap_val_graines": [average_precision_score(q["y_val"], q["val"]) for q in z],
            "ap_test_graines": [average_precision_score(yt[m], q["test"][m]) for q in z]}


def seuil_f1(y, s):
    p, r, t = precision_recall_curve(y, s)
    return float(t[np.nanargmax(2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-12))])


def au_seuil(y, s, t):
    d = s >= t; vp = int((d & (y == 1)).sum())
    return {"inspectes": int(d.sum()), "vp": vp, "precision": vp / d.sum() if d.sum() else np.nan, "rappel": vp / y.sum()}


def top(y, s, b):
    n = int(np.ceil(b * len(y))); o = np.argsort(-s, kind="stable")[:n]; vp = int(y[o].sum())
    return {"inspectes": n, "vp": vp, "precision": vp / n, "rappel": vp / y.sum()}


def seuils_geles(d, tache):
    out = {"f1": seuil_f1(d["yv"], d["sv"])}
    return out | {f"b{int(b * 100)}": float(np.quantile(d["sv"], 1 - b)) for b in BUDGETS[tache]}


def tirages(blocs, rng):
    u, inv = np.unique(blocs, return_inverse=True)
    ix = [np.flatnonzero(inv == i) for i in range(len(u))]
    return [np.concatenate([ix[i] for i in rng.integers(0, len(u), len(u))]) for _ in range(B)]


def scores():
    RES.mkdir(exist_ok=True)
    lignes, graines, boot, geles, sans_pos = [], [], {}, {}, []
    preds = {}
    for tache in (vr.D, vr.P):
        t = vr.table(tache).set_index("tree_id")
        dispo = [v for v in noms(tache) if all((vr.SCORES / f"{v}_r{k}_g{g}.npz").exists() for k in range(K) for g in range(G))]
        print(tache, "variantes complètes :", dispo)
        P = t[["x", "y", "spatial_block", "region", "etat", "target"]].copy()
        for k in range(K):
            tir = None
            for v in dispo:
                d = charger(v, k); m = d["m"]; y, s = d["yt"][m], d["st"][m]
                P.loc[d["id"], v] = np.round(d["st"], 5)
                if tir is None:
                    bl = t.loc[d["id"][m], "spatial_block"].to_numpy()
                    tir = tirages(bl, np.random.default_rng(vr.SEED + k)); bons = [i for i, q in enumerate(tir) if 0 < y[q].sum()]
                    sans_pos.append({"tache": tache, "region": k, "arbres": len(y), "positifs": int(y.sum()), "prevalence": y.mean(),
                                     "blocs": len(np.unique(bl)), "blocs_avec_positifs": len(np.unique(bl[y == 1])),
                                     "tirages_sans_positif": B - len(bons), "ambigus": int((~m).sum())})
                ba = np.full(B, np.nan)
                for i in bons:
                    ba[i] = average_precision_score(y[tir[i]], s[tir[i]])
                boot[(v, k)] = ba
                th = geles[(v, k)] = seuils_geles(d, tache)
                r = {"tache": tache, "variante": v, "region": k, "ap_val": average_precision_score(d["yv"], d["sv"]),
                     "ap_val_moy_graines": np.mean(d["ap_val_graines"]), "ap_test": average_precision_score(y, s),
                     "ap_test_moy_graines": np.mean(d["ap_test_graines"]), "ap_test_et_graines": np.std(d["ap_test_graines"], ddof=1),
                     "ic_bas": np.nanpercentile(ba, 2.5), "ic_haut": np.nanpercentile(ba, 97.5), "roc_test": roc_auc_score(y, s),
                     "prevalence": y.mean(), "seuil_f1": th["f1"]}
                r |= {f"f1_{a}": b for a, b in au_seuil(y, s, th["f1"]).items()}
                for b in BUDGETS[tache]:
                    n = f"b{int(b * 100)}"
                    r |= {f"{n}_top_{a}": c for a, c in top(y, s, b).items()} | {f"{n}_gele_{a}": c for a, c in au_seuil(y, s, th[n]).items()}
                lignes.append(r)
        P.reset_index().to_csv(RES / f"predictions_par_arbre_{tache}.csv.gz", index=False)
        preds[tache] = P
    d = pd.DataFrame(lignes); d.to_csv(RES / "par_region.csv", index=False)
    pd.DataFrame(sans_pos).to_csv(RES / "effectifs_test.csv", index=False)

    resume = []
    for (tache, v), q in d.groupby(["tache", "variante"], sort=False):
        bm = np.nanmean([boot[(v, k)] for k in range(K)], 0)
        r = {"tache": tache, "variante": v, "ap_val": q.ap_val_moy_graines.mean(), "ap_test": q.ap_test.mean(), "et_regions": q.ap_test.std(ddof=1),
             "min": q.ap_test.min(), "max": q.ap_test.max(), "ic_bas": np.percentile(bm, 2.5), "ic_haut": np.percentile(bm, 97.5),
             "ap_test_moy_graines": q.ap_test_moy_graines.mean(), "roc_test": q.roc_test.mean(), "gain_hasard": (q.ap_test / q.prevalence).mean()}
        for b in ("b2", "b5", "b20"):
            if f"{b}_top_vp" in q and q[f"{b}_top_vp"].notna().all():
                for mode in ("top", "gele"):
                    r |= {f"{b}_{mode}_inspectes": q[f"{b}_{mode}_inspectes"].sum(), f"{b}_{mode}_vp": q[f"{b}_{mode}_vp"].sum(),
                          f"{b}_{mode}_precision": q[f"{b}_{mode}_vp"].sum() / q[f"{b}_{mode}_inspectes"].sum(),
                          f"{b}_{mode}_rappel_moyen": q[f"{b}_{mode}_rappel"].mean()}
        r |= {"f1_alertes": q.f1_inspectes.sum(), "f1_vp": q.f1_vp.sum(), "f1_precision": q.f1_vp.sum() / q.f1_inspectes.sum(), "f1_rappel_moyen": q.f1_rappel.mean()}
        resume.append(r)
    S = pd.DataFrame(resume); S.to_csv(RES / "resume.csv", index=False)

    ref = {vr.D: "deux_dates", vr.P: "p_cnn2020"}
    paires = [(v, ref[t]) for t, v in zip(S.tache, S.variante) if v != ref[t]] + [("gru", "seule_2021"), ("gru", "trois_dates"), ("p_gru", "p_siamese"),
              ("trois_dates", "hybride"), ("photo_aug", "aug_forte"), ("recale_photo", "photo"),
              ("ml_logistique", "hybride"), ("ml_logistique", "recale"), ("mlr_logistique", "ml_logistique"), ("combine", "hybride"), ("combine", "recale"),
              ("combine", "ml_logistique"), ("combine", "mlr_logistique"), ("combine", "mlra_logistique"), ("mlra_logistique", "mlr_logistique"), ("mlr_logistique", "recale"), ("p_ml_logistique", "p_siamese")]
    comp = []
    for a, b in dict.fromkeys(paires):
        if (a, 0) not in boot or (b, 0) not in boot:
            continue
        diff = np.nanmean([boot[(a, k)] - boot[(b, k)] for k in range(K)], 0)
        da = d[d.variante == a].set_index("region").ap_test - d[d.variante == b].set_index("region").ap_test
        dv = S.set_index("variante").ap_val
        comp.append({"a": a, "b": b, "ecart_val": dv[a] - dv[b], "ecart_test": da.mean(), "ic_bas": np.percentile(diff, 2.5), "ic_haut": np.percentile(diff, 97.5),
                     "regions_gagnees": int((da > 0).sum()), "significatif": bool(np.percentile(diff, 2.5) > 0 or np.percentile(diff, 97.5) < 0)})
    C = pd.DataFrame(comp); C.to_csv(RES / "comparaisons_appariees.csv", index=False)

    # choix sur validation, pli par pli (le test n'intervient pas)
    ch = []
    for nom, cand in {"architectures_et_pertes": ["deux_dates", "trois_dates", "hybride"],
                      "toutes_disparition": [v for v in noms(vr.D) if (v, 0) in boot],
                      "precoce": [v for v in noms(vr.P) if (v, 0) in boot]}.items():
        q = d[d.variante.isin(cand)]
        if q.empty:
            continue
        i = q.groupby("region").ap_val_moy_graines.idxmax()
        for j in i:
            ch.append({"groupe": nom, "region": d.region[j], "choisie": d.variante[j], "ap_val": d.ap_val_moy_graines[j], "ap_test": d.ap_test[j]})
    H = pd.DataFrame(ch); H.to_csv(RES / "choix_sur_validation.csv", index=False)

    # arbres ambigus : scores comparés aux présentes et aux disparues
    P = preds[vr.D]
    amb = P[["etat", "target", "deux_dates"]].assign(rang=P.groupby("region").deux_dates.rank(pct=True)).groupby(["target", "etat"]).agg(
        arbres=("rang", "size"), score_median=("deux_dates", "median"), rang_median=("rang", "median"),
        part_top5=("rang", lambda r: (r > 0.95).mean())).reset_index()
    amb.to_csv(RES / "arbres_ambigus.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60)
    print(S[["tache", "variante", "ap_val", "ap_test", "et_regions", "min", "max", "ic_bas", "ic_haut", "roc_test", "gain_hasard"]].round(3).to_string())
    print(S[[c for c in S if c == "variante" or c[:3] in ("b2_", "b5_", "b20")]].round(3).T.to_string())
    print(C.round(3).to_string()); print(H.round(3).to_string()); print(amb.round(3).to_string()); print(pd.DataFrame(sans_pos).round(4).to_string())


# ------------------------------------------------------------------------------------------------ robustesse
def perturbations():
    def contraste(b, c):
        m = b.mean((1, 2, 3), keepdims=True); return np.clip((b - m) * c + m, 0, 1)

    def ombre(b):
        rng = np.random.default_rng(vr.SEED); b = b.copy(); k = rng.integers(0, 4, len(b))
        for q, s in enumerate((np.s_[:, :, :16], np.s_[:, :, 16:], np.s_[:, :, :, :16], np.s_[:, :, :, 16:])):
            z = b[k == q]; z[s] *= 0.5; b[k == q] = z
        return b
    return {"reference": lambda b: b, "2021 plus claire (x1,2)": lambda b: np.clip(b * 1.2, 0, 1), "2021 plus sombre (x0,8)": lambda b: b * 0.8,
            "contraste 2021 x0,7": lambda b: contraste(b, 0.7), "gamma 1,25 sur 2021": lambda b: b ** 1.25, "ombre portee sur 2021": ombre}


def robustesse():
    import torch
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t = vr.table(vr.D); lignes = []
    choix = sys.argv[2:] or ["deux_dates", "trois_dates", "hybride", "gru", "aug_forte", "photo", "photo_aug", "recale", "recale_photo", "combine",
                             "ml_logistique", "mlr_logistique", "mlra_logistique"]
    for v in choix:
        lin = v.startswith("ml"); cfg = vr._v(vr.D, [2019, 2021], recale=v.startswith("mlr")) if lin else vr.VARIANTES[v]
        Z = vr.descripteurs(vr.patches(cfg, t)) if lin else None; pi = t.patch_index.to_numpy()
        for k in range(K):
            te = np.flatnonzero(t[f"pli_{k}"].to_numpy() == "test"); tt = t.iloc[te].reset_index(drop=True)
            brut = [np.load(vr.CORRIGE if (cfg["recale"] and a == 2021) else vr.PATCHES / f"oqds_rgb32_{a}.npy", mmap_mode="r")[pi[te]] for a in cfg["dates"]]
            d = charger(v, k); m = d["m"]; th = seuils_geles(d, vr.D); y = d["yt"][m]
            ck = [] if lin else [torch.load(vr.MODELES / f"{v}_r{k}_g{g}.pt", weights_only=False, map_location=dev) for g in range(G)]
            if lin:
                from sklearn.linear_model import LogisticRegression
                from sklearn.pipeline import make_pipeline
                from sklearn.preprocessing import StandardScaler
                tr = np.flatnonzero(t[f"pli_{k}"].to_numpy() == "train")
                if v.startswith("mlra"):
                    import joblib
                    regs = [joblib.load(vr.MODELES / f"{v}_r{k}_g{g}.joblib") for g in range(G)]
                else:
                    regs = [make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000)).fit(Z[tr], t.target.to_numpy()[tr])]
            for nom, f in perturbations().items():
                b = brut[-1]
                if nom != "reference":
                    b = np.concatenate([np.round(f(b[lo:lo + 4096].astype(np.float32) / 255) * 255) for lo in range(0, len(b), 4096)]).astype(np.uint8)
                X = brut[:-1] + [b]
                if cfg["photo"]:
                    X = [X[0]] + [vr.photometrie(X[0], z, tt) for z in X[1:]]
                s = []
                for c in ck:
                    mo = vr.creer_modele(cfg).to(dev); mo.load_state_dict(c["etat"])
                    M, S = (torch.tensor(c[q], dtype=torch.float32, device=dev).view(1, 3, 1, 1) for q in ("mean", "std"))
                    s.append(vr.scorer(mo, X, np.arange(len(te)), M, S, dev))
                if lin:
                    q = vr.descripteurs(X); s = [reg.predict_proba(q)[:, 1] for reg in regs]
                s = np.mean(s, 0)
                if nom == "reference":
                    assert np.abs(s - d["st"]).max() < 2e-3, (v, k, np.abs(s - d["st"]).max())
                r = {"variante": v, "region": k, "perturbation": nom, "ap": average_precision_score(y, s[m]), "arbres": len(y)}
                for n in ("f1", "b2", "b5"):
                    r |= {f"{n}_{a}": c for a, c in au_seuil(y, s[m], th[n]).items()}
                lignes.append(r)
        print(v, flush=True)
    d = pd.DataFrame(lignes); f = RES / "robustesse_par_region.csv"
    if sys.argv[2:] and f.exists():                                    # calcul partiel : on complète le fichier existant
        a = pd.read_csv(f); d = pd.concat([a[~a.variante.isin(choix)], d], ignore_index=True)
    d.to_csv(f, index=False)
    q = d.groupby(["variante", "perturbation"], sort=False).agg(ap=("ap", "mean"), f1_alertes=("f1_inspectes", "sum"), f1_vp=("f1_vp", "sum"),
                                                                f1_rappel=("f1_rappel", "mean"), b2_alertes=("b2_inspectes", "sum"), b2_vp=("b2_vp", "sum"),
                                                                b2_rappel=("b2_rappel", "mean"), b5_alertes=("b5_inspectes", "sum"), b5_vp=("b5_vp", "sum"),
                                                                b5_rappel=("b5_rappel", "mean")).reset_index()
    for b in ("f1", "b2", "b5"):
        q[f"{b}_precision"] = q[f"{b}_vp"] / q[f"{b}_alertes"]
    q.to_csv(RES / "robustesse.csv", index=False)
    print(q.pivot(index="variante", columns="perturbation", values="ap").round(3).to_string())
    print(q.pivot(index="variante", columns="perturbation", values="b5_alertes").to_string())


# ------------------------------------------------------------------------------------------------ recalage
def recalage():
    import recalage_oqds_experimental as r
    t = vr.table(vr.D); g = pd.read_csv(vr.ROOT / "outputs/recalage_oqds_experimental/phase27/gel/correction_par_arbre.csv")
    assert (t.tree_id.to_numpy() == g.tree_id.to_numpy()).all()
    g["region"] = t.region
    L, F = r.charger_luminances(); out = []
    for k, q in g.groupby("region"):
        e = q[q.eligible]; s = e.sample(min(len(e), 5000), random_state=vr.SEED)
        P = pd.DataFrame({"x": s.x, "y": s.y, "r": (r.Y0 - s.y) / 0.5, "c": (s.x - r.X0) / 0.5, "split": "test",
                          "cellule": (s.x // 1000).astype(int) * 10000 + (s.y // 1000).astype(int)}).reset_index(drop=True)
        a = r.residus_arbre_par_arbre(P, L, F, 2021, np.zeros((len(P), 2)))
        b = r.residus_arbre_par_arbre(P, L, F, 2021, np.c_[s.dl_applique, s.dc_applique].astype(float))
        out.append({"region": k, "arbres": len(q), "part_corrigee": q.eligible.mean(), "deplacement_median_m": 0.5 * e.norme_decalage_px.median(),
                    "residu_median_avant_px": a["residu_mediane_px"], "residu_median_apres_px": b["residu_mediane_px"],
                    "part_residu_inf_2px_avant": a["residu_part_inf_2px"], "part_residu_inf_2px_apres": b["residu_part_inf_2px"],
                    "bien_apparies_avant": a["part_bien_apparies"], "bien_apparies_apres": b["part_bien_apparies"]})
        print(out[-1], flush=True)
    pd.DataFrame(out).to_csv(RES / "recalage_par_region.csv", index=False)


if __name__ == "__main__":
    {"scores": scores, "robustesse": robustesse, "recalage": recalage}[sys.argv[1]]()
