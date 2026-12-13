"""Ouverture UNIQUE des 6 zones de test (voir outputs/pouilles/PROTOCOLE.md).

Exige choix_fige.json, pose un verrou avant de lire la première image et refuse de tourner une seconde fois.
Usage : python scripts/pouilles_test.py
"""
import hashlib, json, sys, time
from pathlib import Path
import joblib, numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import pouilles_modeles as pm


def bootstrap(p, a, b, n=2000):
    """Écart d'AP (a - b) : tirage des zones, puis des arbres dans chaque zone. Les paires d'un même arbre restent ensemble."""
    rng = np.random.default_rng(0); y = p.y.to_numpy(); A, B, D = [], [], []
    Z = [[g.to_numpy() for _, g in pd.Series(np.arange(len(q)), index=q.index).groupby(q.arbre.to_numpy())] for _, q in p.groupby("zone")]
    pos = {i: k for k, i in enumerate(p.index)}
    Z = [[np.array([pos[q.index[j]] for j in arb]) for arb in z] for z, (_, q) in zip(Z, p.groupby("zone"))]
    for _ in range(n):
        i = np.concatenate([z[k] for z in (Z[j] for j in rng.integers(len(Z), size=len(Z))) for k in rng.integers(len(z), size=len(z))])
        if y[i].sum() == 0: continue
        A.append(pm.ap(y[i], a[i])); B.append(pm.ap(y[i], b[i])); D.append(A[-1] - B[-1])
    q = lambda v: [round(float(x), 4) for x in np.percentile(v, (2.5, 97.5))]
    return q(A), q(B), q(D)


def budget(y, s, part):
    k = max(1, int(round(part * len(y)))); o = np.argsort(-s, kind="stable")[:k]
    return dict(inspectes=k, trouves=int(y[o].sum()), precision=round(float(y[o].mean()), 4), rappel=round(float(y[o].sum() / max(1, y.sum())), 4))


def main():
    choix = json.loads((pm.OUT / "choix_fige.json").read_text(encoding="utf8"))["choix"]; verrou = pm.OUT / "test_ouvert.json"
    assert not verrou.exists(), "Le test a déjà été ouvert : il ne peut pas servir une seconde fois."
    v = pd.read_csv(pm.OUT / "validation.csv"); t = pd.read_csv(pm.OUT / "etiquettes.csv"); t = t[t.role == "test"].reset_index(drop=True); assert t.zone.nunique() == 6
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"; mods = {}
    for r in v.itertuples():                                                    # tout doit se charger AVANT l'ouverture
        if r.famille == "classique": mods[r.tache, r.modele] = joblib.load(pm.MOD / f"{r.tache}_{r.modele}.joblib")
        else: mods[r.tache, r.modele] = [torch.load(pm.MOD / f"{r.tache}_{r.modele}_g{g}.pt", map_location="cpu") for g in pm.GRAINES]
    sha = lambda f: hashlib.sha256(f.read_bytes()).hexdigest()
    verrou.write_text(json.dumps(dict(ouvert_le=time.strftime("%Y-%m-%d %H:%M:%S"), choix=choix, etiquettes_sha256=sha(pm.OUT / "etiquettes.csv"),
                                      protocole_sha256=sha(pm.OUT / "PROTOCOLE.md")), ensure_ascii=False, indent=2), encoding="utf8")
    X, _ = pm.vignettes(t); res, L, Zs, G = {}, [], [], []
    for tache in pm.TACHES:
        p = pm.paires(t, tache); y = p.y.to_numpy(); S = {}; t0 = time.time(); F = pm.tableau(X, p); tf = time.time() - t0
        for r in v[v.tache == tache].itertuples():
            m = mods[tache, r.modele]; t0 = time.time()
            if r.famille == "classique": s = np.mean([q.predict_proba(F)[:, 1] for q in m], 0); dt = time.time() - t0 + tf
            else:
                s = []; taille = pm.RESEAUX[r.modele][4]
                for e in m: n = pm.reseau(r.modele).to(dev); n.load_state_dict(e); s.append(pm.predire(n, X, p, taille, dev))
                s = np.mean(s, 0); dt = time.time() - t0
            S[r.modele] = s; G.append(p.assign(tache=tache, modele=r.modele, score=s).drop(columns=["i", "role"]))
            L.append(dict(tache=tache, modele=r.modele, famille=r.famille, retenu=r.modele in choix[tache].values(), ap_val=r.ap_val, ap_test=round(pm.ap(y, s), 4),
                          paires=len(y), positifs=int(y.sum()), hasard=round(float(y.mean()), 4), s_pour_1000_paires=round(1000 * dt / len(y), 2),
                          **{f"{k}_{int(100*b)}": w for b in (.05, .2) for k, w in budget(y, s, b).items()}))
            for z, g in p.groupby("zone"): Zs.append(dict(tache=tache, modele=r.modele, zone=z, paires=len(g), positifs=int(g.y.sum()), ap=round(pm.ap(g.y, s[g.index]), 4)))
        d, c = choix[tache]["reseau"], choix[tache]["classique"]; ia, ib, ic = bootstrap(p, S[d], S[c]); e = pm.ap(y, S[d]) - pm.ap(y, S[c])
        res[tache] = dict(reseau=d, classique=c, ap_reseau=round(pm.ap(y, S[d]), 4), ic_reseau=ia, ap_classique=round(pm.ap(y, S[c]), 4), ic_classique=ib, ecart=round(e, 4), ic_ecart=ic,
                          conclusion="réseau meilleur" if ic[0] > 0 else "modèle classique meilleur" if ic[1] < 0 else "écart non démontré")
    pd.DataFrame(L).to_csv(pm.OUT / "test_resultats.csv", index=False); pd.DataFrame(Zs).to_csv(pm.OUT / "test_par_zone.csv", index=False)
    pd.concat(G).round(5).to_csv(pm.OUT / "test_scores.csv", index=False)
    (pm.OUT / "test_comparaison.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf8")
    print(pd.DataFrame(L).to_string(index=False)); print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
