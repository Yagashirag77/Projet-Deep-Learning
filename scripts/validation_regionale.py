"""OLV-6 — validation sur régions séparées avec tampon de 50 m (remarques du professeur, §1.1, 1.2, 2.1, 2.2 et 2.3).

    python scripts/validation_regionale.py protocole     # partitions + protocole figés avant tout entraînement
    python scripts/validation_regionale.py entrainer     # réseaux (GPU si disponible) ; reprend où il s'est arrêté
    python scripts/validation_regionale.py classique     # modèles classiques sur texture + différences RGB des mêmes patches

Partitions : 5 régions (k-moyennes, les mêmes que experiments_regions.py). Pli k : test = région k, validation = région
(k+1) mod 5, entraînement = les 3 autres. Tampon de 50 m entre les TROIS parties.

Tâche « disparition » : couronne présente en 2019, disparue en 2021 (2021 est observée).
Tâche « precoce »     : couronne présente en 2020, disparue en 2021, prédite avec 2019–2020 SEULEMENT (entrées, filtre,
                        normalisation) ; 2021 ne sert qu'à l'étiquette.
Arbres ambigus (étiquette négative mais année de retrait renseignée, ou positive sans année) : target = -1, jamais utilisés
pour entraîner ou choisir ; seuls leurs scores de test sont enregistrés.

Même budget, mêmes hyperparamètres et mêmes 3 graines pour toutes les variantes ; époque retenue sur validation.
Sorties : outputs/validation_regionale/ (aucun ancien résultat n'est modifié).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
PATCHES = PROC / "runs" / "improved_v1"
CORRIGE = PROC / "runs" / "phase27_recalage" / "oqds_rgb32_2021_corrige.npy"
OUT = ROOT / "outputs" / "validation_regionale"
MODELES, SCORES, HIST = OUT / "modeles", OUT / "scores", OUT / "historiques"
N_REGIONS, TAMPON_M, N_GRAINES, SEED = 5, 50.0, 3, 20261106
MAX_EPOCHS, PATIENCE, BATCH = 40, 7, 256


def _v(tache, dates, fusion="siamese", contrastive=0.0, aug="base", photo=False, recale=False):
    return dict(tache=tache, dates=dates, fusion=fusion, contrastive=contrastive, aug=aug, photo=photo, recale=recale)


D, P = "disparition", "precoce"
VARIANTES = {
    # §2.1 : architectures et pertes
    "deux_dates": _v(D, [2019, 2021]),
    "trois_dates": _v(D, [2019, 2020, 2021]),
    "hybride": _v(D, [2019, 2021], contrastive=0.5),
    "mlp_concat": _v(D, [2019, 2021], fusion="concat"),
    "seule_2021": _v(D, [2021]),
    "gru": _v(D, [2019, 2020, 2021], fusion="gru3"),
    # §2.3 : alerte précoce causale
    "p_siamese": _v(P, [2019, 2020]),
    "p_cnn2020": _v(P, [2020]),
    "p_gru": _v(P, [2019, 2020], fusion="gru"),
    # §2.2 : robustesse (à comparer à deux_dates)
    "aug_forte": _v(D, [2019, 2021], aug="forte"),
    "photo": _v(D, [2019, 2021], photo=True),
    "recale": _v(D, [2019, 2021], recale=True),
    "recale_photo": _v(D, [2019, 2021], recale=True, photo=True),
    "photo_aug": _v(D, [2019, 2021], photo=True, aug="forte"),
    # complément décidé APRÈS lecture des premiers résultats (voir protocole_complement.json) : réunit les trois améliorations
    # dont l'AP de validation moyenne dépasse celle de deux_dates (hybride, recale, aug_forte)
    "combine": _v(D, [2019, 2021], contrastive=0.5, recale=True, aug="forte"),
}


# ------------------------------------------------------------------------------------------------ protocole
def construire_tables():
    qc = pd.read_csv(PROC / "oqds_qc_all.csv", low_memory=False)
    f = pd.read_csv(PROC / "oqds_features_splits.csv")
    reg = pd.read_csv(ROOT / "outputs/runs/improved_v1/experiments/regions/regions.csv")
    assert (f.tree_id.to_numpy() == reg.tree_id.to_numpy()).all()
    f["region"] = reg.region.to_numpy()
    ambigu = ((f.target == 0) & f.removal_year.notna()) | ((f.target == 1) & f.removal_year.isna())
    f["etat"] = np.where(f.removal_year.isna(), "presente", "retrait_" + f.removal_year.fillna(0).astype(int).astype(str))
    f["target_origine"] = f.target
    f["target"] = np.where(ambigu, -1, f.target)
    cols = ["tree_id", "patch_index", "x", "y", "spatial_block", "region", "etat", "target_origine", "target"]
    disp = f[cols].copy()

    noir = {}
    for an in (2019, 2020):
        a = np.load(PATCHES / f"oqds_rgb32_{an}.npy", mmap_mode="r")
        noir[an] = np.concatenate([(a[i:i + 8192, :, 8:24, 8:24] == 0).all(1).mean((1, 2)) for i in range(0, len(a), 8192)])
    dedans = qc.inside_all_rasters.astype(bool) & (qc.invalid_reason != "outside_or_patch_border")
    ok = (dedans & (qc.alpha_valid_fraction_2019 >= 0.8) & (qc.alpha_valid_fraction_2020 >= 0.8)
          & (noir[2019] <= 0.8) & (noir[2020] <= 0.8))
    futur = (qc.target == 1) & (qc.removal_year == 2020)          # dernière présence 2020, disparue en 2021
    stable = (qc.target == 0) & qc.removal_year.isna()
    p = qc[ok & (futur | stable)].copy()
    p["patch_index"], p["target_origine"] = p.index.to_numpy(), p.target
    p["target"] = futur[p.index].astype(int)
    p["etat"] = np.where(p.target == 1, "retrait_2020", "presente")
    centres = f.groupby("region")[["x", "y"]].mean().sort_index().to_numpy()
    p["region"] = ((p[["x", "y"]].to_numpy()[:, None] - centres[None]) ** 2).sum(-1).argmin(1)
    p["spatial_block"] = [f"{int(a // 250)}_{int(b // 250)}" for a, b in zip(p.x, p.y)]
    recup = ~qc.valid[p.index].astype(bool)
    info = {"disparition_arbres": int(len(disp)), "disparition_ambigus_negatif_avec_annee": int(((f.target_origine == 0) & ambigu).sum()),
            "disparition_ambigus_positif_sans_annee": int(((f.target_origine == 1) & ambigu).sum()),
            "precoce_arbres": int(len(p)), "precoce_arbres_recuperes_par_filtre_causal": int(recup.sum()),
            "precoce_positifs_recuperes": int((recup & (p.target == 1)).sum())}
    return {D: disp, P: p[cols].reset_index(drop=True)}, info


def plis(t):
    from scipy.spatial import cKDTree
    xy, r, net = t[["x", "y"]].to_numpy(), t.region.to_numpy(), (t.target >= 0).to_numpy()
    for k in range(N_REGIONS):
        te, va = r == k, r == (k + 1) % N_REGIONS
        tr = ~te & ~va
        d_te, d_va = cKDTree(xy[te]).query(xy)[0], cKDTree(xy[va]).query(xy)[0]
        s = np.full(len(t), "tampon", dtype=object)
        s[te] = "test"
        s[va & (d_te >= TAMPON_M)] = "val"
        s[tr & (d_te >= TAMPON_M) & (d_va >= TAMPON_M)] = "train"
        s[~net & ~te] = "ambigu"
        t[f"pli_{k}"] = s
        p = {n: xy[s == n] for n in ("train", "val", "test")}
        for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
            assert cKDTree(p[a]).query(p[b])[0].min() >= TAMPON_M, (k, a, b)
    return t


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def protocole():
    for d in (OUT, MODELES, SCORES, HIST):
        d.mkdir(parents=True, exist_ok=True)
    if (OUT / "protocole.json").exists():
        print("Protocole déjà figé : rien n'est réécrit."); return
    tables, info = construire_tables()
    lignes = []
    for nom, t in tables.items():
        t = plis(t)
        t.to_csv(OUT / f"partitions_{nom}.csv", index=False)
        for k in range(N_REGIONS):
            for s, g in t.groupby(f"pli_{k}"):
                lignes.append({"tache": nom, "pli": k, "partie": s, "arbres": int((g.target >= 0).sum()), "positifs": int((g.target == 1).sum()),
                               "ambigus": int((g.target < 0).sum()), "blocs": int(g.spatial_block.nunique()),
                               "blocs_avec_positifs": int(g[g.target == 1].spatial_block.nunique())})
    eff = pd.DataFrame(lignes); eff.to_csv(OUT / "effectifs.csv", index=False)
    json.dump({
        "fige_le": time.strftime("%Y-%m-%d %H:%M"), "regions": N_REGIONS, "tampon_m": TAMPON_M,
        "pli_k": "test = région k ; validation = région (k+1) mod 5 ; entraînement = les 3 autres",
        "graines": [SEED + 1000 * g for g in range(N_GRAINES)], "max_epochs": MAX_EPOCHS, "patience": PATIENCE, "batch": BATCH,
        "optimiseur": "AdamW lr=1e-3, wd=1e-4, ReduceLROnPlateau(0,5 ; 3) sur l'AP de validation",
        "perte": "BCE, pos_weight = sqrt(neg/pos) ; gru : entropie croisée 3 états pondérée (racine de l'inverse des fréquences)",
        "augmentation": {"base": "rotation/symétrie communes, gain et biais ±10 % indépendants par date (espace normalisé)",
                         "forte": "en plus, indépendamment par date : gain 0,75–1,3 ; contraste 0,7–1,25 ; gamma 0,8–1,25"},
        "photo": "chaque date est ramenée à la radiométrie locale de 2019 (gain et décalage par canal, cellules stables de 4 m des "
                 "blocs voisins de la même région), sans étiquette",
        "recale": "patches 2021 recalés de la phase 2.7 (gelés le 26/11/2026)",
        "variantes": VARIANTES,
        "metrique": "AP = average precision discrète (scikit-learn), pas d'intégration trapézoïdale ; score = moyenne des 3 graines",
        "choix": "AP de validation, par pli ; seuils et budgets fixés sur validation ; jamais sur le test",
        "reserve": "OQDS a déjà été consulté : estimation interne ; un test indépendant reste nécessaire.",
        "etiquettes": info, "sha256": {n: sha(OUT / f"partitions_{n}.csv") for n in tables},
    }, open(OUT / "protocole.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps(info, indent=1))
    print(eff.pivot_table(index=["tache", "pli"], columns="partie", values=["arbres", "positifs", "blocs_avec_positifs"]).fillna(0).astype(int).to_string())


def table(tache):
    prot = json.load(open(OUT / "protocole.json", encoding="utf-8"))
    p = OUT / f"partitions_{tache}.csv"
    assert sha(p) == prot["sha256"][tache], f"partition {tache} modifiée depuis le gel"
    return pd.read_csv(p, dtype={"spatial_block": str})


# ------------------------------------------------------------------------------------------------ normalisation photométrique
def photometrie(ref, b, t):
    """Ramène b (N,3,32,32 uint8) à la radiométrie de ref, par bloc de 250 m et par canal. N'utilise aucune étiquette."""
    def cellules(a):
        c = a.reshape(len(a), 3, 4, 8, 4, 8)
        return c.mean((3, 5), dtype=np.float32), (c.max(1) == 0).any((2, 4))       # (N,3,4,4), masque des cellules touchées par du noir
    ca, na = cellules(ref); cb, nb = cellules(b)
    ok = ~(na | nb)
    bx = (t.x.to_numpy() // 250).astype(int); by = (t.y.to_numpy() // 250).astype(int); reg = t.region.to_numpy()
    groupes = {}
    for i, c in enumerate(zip(reg, bx, by)):
        groupes.setdefault(c, []).append(i)

    def ajuster(idx):
        m = ok[idx]
        A, B = (np.moveaxis(c[idx], 1, -1)[m] for c in (ca, cb))                    # (n_cellules, 3)
        if len(A) < 300:
            return None
        garde = np.ones(len(A), bool)
        for _ in range(4):
            g = np.clip(B[garde].std(0) / np.maximum(A[garde].std(0), 1), 0.4, 2.5)
            o = np.median(B[garde] - g * A[garde], 0)
            r = np.abs(B - g * A - o).mean(1)
            garde = r <= np.median(r)                                               # moitié la plus stable entre les deux dates
        return g, o
    secours = {r: ajuster(np.flatnonzero(reg == r)) or (np.ones(3), np.zeros(3)) for r in np.unique(reg)}
    G, O = np.empty((len(b), 3), np.float32), np.empty((len(b), 3), np.float32)
    for (r, x, y), idx in groupes.items():
        vois = np.concatenate([groupes.get((r, x + i, y + j), []) for i in (-1, 0, 1) for j in (-1, 0, 1)]).astype(int)
        g, o = ajuster(vois) or secours[r]
        G[idx], O[idx] = g, o
    out = np.empty_like(b)
    for lo in range(0, len(b), 8192):
        s = slice(lo, lo + 8192)
        z = (b[s].astype(np.float32) - O[s][:, :, None, None]) / G[s][:, :, None, None]
        z = np.clip(np.round(z), 1, 255).astype(np.uint8)
        out[s] = np.where((b[s] == 0).all(1, keepdims=True), 0, z)                  # les pixels sans donnée restent noirs
    return out


_cache = {}


def patches(cfg, t):
    """Patches uint8 par date pour toute la table de la tâche."""
    cle = (cfg["tache"], tuple(cfg["dates"]), cfg["photo"], cfg["recale"])
    if cle not in _cache:
        _cache.clear()
        pi = t.patch_index.to_numpy()
        L = [np.ascontiguousarray(np.load(CORRIGE if (cfg["recale"] and d == 2021) else PATCHES / f"oqds_rgb32_{d}.npy", mmap_mode="r")[pi])
             for d in cfg["dates"]]
        if cfg["photo"]:
            L = [L[0]] + [photometrie(L[0], b, t) for b in L[1:]]
        _cache[cle] = L
    return _cache[cle]


# ------------------------------------------------------------------------------------------------ réseaux
def creer_modele(cfg):
    import torch
    from torch import nn
    argv, sys.argv = sys.argv, sys.argv[:1]
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import experiments_ablation as ea
    sys.argv = argv
    n = len(cfg["dates"])

    class Reseau(nn.Module):
        """Encodeur partagé du Siamese v2 ; fusion siamese (officielle), concat (MLP), gru (binaire) ou gru3 (3 états)."""
        def __init__(self):
            super().__init__()
            self.f = cfg["fusion"]
            if self.f == "siamese":
                self.net = ea.Variant(n)
            else:
                self.enc = ea.encoder(3, 16)
                if self.f == "concat":
                    self.head = nn.Sequential(nn.Linear(64 * n, 64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, 1))
                else:
                    self.gru = nn.GRU(64, 64, batch_first=True)
                    self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(64, 3 if self.f == "gru3" else 1))

        def forward(self, xs):
            if self.f == "siamese":
                return self.net(xs)
            z = [self.enc(x).flatten(1) for x in xs]
            if self.f == "concat":
                return self.head(torch.cat(z, 1)).squeeze(1)
            h, _ = self.gru(torch.stack(z, 1))
            return self.head(h) if self.f == "gru3" else self.head(h[:, -1]).squeeze(1)

        def score(self, xs):
            o = self(xs)
            return torch.softmax(o[:, -1], -1)[:, 2] if self.f == "gru3" else torch.sigmoid(o)
    return Reseau()


def etats3(t):
    """États par date (présente / disparaît à la date suivante / disparue), -100 = ignoré. Même règle que deperissement_temporel.py."""
    y = np.full((len(t), 3), -100, np.int64)
    e, g = t.etat.to_numpy(), t.target.to_numpy()
    y[(g == 0)] = [0, 0, 0]
    y[(g == 1) & (e == "retrait_2019")] = [1, 2, 2]
    y[(g == 1) & (e == "retrait_2020")] = [-100, 1, 2]
    return y


def scorer(model, X, idx, M, S, dev):
    import torch
    model.eval(); out = []
    with torch.inference_mode():
        for lo in range(0, len(idx), 2048):
            j = idx[lo:lo + 2048]
            out.append(model.score([(torch.from_numpy(x[j]).to(dev).float() / 255 - M) / S for x in X]).float().cpu())
    return torch.cat(out).numpy()


def augmenter(xs, gen, forte, M, S):
    """xs en [0,1]. Rotation/symétrie communes aux dates ; éclairage indépendant par date."""
    import torch
    n, dev = len(xs[0]), xs[0].device
    u = lambda a, b: a + (b - a) * torch.rand(n, 1, 1, 1, generator=gen, device=dev)
    k = torch.randint(0, 8, (n,), generator=gen, device=dev)
    out = []
    for x in xs:
        if forte:
            m = x.mean((1, 2, 3), keepdim=True)
            x = (((x - m) * u(0.7, 1.25) + m) * u(0.75, 1.3)).clamp(0, 1) ** u(0.8, 1.25)
        x = (x - M) / S
        o = torch.empty_like(x)
        for q in range(8):
            i = (k == q).nonzero().squeeze(1)
            z = x[i].flip(-1) if q >= 4 else x[i]
            o[i] = torch.rot90(z, q % 4, (-2, -1))
        out.append(o * u(0.9, 1.1) + u(-0.1, 0.1))
    return out


def un_entrainement(v, k, g, dev):
    import torch
    import torch.nn.functional as F
    from sklearn.metrics import average_precision_score, roc_auc_score
    cfg, job = VARIANTES[v], f"{v}_r{k}_g{g}"
    t = table(cfg["tache"]); X = patches(cfg, t)
    part = t[f"pli_{k}"].to_numpy(); cible = t.target.to_numpy()
    idx = {s: np.flatnonzero(part == s) for s in ("train", "val", "test")}
    tr = idx["train"]
    s1, s2, n = np.zeros(3), np.zeros(3), 0
    for a in X:
        for lo in range(0, len(tr), 4096):
            z = torch.from_numpy(a[tr[lo:lo + 4096]]).to(dev).double() / 255
            s1 += z.sum((0, 2, 3)).cpu().numpy(); s2 += (z * z).sum((0, 2, 3)).cpu().numpy(); n += len(z) * 1024
    mean = s1 / n; std = np.sqrt(np.maximum(s2 / n - mean ** 2, 1e-6))
    M, S = (torch.tensor(q, dtype=torch.float32, device=dev).view(1, 3, 1, 1) for q in (mean, std))
    Xt = [torch.from_numpy(a[tr]).to(dev) for a in X]
    y = cible[tr].astype(np.float32); Y = torch.from_numpy(y).to(dev)
    pw = torch.tensor(float(np.sqrt((y == 0).sum() / (y == 1).sum())), device=dev)
    if cfg["fusion"] == "gru3":
        y3 = etats3(t)[tr]; f3 = np.bincount(y3[y3 >= 0], minlength=3) / (y3 >= 0).sum()
        Y3, w3 = torch.from_numpy(y3).to(dev), torch.tensor(np.sqrt(f3.max() / f3), dtype=torch.float32, device=dev)

    graine = SEED + 1000 * g
    torch.manual_seed(graine); np.random.seed(graine)
    gen = torch.Generator(device=dev).manual_seed(graine)
    model = creer_modele(cfg).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=3)

    def perte(xs, j):
        if cfg["fusion"] == "gru3":
            return F.cross_entropy(model(xs).reshape(-1, 3), Y3[j].reshape(-1), weight=w3, ignore_index=-100)
        if not cfg["contrastive"]:
            return F.binary_cross_entropy_with_logits(model(xs), Y[j], pos_weight=pw)
        net = model.net
        z = [net.enc[0](x).flatten(1) for x in xs]
        logit = net.head(torch.cat([torch.abs(z[0] - z[1]), z[0] * z[1], z[1] - z[0]], 1)).squeeze(1)
        d = (F.normalize(z[0], dim=1) - F.normalize(z[1], dim=1)).norm(dim=1)
        c = ((1 - Y[j]) * d.pow(2) + pw * Y[j] * F.relu(1 - d).pow(2)).mean()
        return F.binary_cross_entropy_with_logits(logit, Y[j], pos_weight=pw) + cfg["contrastive"] * c

    hist, best, best_ep, etat, t0 = [], -1.0, 0, None, time.perf_counter()
    for ep in range(1, MAX_EPOCHS + 1):
        model.train(); total = torch.zeros((), device=dev); nb = 0
        ordre = torch.randperm(len(Y), generator=gen, device=dev)
        for lo in range(0, len(Y), BATCH):
            j = ordre[lo:lo + BATCH]
            xs = augmenter([x[j].float() / 255 for x in Xt], gen, cfg["aug"] == "forte", M, S)
            opt.zero_grad(set_to_none=True)
            l = perte(xs, j); l.backward(); opt.step(); total += l.detach(); nb += 1
        pm = float(total / nb)
        assert np.isfinite(pm), f"{job} : perte non finie"
        sv = scorer(model, X, idx["val"], M, S, dev); yv = cible[idx["val"]]
        ap = float(average_precision_score(yv, sv)); sched.step(ap)
        hist.append({"job": job, "epoque": ep, "perte_train": pm, "ap_val": ap, "roc_val": float(roc_auc_score(yv, sv)),
                     "duree_s": time.perf_counter() - t0})
        if ap > best:
            best, best_ep, etat = ap, ep, {a: b.detach().cpu().clone() for a, b in model.state_dict().items()}
        elif ep - best_ep >= PATIENCE:
            break
    model.load_state_dict(etat)
    sv, st = (scorer(model, X, idx[s], M, S, dev) for s in ("val", "test"))
    torch.save({"etat": etat, "mean": mean, "std": std, "cfg": cfg, "pli": k, "graine": graine}, MODELES / f"{job}.pt")
    pd.DataFrame(hist).to_csv(HIST / f"{job}.csv", index=False)
    enregistrer(job, sv, st, t, idx, best, best_ep, hist[-1]["duree_s"])
    return {"job": job, "ap_val": round(best, 4), "epoque": best_ep, "epoques": len(hist), "s": round(hist[-1]["duree_s"])}


def enregistrer(job, sv, st, t, idx, best, ep, duree):
    tmp = SCORES / f"_{job}.npz"                                   # écrit en dernier : sa présence = entraînement terminé
    ids, y = t.tree_id.to_numpy(), t.target.to_numpy()
    np.savez_compressed(tmp, val=sv, test=st, id_val=ids[idx["val"]], id_test=ids[idx["test"]], y_val=y[idx["val"]], y_test=y[idx["test"]],
                        epoque=ep, ap_val=best, duree_s=duree)
    tmp.replace(SCORES / f"{job}.npz")


def entrainer(a):
    import torch
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    noms = a.variantes or list(VARIANTES)
    ordre = [(v, k, g) for v in noms for g in range(N_GRAINES) for k in range(N_REGIONS)]
    reste = [j for j in ordre if not (SCORES / "{}_r{}_g{}.npz".format(*j)).exists()]
    print(f"{time.strftime('%H:%M')} — {len(reste)}/{len(ordre)} entraînements à faire sur {dev} (torch {torch.__version__})", flush=True)
    t0 = time.time()
    for i, j in enumerate(reste, 1):
        try:
            r = un_entrainement(*j, dev)
        except Exception as e:                                     # une erreur ne doit pas arrêter la nuit
            r = {"job": "{}_r{}_g{}".format(*j), "erreur": repr(e)}
        print(f"{time.strftime('%H:%M')} [{i}/{len(reste)}] {json.dumps(r, ensure_ascii=False)}", flush=True)
    print(f"FIN — {(time.time() - t0) / 3600:.2f} h", flush=True)


# ------------------------------------------------------------------------------------------------ modèles classiques
def descripteurs(X):
    """Statistiques RGB, texture (GLCM 16 niveaux, gradient) par date, puis différences entre les deux dates."""
    def une(a):
        f = []
        for z in (a, a[:, :, 8:24, 8:24]):
            q = z.reshape(len(z), 3, -1).astype(np.float32)
            f += [q.mean(2), q.std(2), np.percentile(q, 10, axis=2), np.percentile(q, 90, axis=2)]
            l = z.astype(np.float32).mean(1)
            gy, gx = np.diff(l, axis=1), np.diff(l, axis=2)
            f += [np.abs(gy).mean((1, 2))[:, None], np.abs(gx).mean((1, 2))[:, None]]
            c = (l // 16).astype(np.int64); n = len(c)
            G = np.zeros((n, 256), np.float32)
            for u, w in ((c[:, :, :-1], c[:, :, 1:]), (c[:, :-1], c[:, 1:])):
                code = (u * 16 + w).reshape(n, -1) + np.arange(n)[:, None] * 256
                G += np.bincount(code.ravel(), minlength=n * 256).reshape(n, 256)
            G /= G.sum(1, keepdims=True)
            i, j = np.divmod(np.arange(256), 16)
            mi, mj = G @ i, G @ j
            si, sj = np.sqrt(np.maximum(G @ i ** 2 - mi ** 2, 1e-6)), np.sqrt(np.maximum(G @ j ** 2 - mj ** 2, 1e-6))
            f.append(np.c_[G @ (i - j) ** 2, G @ (1 / (1 + (i - j) ** 2)), (G ** 2).sum(1), -(G * np.log(G + 1e-9)).sum(1),
                           (G @ (i * j) - mi * mj) / (si * sj)])
        return np.concatenate(f, 1)
    F = [np.concatenate([une(x[lo:lo + 4096]) for lo in range(0, len(x), 4096)]) for x in X]
    if len(X) == 1:
        return F[0].astype(np.float32)
    dif = []
    for lo in range(0, len(X[0]), 4096):
        a, b = (x[lo:lo + 4096].astype(np.float32) for x in X)
        e = b - a; ca, cb = (z - z.mean((2, 3), keepdims=True) for z in (a, b))
        ncc = (ca * cb).mean((2, 3)) / np.maximum(ca.std((2, 3)) * cb.std((2, 3)), 1e-3)
        dif.append(np.c_[np.abs(e).mean((2, 3)), e.std((2, 3)), np.abs(e[:, :, 8:24, 8:24]).mean((2, 3)), ncc])
    return np.concatenate([*F, F[1] - F[0], np.concatenate(dif)], 1).astype(np.float32)


def classique(_):
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    for tache, dates, pre in ((D, [2019, 2021], "ml"), (P, [2019, 2020], "p_ml"), (D, [2019, 2021], "mlr")):      # mlr : 2021 recalée (complément)
        t = table(tache); Z = descripteurs(patches(_v(tache, dates, recale=pre == "mlr"), t)); cible = t.target.to_numpy()
        print(tache, Z.shape, flush=True)
        fab = {"logistique": lambda g: make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000)),
               "foret": lambda g: RandomForestClassifier(400, min_samples_leaf=5, class_weight="balanced_subsample", n_jobs=12, random_state=g),
               "boosting": lambda g: HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, l2_regularization=1.0, random_state=g,
                                                                    early_stopping=False)}
        for k in range(N_REGIONS):
            part = t[f"pli_{k}"].to_numpy(); idx = {s: np.flatnonzero(part == s) for s in ("train", "val", "test")}
            for nom, fa in fab.items():
                for g in range(N_GRAINES):
                    job = f"{pre}_{nom}_r{k}_g{g}"
                    if (SCORES / f"{job}.npz").exists():
                        continue
                    t0 = time.perf_counter(); m = fa(SEED + 1000 * g).fit(Z[idx["train"]], cible[idx["train"]])
                    sv, st = (m.predict_proba(Z[idx[s]])[:, 1] for s in ("val", "test"))
                    ap = float(average_precision_score(cible[idx["val"]], sv))
                    enregistrer(job, sv, st, t, idx, ap, 0, time.perf_counter() - t0)
                    print(job, round(ap, 4), f"{time.perf_counter() - t0:.0f} s", flush=True)


def classique_aug(_):
    """Régression logistique (2021 recalée) avec la même augmentation d'éclairage « forte » que le réseau : contrôle équitable de la
    stabilité des seuils. Ajouté après lecture de la robustesse, donc exploratoire. Train = original + 3 copies perturbées par date."""
    import joblib
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    t = table(D); X = patches(_v(D, [2019, 2021], recale=True), t); cible = t.target.to_numpy(); Z = descripteurs(X)

    def perturber(a, rng):
        out = np.empty_like(a)
        for lo in range(0, len(a), 4096):
            x = a[lo:lo + 4096].astype(np.float32) / 255; m = x.mean((1, 2, 3), keepdims=True)
            u = lambda p, q: rng.uniform(p, q, (len(x), 1, 1, 1)).astype(np.float32)
            out[lo:lo + 4096] = np.round(np.clip(((x - m) * u(0.7, 1.25) + m) * u(0.75, 1.3), 0, 1) ** u(0.8, 1.25) * 255)
        return out
    for g in range(N_GRAINES):
        rng = np.random.default_rng(SEED + 1000 * g)
        A = [Z] + [descripteurs([perturber(np.asarray(x), rng) for x in X]) for _ in range(3)]
        for k in range(N_REGIONS):
            part = t[f"pli_{k}"].to_numpy(); idx = {s: np.flatnonzero(part == s) for s in ("train", "val", "test")}
            t0 = time.perf_counter(); tr = idx["train"]
            m = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000)).fit(
                np.concatenate([z[tr] for z in A]), np.tile(cible[tr], len(A)))
            sv, st = (m.predict_proba(Z[idx[s]])[:, 1] for s in ("val", "test"))
            ap = float(average_precision_score(cible[idx["val"]], sv)); job = f"mlra_logistique_r{k}_g{g}"
            joblib.dump(m, MODELES / f"{job}.joblib"); enregistrer(job, sv, st, t, idx, ap, 0, time.perf_counter() - t0)
            print(job, round(ap, 4), f"{time.perf_counter() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["protocole", "entrainer", "classique", "classique_aug"])
    ap.add_argument("--variantes", nargs="*")
    a = ap.parse_args()
    {"protocole": lambda _: protocole(), "entrainer": entrainer, "classique": classique, "classique_aug": classique_aug}[a.mode](a)
