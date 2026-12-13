"""Entraînement et comparaison sur les orthophotos des Pouilles (voir outputs/pouilles/PROTOCOLE.md).

Usage (environnement GPU) :
    python scripts/pouilles_modeles.py preparer                 vignettes des zones train et val seulement
    python scripts/pouilles_modeles.py classique                régression logistique et boosting, avec et sans augmentation
    python scripts/pouilles_modeles.py reseaux [NOM ...]        Siamese de zéro, ConvNeXt-Tiny, ViT-S DINOv2 (3 graines)
    python scripts/pouilles_modeles.py choisir                  fige UN modèle classique et UN réseau, sur la validation
Les zones de test ne sont lues que par pouilles_test.py.
"""
import json, sys, time
from pathlib import Path
import cv2, joblib, numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import pouilles_arbres as pa

OUT = pa.OUT; CACHE = pa.R / "data/nouvelles_donnees/pouilles_cache"; MOD = pa.R / "data/nouvelles_donnees/pouilles_modeles"
ANS = [2013, 2016, 2019, 2023]; DEMI = 80; C = 128; GRAINES = [0, 1, 2]
TACHES = {"detection": [(2016, 2019, 2019), (2019, 2023, 2023), (2016, 2023, 2023)],      # (date 1, date 2, date prédite)
          "anticipation": [(2013, 2016, 2019), (2016, 2019, 2023)]}
RESEAUX = {"siamese_zero": (None, 1e-3, 1e-3, 40, 128), "convnext": ("convnext_tiny.fb_in22k", 3e-5, 5e-4, 15, 224),
           "dinov2": ("vit_small_patch14_dinov2.lvd142m", 1e-5, 5e-4, 15, 224)}           # poids, lr réseau, lr tête, époques, taille


# ---------------------------------------------------------------- données
def decalage(ref, im):
    """Décalage (px à 0,2 m) de im par rapport à ref, par corrélation de phase sur 120 m. Rejeté si incertain ou supérieur à 6 m."""
    f = lambda a: cv2.GaussianBlur(cv2.resize(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA), (0, 0), 1).astype(np.float32)
    a, b = f(ref), f(im); (dx, dy), p = cv2.phaseCorrelate(a, b, cv2.createHanningWindow(a.shape[::-1], cv2.CV_32F))
    return (2 * dx, 2 * dy, p) if p > .03 and np.hypot(dx, dy) * 2 < 30 else (0., 0., p)


def vignettes(t):
    """N x 4 dates x 160 x 160 x 3. Chaque date est recalée sur la précédente : aucune image future n'intervient."""
    X = np.zeros((len(t), 4, 2 * DEMI, 2 * DEMI, 3), np.uint8); S = np.zeros((len(t), 4, 3), np.float32); W = 300
    for z, g in t.groupby("zone"):
        m = [cv2.copyMakeBorder(pa.mosaique(z, a), W + 40, W + 40, W + 40, W + 40, cv2.BORDER_REFLECT) for a in ANS]
        for r in g.itertuples():
            cx, cy, sx, sy = r.col + W + 40, r.lig + W + 40, 0., 0.
            for k in range(4):
                if k:
                    win = lambda q, x, y: m[q][y - W:y + W, x - W:x + W]
                    px, py = int(round(cx + sx)), int(round(cy + sy)); dx, dy, p = decalage(win(k - 1, px, py), win(k, px, py))
                    sx, sy = np.clip(sx + dx, -39, 39), np.clip(sy + dy, -39, 39); S[r.Index, k] = sx, sy, p
                X[r.Index, k] = cv2.getRectSubPix(m[k], (2 * DEMI, 2 * DEMI), (float(cx + sx), float(cy + sy)))
    return X, S


def paires(t, tache):
    """Une ligne par (arbre, date 1, date 2). Pour l'anticipation, l'état à la date 2 doit être encore vert ou partiel."""
    L = []
    for a1, a2, cible in TACHES[tache]:
        av = a2 if tache == "anticipation" else a1
        g = t[(t.pas_olivier == 0) & t[f"e{av}"].isin([1, 2]) & t[f"e{cible}"].isin([1, 2, 3, 4])]
        L.append(pd.DataFrame(dict(i=g.index, arbre=g.arbre, zone=g.zone, role=g.role, rayon=g.rayon_m, d1=ANS.index(a1), d2=ANS.index(a2),
                                   cible=cible, y=(g[f"e{cible}"] >= 3).astype(int))))
    return pd.concat(L, ignore_index=True)


def charger(roles=("train", "val")):
    t = pd.read_csv(OUT / "etiquettes.csv"); assert "test" not in roles
    return t[t.role.isin(roles)].reset_index(drop=True)


def preparer():
    t = charger(); X, S = vignettes(t); CACHE.mkdir(parents=True, exist_ok=True); MOD.mkdir(parents=True, exist_ok=True)
    np.save(CACHE / "X_trainval.npy", X); t.to_csv(CACHE / "t_trainval.csv", index=False)
    d = np.hypot(S[:, 1:, 0], S[:, 1:, 1]) * .2
    print(X.shape, "décalage médian (m) 2016, 2019, 2023 :", np.median(d, 0).round(2), "; recalage rejeté :", (S[:, 1:, 2] <= .03).mean(0).round(3))
    for k in TACHES: print(k, paires(t, k).groupby(["role", "cible"]).y.agg(["size", "sum"]).to_string())


# ---------------------------------------------------------------- augmentation commune aux deux familles
def perturber(x, rng):
    """Éclairage propre à chaque date : exposition, contraste, teinte. x : H x W x 3 uint8."""
    x = x.astype(np.float32); m = x.mean((0, 1), keepdims=True)
    return np.clip(((x - m) * rng.uniform(.75, 1.3) + m) * rng.uniform(.7, 1.35) * rng.uniform(.92, 1.08, (1, 1, 3)), 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- modèles classiques
def descripteurs(v, rayon):
    c = v[DEMI - C // 2:DEMI + C // 2, DEMI - C // 2:DEMI + C // 2].astype(np.float32)
    yy, xx = np.mgrid[:C, :C] - (C - 1) / 2; d = np.hypot(xx, yy); r = np.clip(rayon / .2, 7, 24)
    zones = [d <= r, d <= .5 * r, (d > 1.5 * r) & (d < 2.6 * r)]
    b, g, rr = c[..., 0], c[..., 1], c[..., 2]; L = c.mean(-1)
    can = [b, g, rr, L, 100 * (2 * g - rr - b) / (g + rr + b + 1), 100 * (g - rr) / (g + rr + 1),
           np.hypot(cv2.Sobel(L, cv2.CV_32F, 1, 0), cv2.Sobel(L, cv2.CV_32F, 0, 1)), np.abs(cv2.Laplacian(L, cv2.CV_32F)),
           np.abs(L - cv2.GaussianBlur(L, (0, 0), 3))]
    f = []
    for a in can:
        for z in zones: q = a[z]; f += [q.mean(), q.std(), *np.percentile(q, (10, 50, 90))]
        f.append(a[zones[0]].mean() - a[zones[2]].mean())                             # couronne contre sol voisin
    sol = np.median(L[zones[2]]); f += [(L[z] < .7 * sol).mean() for z in zones[:2]] + [(can[4][z] > 5).mean() for z in zones]
    return np.array(f, np.float32)


def tableau(X, p, rng=None):
    F = []
    for q in p.itertuples():
        a, b = X[q.i, q.d1], X[q.i, q.d2]
        if rng is not None: a, b = perturber(a, rng), perturber(b, rng)
        u, v = descripteurs(a, q.rayon), descripteurs(b, q.rayon); F.append(np.r_[u, v, v - u, q.rayon])
    return np.nan_to_num(np.stack(F))


def modeles_classiques():
    from sklearn.ensemble import HistGradientBoostingClassifier as H
    from sklearn.linear_model import LogisticRegression as LR
    from sklearn.pipeline import make_pipeline as P
    from sklearn.preprocessing import StandardScaler as Z
    return {"logistique": [(f"C={c}", lambda s, c=c: P(Z(), LR(C=c, max_iter=4000, class_weight="balanced"))) for c in (1e-3, 1e-2, 1e-1, 1)],
            "boosting": [(f"feuilles={n}", lambda s, n=n: H(max_leaf_nodes=n, learning_rate=.05, max_iter=250, l2_regularization=1., early_stopping=False,
                                                          max_features=.3, random_state=s)) for n in (4, 8, 16)]}


def ap(y, s):
    from sklearn.metrics import average_precision_score
    return float(average_precision_score(y, s)) if y.sum() else float("nan")


def classique():
    X = np.load(CACHE / "X_trainval.npy", mmap_mode="r"); t = pd.read_csv(CACHE / "t_trainval.csv"); L = []
    for tache in TACHES:
        p = paires(t, tache); tr, va = p[p.role == "train"], p[p.role == "val"]
        Fv, Ft = tableau(X, va), tableau(X, tr); Fa = [tableau(X, tr, np.random.default_rng(100 + k)) for k in range(3)]
        for aug in (0, 1):
            F = np.concatenate([Ft] + Fa) if aug else Ft; y = np.tile(tr.y, 4) if aug else tr.y.to_numpy()
            for nom, gr in modeles_classiques().items():
                best = None
                for reg, f in gr:
                    ms = [f(s).fit(F, y) for s in (GRAINES if nom == "boosting" else [0])]
                    s = np.mean([m.predict_proba(Fv)[:, 1] for m in ms], 0); a = ap(va.y, s)
                    if best is None or a > best[0]: best = (a, reg, ms, s)
                n = nom + ("_aug" if aug else ""); joblib.dump(best[2], MOD / f"{tache}_{n}.joblib")
                L.append(dict(tache=tache, modele=n, famille="classique", reglage=best[1], ap_val=best[0])); print(L[-1], flush=True)
                va.assign(score=best[3]).to_csv(CACHE / f"val_{tache}_{n}.csv", index=False)
    ecrire(L)


def ecrire(L):
    f = OUT / "validation.csv"; n = pd.DataFrame(L)
    if f.exists(): v = pd.read_csv(f); n = pd.concat([v[~(v.tache + v.modele).isin(n.tache + n.modele)], n])
    n.sort_values(["tache", "ap_val"], ascending=[True, False]).round(4).to_csv(f, index=False)


# ---------------------------------------------------------------- réseaux
def reseau(nom):
    import timm, torch
    from torch import nn
    poids = RESEAUX[nom][0]

    class Siamese(nn.Module):
        def __init__(s):
            super().__init__()
            if poids: s.f = timm.create_model(poids, pretrained=True, num_classes=0, **(dict(img_size=224) if "vit" in poids else {})); d = s.f.num_features
            else:
                c = lambda i, o: nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))
                s.f = nn.Sequential(c(3, 24), c(24, 48), c(48, 96), c(96, 128), nn.AdaptiveAvgPool2d(1), nn.Flatten()); d = 128
            s.tete = nn.Sequential(nn.LayerNorm(4 * d + 1), nn.Dropout(.3), nn.Linear(4 * d + 1, 128), nn.GELU(), nn.Dropout(.3), nn.Linear(128, 1))

        def forward(s, a, b, r):
            u, v = s.f(torch.cat([a, b])).chunk(2); return s.tete(torch.cat([u, v, v - u, (v - u).abs(), r[:, None] / 5], 1))[:, 0]
    return Siamese()


def lot(X, p, idx, taille, dev, gen=None):
    """Lot calculé sur GPU (X : tenseur uint8). gen : augmentation (symétries et translation communes aux deux dates, éclairage propre
    à chaque date, mêmes amplitudes que perturber())."""
    import torch
    import torch.nn.functional as F
    q = p.iloc[idx]; i = torch.as_tensor(q.i.to_numpy(), device=dev); n = len(q)
    x = torch.stack([X[i, torch.as_tensor(q[d].to_numpy(), device=dev)] for d in ("d1", "d2")])                 # 2 n H W 3 (BGR)
    x = x.flatten(0, 1).permute(0, 3, 1, 2).flip(1).float()
    th = torch.zeros(n, 2, 3, device=dev); th[:, 0, 0] = th[:, 1, 1] = C / (2 * DEMI)
    if gen is not None:
        u = lambda a, b, *f: torch.rand(*f, device=dev, generator=gen) * (b - a) + a
        m = x.mean((2, 3), keepdim=True)
        x = (((x - m) * u(.75, 1.3, 2 * n, 1, 1, 1) + m) * u(.7, 1.35, 2 * n, 1, 1, 1) * u(.92, 1.08, 2 * n, 3, 1, 1)).clamp(0, 255)
        a = torch.randint(4, (n,), device=dev, generator=gen) * torch.pi / 2; f = torch.randint(2, (n,), device=dev, generator=gen) * 2. - 1
        c, z = a.cos().round(), a.sin().round(); th = torch.stack([torch.stack([c * f, -z], 1), torch.stack([z * f, c], 1)], 1) * C / (2 * DEMI)
        th = torch.cat([th, (torch.randint(-5, 6, (n, 2, 1), device=dev, generator=gen) / DEMI)], 2)
    x = F.grid_sample(x, F.affine_grid(th, (n, 3, taille, taille), align_corners=False).repeat(2, 1, 1, 1), mode="bilinear", align_corners=False) / 255
    x = (x - torch.tensor([.485, .456, .406], device=dev).view(3, 1, 1)) / torch.tensor([.229, .224, .225], device=dev).view(3, 1, 1)
    return x[:n], x[n:], torch.tensor(q.rayon.to_numpy(), device=dev, dtype=torch.float32)


def predire(m, X, p, taille, dev):
    import torch
    X = torch.as_tensor(X, device=dev); m.eval(); S = []
    with torch.inference_mode(), torch.autocast(dev, dtype=torch.bfloat16):
        for k in range(0, len(p), 64): S.append(m(*lot(X, p, np.arange(k, min(k + 64, len(p))), taille, dev)).float().sigmoid().cpu().numpy())
    return np.concatenate(S)


def reseaux(noms):
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"; X = torch.as_tensor(np.load(CACHE / "X_trainval.npy"), device=dev); t = pd.read_csv(CACHE / "t_trainval.csv"); L = []
    for tache in TACHES:
        p = paires(t, tache); tr, va = p[p.role == "train"], p[p.role == "val"]; y = tr.y.to_numpy()
        for nom in noms or RESEAUX:
            _, lr_f, lr_t, ep, taille = RESEAUX[nom]; bs, S = 32, []; t0 = time.time()
            for g in GRAINES:
                torch.manual_seed(g); rng = np.random.default_rng(g); gen = torch.Generator(dev).manual_seed(g); m = reseau(nom).to(dev)
                opt = torch.optim.AdamW([dict(params=m.f.parameters(), lr=lr_f), dict(params=m.tete.parameters(), lr=lr_t)], weight_decay=.05)
                n = int(np.ceil(len(tr) / bs)); sch = torch.optim.lr_scheduler.OneCycleLR(opt, [lr_f, lr_t], total_steps=n * ep, pct_start=.15)
                w = torch.tensor(min(10., max(1., (1 - y.mean()) / y.mean())), device=dev); best = (-1, None, None, 0)
                for e in range(ep):
                    m.train(); o = rng.permutation(len(tr))
                    for k in range(n):
                        i = o[k * bs:(k + 1) * bs]
                        with torch.autocast(dev, dtype=torch.bfloat16): z = m(*lot(X, tr, i, taille, dev, gen))
                        l = torch.nn.functional.binary_cross_entropy_with_logits(z.float(), torch.tensor(y[i], device=dev).float(), pos_weight=w)
                        opt.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.); opt.step(); sch.step()
                    s = predire(m, X, va, taille, dev); a = ap(va.y, s)
                    if a > best[0]: best = (a, {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}, s, e + 1)
                torch.save(best[1], MOD / f"{tache}_{nom}_g{g}.pt"); S.append(best[2]); print(tache, nom, "graine", g, "AP val", round(best[0], 3), "époque", best[3], f"{time.time()-t0:.0f}s", flush=True)
            s = np.mean(S, 0); va.assign(score=s).to_csv(CACHE / f"val_{tache}_{nom}.csv", index=False)
            L.append(dict(tache=tache, modele=nom, famille="reseau", reglage=f"{ep} époques max", ap_val=ap(va.y, s))); print(L[-1], flush=True); ecrire(L)


def choisir():
    f = OUT / "choix_fige.json"; assert not f.exists(), "choix déjà figé"
    v = pd.read_csv(OUT / "validation.csv"); ch = {}
    for (tache, fam), g in v.groupby(["tache", "famille"]): ch.setdefault(tache, {})[fam] = g.sort_values("ap_val").iloc[-1].modele
    f.write_text(json.dumps(dict(date=time.strftime("%Y-%m-%d %H:%M"), choix=ch), ensure_ascii=False, indent=2), encoding="utf8"); print(v.to_string(index=False), ch)


if __name__ == "__main__":
    a = sys.argv[1]
    if a == "reseaux": reseaux(sys.argv[2:])
    else: {"preparer": preparer, "classique": classique, "choisir": choisir}[a]()
