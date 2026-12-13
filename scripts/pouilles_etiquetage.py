"""Outil d'étiquetage : un fichier HTML autonome par annotateur, puis fusion des CSV et mesure de l'accord entre annotateurs.

À l'aveugle : ni zone, ni rôle (train / val / test), ni score de modèle ne sont affichés. L'ordre est mélangé, donc une personne qui
s'arrête au milieu laisse quand même un échantillon tiré au hasard.

Usage : python scripts/pouilles_etiquetage.py creer
        python scripts/pouilles_etiquetage.py fusionner   (lit data/nouvelles_donnees/etiquetage/retours/*.csv)
"""
import base64, json, sys
from pathlib import Path
import cv2, numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import pouilles_arbres as pa

R = pa.R; OUT = pa.OUT; D = R / "data/nouvelles_donnees/etiquetage"; RET = D / "retours"
DATES = [2016, 2019, 2023]; DEMI = 75                                     # vignette de 30 m
CLASSES = {"1": "verte", "2": "partielle", "3": "seche", "4": "disparue", "5": "illisible"}

PAGE = r"""<!doctype html><html lang="fr"><head><meta charset="utf-8"><title>Étiquetage des oliviers, annotateur __N__</title><style>
body{font:16px/1.45 system-ui,"Segoe UI",sans-serif;margin:0;background:#f6f5f0;color:#1f2a1d}main{max-width:1320px;margin:auto;padding:12px 16px}
h1{font-size:20px;margin:0 0 6px}.r{display:grid;grid-template-columns:repeat(4,1fr);gap:10px}.d{background:#fff;border:3px solid #d9dccf;border-radius:8px;padding:8px;text-align:center}
.d.actif{border-color:#556b2f;box-shadow:0 0 0 3px #dfe6cc}.d canvas{width:100%;image-rendering:auto;border-radius:4px;display:block}.d b{display:block;margin:4px 0}
button{font:inherit;padding:7px 10px;border:1px solid #556b2f;border-radius:5px;background:#fff;color:#3f5122;cursor:pointer;margin:2px}button.on,button.p{background:#556b2f;color:#fff}
.b{display:flex;flex-wrap:wrap;gap:6px;align-items:center;margin:10px 0}progress{flex:1;min-width:160px;height:16px}details{background:#fff;border:1px solid #d9dccf;border-radius:8px;padding:8px 14px;margin:10px 0}
kbd{background:#eee;border:1px solid #bbb;border-radius:3px;padding:0 5px}td,th{padding:3px 10px;text-align:left;vertical-align:top}.m{color:#5d6b58;font-size:14px}</style></head><body><main>
<h1>Étiquetage des oliviers, annotateur __N__</h1>
<details id="aide" open><summary><b>Consignes (à lire une fois, 2 minutes)</b></summary>
<p>Regardez <b>l'arbre au centre du cercle</b>. L'image de 2013 sert de repère. Donnez son état en 2016, 2019 et 2023.</p>
<table><tr><th>Touche</th><th>État</th><th>Ce qu'on voit</th></tr>
<tr><td><kbd>1</kbd></td><td><b>Verte</b></td><td>Couronne feuillée, même taillée ou un peu plus petite qu'avant.</td></tr>
<tr><td><kbd>2</kbd></td><td><b>Partielle</b></td><td>Encore du vert, mais environ un tiers ou plus de la couronne est sec, gris ou transparent.</td></tr>
<tr><td><kbd>3</kbd></td><td><b>Sèche</b></td><td>Branches grises, presque plus de feuilles. L'arbre est encore debout.</td></tr>
<tr><td><kbd>4</kbd></td><td><b>Disparue</b></td><td>Plus de couronne : sol nu, souche ou bâtiment à la place.</td></tr>
<tr><td><kbd>5</kbd></td><td><b>Illisible</b></td><td>Image floue, ombre, impossible de décider.</td></tr>
<tr><td><kbd>0</kbd></td><td><b>Pas un olivier</b></td><td>Buisson, caroubier (vert foncé, dense), pin, ombre, maison. Passe à l'arbre suivant.</td></tr></table>
<p>Les images sont décalées de 2 à 3 m selon l'année : <b>aidez-vous des arbres voisins</b> pour retrouver le même arbre.
Une petite repousse verte sur un arbre presque sec compte comme <b>partielle</b>.</p>
<p><kbd>←</kbd> ou <kbd>Retour arrière</kbd> : revenir en arrière. <kbd>C</kbd> : cacher ou afficher le cercle. Les chiffres du haut marchent sans Maj, même en AZERTY.</p>
<p><b>Travaillez seul</b>, sans comparer vos réponses : 10 % des arbres sont vus par deux personnes pour mesurer votre accord.
Décrivez ce que vous voyez, sans deviner la cause. Tout est enregistré dans ce navigateur ; exportez le CSV à chaque pause.</p></details>
<div class="b"><progress id="pr" max="1" value="0"></progress><span id="nb"></span><button id="ret">← Revenir</button><button id="non">0 Pas un olivier</button><button id="exp" class="p">Exporter le CSV</button></div>
<div class="r" id="r"></div><p class="m" id="info"></p></main><script>
const N=__N__,DATES=[2016,2019,2023],CL=["","Verte","Partielle","Sèche","Disparue","Illisible"],A=__DATA__,K="olv6-pouilles-v1-"+N;
let E=JSON.parse(localStorage.getItem(K)||"{}"),i=0,d=0,cercle=true,t0=Date.now();const $=s=>document.getElementById(s);
const complet=a=>{const e=E[a.id];return e&&(e.non||DATES.every(y=>e[y]))};
const suivant=()=>{i=A.findIndex(a=>!complet(a));if(i<0)i=A.length;d=0;t0=Date.now()};
$("r").innerHTML=[2013,...DATES].map((y,k)=>`<div class="d" id="d${k}"><b>${y}${k?"":" (repère)"}</b><canvas width="450" height="450"></canvas>${k?`<div>${[1,2,3,4,5].map(c=>`<button data-d="${k-1}" data-c="${c}">${c} ${CL[c]}</button>`).join("")}</div>`:""}</div>`).join("");
function dessine(){const n=A.filter(complet).length;$("pr").value=n/A.length;$("nb").textContent=n+" / "+A.length;
 if(i>=A.length){$("info").innerHTML="<b>Terminé, merci ! Cliquez sur « Exporter le CSV » et renvoyez le fichier.</b>";return}
 const a=A[i],e=E[a.id]||{},im=new Image();$("info").textContent="Arbre "+a.id.slice(0,8);
 im.onload=()=>{if(A[i]!==a)return;[0,1,2,3].forEach(k=>{const c=$("d"+k).querySelector("canvas"),g=c.getContext("2d");g.imageSmoothingQuality="high";g.drawImage(im,k*150,0,150,150,0,0,450,450);
  if(cercle){g.strokeStyle="#ffe14d";g.lineWidth=2;g.beginPath();g.arc(225,225,a.r*3+12,0,7);g.stroke()}})};im.src="data:image/jpeg;base64,"+a.j;
 [0,1,2,3].forEach(k=>$("d"+k).classList.toggle("actif",k===d+1));
 document.querySelectorAll("[data-c]").forEach(b=>b.classList.toggle("on",e[DATES[b.dataset.d]]==b.dataset.c))}
const garde=()=>localStorage.setItem(K,JSON.stringify(E));
function note(k,c){if(i>=A.length)return;const a=A[i],e=E[a.id]=E[a.id]||{};delete e.non;e[DATES[k]]=+c;if(complet(a)&&!e.s){e.s=Math.round((Date.now()-t0)/1000);e.q=new Date().toISOString()}garde();
 if(k===d&&d<2){d++;dessine()}else if(complet(a)){i++;d=0;if(i>=A.length||complet(A[i]))suivant();t0=Date.now();dessine()}else{d=DATES.findIndex(y=>!e[y]);dessine()}}
function non(){if(i>=A.length)return;E[A[i].id]={non:1,s:Math.round((Date.now()-t0)/1000),q:new Date().toISOString()};garde();suivant();dessine()}
function retour(){if(d>0)d--;else if(i>0){i--;d=0}dessine()}
document.addEventListener("click",e=>{const b=e.target.closest("[data-c]");if(b){d=+b.dataset.d;note(d,b.dataset.c);b.blur()}});
$("ret").onclick=retour;$("non").onclick=e=>{non();e.target.blur()};
document.addEventListener("keydown",e=>{if(e.repeat||e.ctrlKey||e.metaKey||e.altKey)return;const m=/^(?:Digit|Numpad)([0-5])$/.exec(e.code),t=m?m[1]:e.key;if(/^[1-5]$/.test(t))note(d,t);else if(t==="0")non();else if(e.key==="ArrowLeft"||e.key==="Backspace"){e.preventDefault();retour()}else if(e.key.toLowerCase()==="c"){cercle=!cercle;dessine()}});
$("exp").onclick=()=>{const l=["arbre,annotateur,pas_olivier,e2016,e2019,e2023,secondes,quand"];A.filter(complet).forEach(a=>{const e=E[a.id];l.push([a.id,N,e.non?1:0,e[2016]||"",e[2019]||"",e[2023]||"",e.s||"",e.q||""].join(","))});
 const u=URL.createObjectURL(new Blob([l.join("\n")+"\n"],{type:"text/csv"})),x=document.createElement("a");x.href=u;x.download="etiquettes_annotateur_"+N+".csv";x.click()};
suivant();dessine();</script></body></html>"""


def creer():
    e = pd.read_csv(OUT / "arbres_a_etiqueter.csv")
    e["code"] = [pd.util.hash_array(np.array([a], dtype=object), hash_key="olv6pouilles2026")[0] for a in e.arbre]
    e["code"] = [f"{int(c):016x}" for c in e.code]; assert e.code.is_unique
    e[["code", "arbre"]].to_csv(OUT / "codes_etiquetage.csv", index=False)
    bandes = {}
    for z, g in e.groupby("zone"):
        ims = [cv2.copyMakeBorder(pa.mosaique(z, a), DEMI, DEMI, DEMI, DEMI, cv2.BORDER_REFLECT) for a in [2013] + DATES]
        for t in g.itertuples():
            b = np.hstack([m[t.lig:t.lig + 2 * DEMI, t.col:t.col + 2 * DEMI] for m in ims])
            bandes[t.arbre] = base64.b64encode(cv2.imencode(".jpg", b, [cv2.IMWRITE_JPEG_QUALITY, 88])[1]).decode()
    D.mkdir(parents=True, exist_ok=True); RET.mkdir(exist_ok=True)
    for n in (1, 2, 3):
        g = e[(e.annotateur == n) | (e.double == n)]
        A = [dict(id=t.code, r=round(t.rayon_m / .2, 1), j=bandes[t.arbre]) for t in g.itertuples()]
        f = D / f"etiquetage_annotateur_{n}.html"
        f.write_text(PAGE.replace("__N__", str(n)).replace("__DATA__", json.dumps(A)), encoding="utf8")
        print(f.name, len(A), "arbres", round(f.stat().st_size / 1e6, 1), "Mo")


def kappa(a, b, poids=None):
    """Kappa de Cohen (poids='lineaire' : un écart d'une classe compte moins qu'un écart de trois)."""
    v = np.unique(np.r_[a, b]); n = len(v); M = np.zeros((n, n))
    np.add.at(M, (np.searchsorted(v, a), np.searchsorted(v, b)), 1); M /= M.sum()
    W = np.abs(v[:, None] - v[None]) if poids else (v[:, None] != v[None]).astype(float)
    att = (W * np.outer(M.sum(1), M.sum(0))).sum()
    return float("nan") if att == 0 else 1 - (W * M).sum() / att


def fusionner():
    fs = sorted(RET.glob("*.csv")); assert fs, f"aucun CSV dans {RET}"
    r = pd.concat([pd.read_csv(f) for f in fs]).drop_duplicates(["arbre", "annotateur"], keep="last").rename(columns={"arbre": "code"})
    e = pd.read_csv(OUT / "arbres_a_etiqueter.csv").merge(pd.read_csv(OUT / "codes_etiquetage.csv"), on="arbre")
    m = r.merge(e, on="code", suffixes=("", "_prevu")); assert len(m) == len(r), "code inconnu"
    assert ((m.annotateur == m.annotateur_prevu) | (m.annotateur == m.double)).all(), "fichier attribué au mauvais annotateur"
    p = m[m.annotateur == m.annotateur_prevu]; s = m[m.annotateur == m.double]
    d = p.merge(s, on="arbre", suffixes=("_a", "_b")); rap = dict(etiquettes=len(m), arbres=int(m.arbre.nunique()), doubles=len(d))
    if len(d):
        rap["accord_olivier"] = round(float((d.pas_olivier_a == d.pas_olivier_b).mean()), 3)
        o = d[(d.pas_olivier_a == 0) & (d.pas_olivier_b == 0)]
        A = np.concatenate([o[f"e{y}_a"] for y in DATES]); B = np.concatenate([o[f"e{y}_b"] for y in DATES]); k = (A < 5) & (B < 5)
        A, B = A[k], B[k]
        rap |= dict(paires_etats=int(k.sum()), accord_etat=round(float((A == B).mean()), 3), kappa_etat_lineaire=round(kappa(A, B, "lineaire"), 3),
                    kappa_sec_ou_disparu=round(kappa(A >= 3, B >= 3), 3))
    # étiquette retenue : celle de l'annotateur principal (la seconde ne sert qu'à mesurer l'accord)
    f = p[["arbre", "zone", "role", "bande", "x", "y", "col", "lig", "rayon_m", "annotateur", "pas_olivier", "e2016", "e2019", "e2023", "secondes"]] if "bande" in p else \
        p[["arbre", "zone", "role", "x", "y", "col", "lig", "rayon_m", "annotateur", "pas_olivier", "e2016", "e2019", "e2023", "secondes"]]
    f.to_csv(OUT / "etiquettes.csv", index=False)
    rap["pas_olivier"] = int(f.pas_olivier.sum()); o = f[f.pas_olivier == 0]
    rap["etats_par_date"] = {str(y): {CLASSES[str(int(k))]: int(v) for k, v in o[f"e{y}"].value_counts().sort_index().items()} for y in DATES}
    rap["par_role"] = o.role.value_counts().to_dict(); rap["secondes_medianes"] = float(p.secondes.median())
    (OUT / "etiquetage_bilan.json").write_text(json.dumps(rap, ensure_ascii=False, indent=2), encoding="utf8")
    print(json.dumps(rap, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    {"creer": creer, "fusionner": fusionner}[sys.argv[1]]()
