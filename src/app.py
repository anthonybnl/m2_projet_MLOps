"""Bonus 2 : application Streamlit autour du modèle champion de wine-model.

Le modèle est chargé depuis le Model Registry de DagsHub par son alias "champion", comme dans
register_if_better.py. Si DagsHub ne répond pas, l'app se rabat sur la copie locale
models/champion.

Lancement, depuis la racine du projet :  streamlit run src/app.py
"""
import base64
import html
from datetime import datetime
from pathlib import Path

import altair as alt
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import streamlit as st
import yaml
from dotenv import load_dotenv
from mlflow import MlflowClient
from sklearn.metrics import confusion_matrix, precision_recall_curve, precision_score
from sklearn.model_selection import train_test_split

from register_if_better import MODEL_NAME
from train import TARGET

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

ALIAS = "champion"
DONNEES = ROOT / "data" / "wine_clean.csv"
COPIE_LOCALE = ROOT / "models" / "champion"

BORDEAUX, ROSE, ROSE_FONCE, PAILLE, ENCRE = "#832A2C", "#F3B4AE", "#C2585A", "#EBD58F", "#3B1517"

# variable : (libellé, unité, groupe, décimales du curseur)
VARIABLES = {
    "alcohol": ("Alcool", "% vol.", "Le corps", 1),
    "density": ("Densité", "g/cm³", "Le corps", 5),
    "fixed acidity": ("Acidité fixe", "g/L", "L'acidité", 2),
    "volatile acidity": ("Acidité volatile", "g/L", "L'acidité", 3),
    "citric acid": ("Acide citrique", "g/L", "L'acidité", 2),
    "pH": ("pH", "", "L'acidité", 2),
    "free sulfur dioxide": ("SO₂ libre", "mg/L", "Le soufre", 1),
    "total sulfur dioxide": ("SO₂ total", "mg/L", "Le soufre", 1),
    "sulphates": ("Sulfates", "g/L", "Le soufre", 2),
    "residual sugar": ("Sucre résiduel", "g/L", "Sucre et sel", 2),
    "chlorides": ("Chlorures", "g/L", "Sucre et sel", 3),
}
GROUPES = list(dict.fromkeys(v[2] for v in VARIABLES.values()))
ALGOS = {"rf": "Forêt aléatoire", "logreg": "Régression logistique", "hgbc": "Gradient boosting"}
MOIS = ["janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août",
        "septembre", "octobre", "novembre", "décembre"]


# ---------------------------------------------------------------- mise en forme

def fr(x, nd=2):
    """Nombre à la française : virgule décimale, espace fine pour les milliers."""
    return f"{x:,.{nd}f}".replace(",", " ").replace(".", ",")


def pct(x, nd=0):
    return f"{fr(x * 100, nd)} %"


def date_fr(d):
    return f"{d.day} {MOIS[d.month - 1]} {d.year}" if d else "date inconnue"


# ---------------------------------------------------------------- modèle et données

@st.cache_resource(show_spinner="Le champion arrive de DagsHub…")
def charger_champion():
    """Charge le champion depuis le Registry, ou la copie locale si DagsHub est injoignable."""
    client = MlflowClient()
    try:
        mv = client.get_model_version_by_alias(MODEL_NAME, ALIAS)
        run = client.get_run(mv.run_id)
        modele = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@{ALIAS}")
        return {"modele": modele, "source": "registry", "version": mv.version, "run_id": mv.run_id,
                "run_name": run.info.run_name, "experiment_id": run.info.experiment_id,
                "params": run.data.params, "metrics": run.data.metrics,
                "enregistre": datetime.fromtimestamp(mv.creation_timestamp / 1000)}
    except Exception as err:  # DagsHub injoignable ou credentials absents
        if not (COPIE_LOCALE / "MLmodel").exists():
            raise
        meta = yaml.safe_load((COPIE_LOCALE / "MLmodel").read_text())
        return {"modele": mlflow.sklearn.load_model(str(COPIE_LOCALE)), "source": "local",
                "erreur": str(err).splitlines()[0][:200], "version": "?",
                "run_id": meta.get("run_id", "?"), "run_name": "copie locale", "experiment_id": None,
                "params": {}, "metrics": {}, "enregistre": None}


@st.cache_data(show_spinner=False)
def charger_donnees(test_size):
    """Même découpage que train.py, pour retrouver exactement son jeu de test."""
    df = pd.read_csv(DONNEES, index_col=0)
    X = df.drop(columns=[TARGET]).astype("float64")
    y = df[TARGET]
    _, X_test, _, y_test = train_test_split(X, y, test_size=test_size, random_state=42, stratify=y)
    return X, y, X_test, y_test


@st.cache_data(ttl=300, show_spinner=False)
def versions_registre():
    client = MlflowClient()
    champion = client.get_model_version_by_alias(MODEL_NAME, ALIAS).version
    lignes = []
    for v in client.search_model_versions(f"name='{MODEL_NAME}'"):
        run = client.get_run(v.run_id)
        lignes.append({"version": int(v.version), "champion": v.version == champion,
                       "run": run.info.run_name, "f05": run.data.metrics.get("f05"),
                       "precision": run.data.metrics.get("precision"),
                       "date": datetime.fromtimestamp(v.creation_timestamp / 1000)})
    return sorted(lignes, key=lambda l: -l["version"])


def seuil_de(modele):
    try:
        return float(modele.threshold)
    except (AttributeError, TypeError, ValueError):
        return 0.5


def importances(modele, colonnes):
    """Importance relative des variables (forêt) ou poids absolus (régression), sinon None."""
    est = getattr(modele, "estimator_", modele)
    final = est.steps[-1][1] if hasattr(est, "steps") else est
    if hasattr(final, "feature_importances_"):
        valeurs = np.asarray(final.feature_importances_, dtype=float)
    elif hasattr(final, "coef_"):
        valeurs = np.abs(np.ravel(final.coef_))
    else:
        return None
    s = pd.Series(valeurs, index=colonnes)
    s["couleur"] = s.pop("is_red") + s.pop("is_white")
    return (s / s.sum()).sort_values(ascending=False)


# ---------------------------------------------------------------- état du simulateur

def appliquer(valeurs, couleur, origine=None):
    for col, (_, _, _, dec) in VARIABLES.items():
        st.session_state[f"v_{col}"] = round(float(valeurs[col]), dec)
    st.session_state["couleur"] = couleur
    st.session_state["origine"] = origine


def vin_median(X, couleur):
    appliquer(X[X["is_red"] == (1.0 if couleur == "Rouge" else 0.0)].median(), couleur)


def tirer_vin(X_test, y_test):
    i = int(np.random.default_rng().integers(len(X_test)))
    ligne = X_test.iloc[i]
    couleur = "Rouge" if ligne["is_red"] == 1 else "Blanc"
    valeurs = {col: round(float(ligne[col]), dec) for col, (_, _, _, dec) in VARIABLES.items()}
    appliquer(ligne, couleur, {"index": int(X_test.index[i]), "bon": int(y_test.iloc[i]),
                               "valeurs": valeurs, "couleur": couleur})


def nouveau_lot():
    st.session_state["graine"] = int(np.random.default_rng().integers(1_000_000))


def recharger():
    st.cache_resource.clear()
    st.cache_data.clear()


# ---------------------------------------------------------------- fragments HTML

def verre(p, seuil, liquide):
    """Verre à vin rempli à hauteur de la probabilité, avec le seuil en pointillés.

    st.html retire les <svg> en ligne : le dessin passe donc par une image data:.
    """
    haut, bas = 24, 156
    niveau = bas - p * (bas - haut)
    ligne_seuil = bas - seuil * (bas - haut)
    coupe = f"M45 {haut} L175 {haut} C175 110 148 {bas} 110 {bas} C72 {bas} 45 110 45 {haut} Z"
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 222 256">'
        f'<defs><clipPath id="coupe"><path d="{coupe}"/></clipPath></defs>'
        f'<rect x="40" y="{niveau:.1f}" width="140" height="{bas - niveau + 2:.1f}" fill="{liquide}" clip-path="url(#coupe)"/>'
        f'<path d="{coupe}" fill="none" stroke="#F3ECDC" stroke-width="2"/>'
        f'<line x1="110" y1="{bas}" x2="110" y2="236" stroke="#F3ECDC" stroke-width="2"/>'
        f'<ellipse cx="110" cy="240" rx="42" ry="6" fill="none" stroke="#F3ECDC" stroke-width="2"/>'
        f'<line x1="34" y1="{ligne_seuil:.1f}" x2="186" y2="{ligne_seuil:.1f}" stroke="#F3ECDC" stroke-width="1.2" stroke-dasharray="4 4"/>'
        f'<text x="190" y="{ligne_seuil + 4:.1f}" fill="#F3ECDC" font-family="Georgia, serif" font-size="14" font-style="italic">seuil</text>'
        "</svg>"
    )
    encode = base64.b64encode(svg.encode()).decode()
    return (f'<img class="fdv-verre" src="data:image/svg+xml;base64,{encode}" '
            f'alt="Verre rempli à {pct(p)}, seuil à {pct(seuil, 1)}">')


CSS = """<style>
[data-testid="stHeader"] {background: transparent;}
[data-testid="stMainBlockContainer"] {max-width: 1200px; padding-top: 2.2rem; padding-bottom: 3rem;}
.fdv-haut {display: flex; justify-content: space-between; gap: 1rem; font-size: .74rem; letter-spacing: .16em; text-transform: uppercase; color: #832A2C; border-bottom: 1px solid #D8C9B0; padding-bottom: .6rem;}
.fdv-titre {font-family: "Instrument Serif", serif; font-weight: 400; font-size: clamp(3.2rem, 7.5vw, 6.2rem); line-height: .92; letter-spacing: -.015em; color: #832A2C; margin: 2.4rem 0 1.8rem; padding: 0;}
.fdv-titre em, .fdv-h2 em, .fdv-h3 em {color: #C2585A; font-style: italic;}
.fdv-intro {display: grid; grid-template-columns: 5.5rem minmax(0, 36rem); gap: 1.4rem; align-items: start;}
.fdv-intro .num {font-family: "Newsreader", serif; font-weight: 300; font-style: italic; font-size: 1.6rem; line-height: 1.1; color: #832A2C;}
.fdv-intro p {margin: 0; font-size: 1.15rem; line-height: 1.5;}
.fdv-bandeau {display: flex; flex-wrap: wrap; justify-content: space-between; gap: .8rem; border-top: 1px solid #D8C9B0; border-bottom: 1px solid #D8C9B0; padding: .55rem 0; margin: 2.4rem 0 .6rem; font-size: .72rem; letter-spacing: .18em; text-transform: uppercase; color: #832A2C;}
.fdv-h2 {font-family: "Instrument Serif", serif; font-weight: 400; font-size: 2.6rem; line-height: 1; color: #832A2C; margin: 1.4rem 0 .5rem; padding: 0;}
.fdv-h3 {font-family: "Instrument Serif", serif; font-weight: 400; font-size: 1.8rem; line-height: 1.05; color: #832A2C; margin: 1.6rem 0 .3rem; padding: 0;}
.fdv-lead {margin: 0 0 .6rem; font-size: 1.05rem; line-height: 1.5; max-width: 42rem;}
.fdv-petit {font-size: .9rem; line-height: 1.45; color: #6E4A45; margin: .2rem 0 .8rem;}
.fdv-surtitre {font-size: .72rem; letter-spacing: .16em; text-transform: uppercase; font-weight: 600; color: #832A2C; border-bottom: 1px solid #D8C9B0; padding-bottom: .35rem; margin: 1.1rem 0 .1rem;}
.fdv-carte {background: #832A2C; color: #F3ECDC; padding: 1.3rem 1.6rem 1.5rem; border-radius: 4px;}
.fdv-carte-haut {display: flex; justify-content: space-between; font-size: .72rem; letter-spacing: .16em; text-transform: uppercase; border-bottom: 1px solid #A85456; padding-bottom: .55rem;}
.fdv-carte-grille {display: grid; grid-template-columns: 9.5rem minmax(0, 1fr); gap: 1.4rem; align-items: center; margin-top: 1.1rem;}
.fdv-verre {width: 100%; height: auto; display: block;}
.fdv-gros {font-family: "Instrument Serif", serif; font-size: 4.8rem; line-height: .9;}
.fdv-sous {font-size: .95rem; color: #E9CFC6;}
.fdv-verdict {font-family: "Instrument Serif", serif; font-size: 2.1rem; line-height: 1.05; margin-top: 1rem;}
.fdv-verdict em, .fdv-origine em, .fdv-bande em {color: #F3B4AE;}
.fdv-explique {font-size: .88rem; line-height: 1.45; color: #E9CFC6; margin: .7rem 0 0;}
.fdv-origine {margin-top: 1.1rem; padding-top: .7rem; border-top: 1px solid #A85456; font-size: .92rem; line-height: 1.45;}
.fdv-imp {display: grid; grid-template-columns: 8.5rem minmax(0, 1fr) 9rem; gap: .8rem; align-items: center; padding: .45rem 0; border-bottom: 1px solid #E2D5BF; font-size: .95rem;}
.fdv-imp .barre {height: 6px; background: #E6DAC4; border-radius: 3px; overflow: hidden;}
.fdv-imp .barre i {display: block; height: 100%; background: #832A2C;}
.fdv-imp .val {text-align: right; font-variant-numeric: tabular-nums;}
.fdv-imp .val small {display: block; font-size: .78rem; color: #8A6A63; font-style: italic;}
.st-key-verdict {position: sticky; top: 3.5rem;}
.stTabs [role="tablist"] {gap: 2.6rem;}
[data-testid="stTab"] p {font-family: "Instrument Serif", serif; font-size: 1.9rem; line-height: 1.2; color: #832A2C;}
[data-testid="stTab"][aria-selected="false"] p {color: #A8817A;}
.fdv-bande {background: #832A2C; color: #F3ECDC; padding: 1.6rem 2rem 1.8rem; border-radius: 4px; display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1.25fr); gap: 2.5rem; margin-top: 1rem;}
.fdv-bande .fdv-surtitre {color: #F3ECDC; border-color: #A85456; margin-top: 0;}
.fdv-version {font-family: "Newsreader", serif; font-weight: 300; font-variation-settings: "opsz" 72; font-size: 6.4rem; line-height: .95; letter-spacing: -.02em; margin-top: .6rem;}
.fdv-alias {font-family: "Instrument Serif", serif; font-size: 1.6rem;}
.fdv-date {font-size: .9rem; color: #E9CFC6; margin-top: .3rem;}
.fdv-params {display: grid; grid-template-columns: auto minmax(0, 1fr); gap: .5rem 1.4rem; margin: 0; font-size: 1rem; align-content: start;}
.fdv-params dt {font-size: .7rem; letter-spacing: .14em; text-transform: uppercase; color: #E9CFC6; padding-top: .25rem;}
.fdv-params dd {margin: 0;}
.fdv-tuiles {display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); column-gap: 1.6rem; border-top: 1px solid #D8C9B0; margin-top: .6rem;}
.fdv-tuile {padding: 1rem 0 1.1rem; border-bottom: 1px solid #D8C9B0;}
.fdv-tuile .l {font-size: .72rem; letter-spacing: .16em; text-transform: uppercase; font-weight: 600; color: #832A2C;}
.fdv-tuile .n {font-family: "Instrument Serif", serif; font-size: 3.2rem; line-height: 1.05; color: #832A2C;}
.fdv-tuile .d {font-size: .88rem; color: #6E4A45; font-style: italic;}
.fdv-matrice {display: grid; grid-template-columns: 6.5rem minmax(0, 1fr) minmax(0, 1fr); gap: 6px; margin-top: .8rem;}
.fdv-matrice .tete, .fdv-matrice .cote {font-size: .7rem; letter-spacing: .14em; text-transform: uppercase; color: #832A2C;}
.fdv-matrice .tete {text-align: center; align-self: end;}
.fdv-matrice .cote {align-self: center;}
.fdv-matrice .case {border: 1px solid #D8C9B0; padding: .9rem .8rem; text-align: center;}
.fdv-matrice .case b {display: block; font-family: "Instrument Serif", serif; font-weight: 400; font-size: 2.8rem; line-height: 1;}
.fdv-matrice .case span {font-size: .85rem; font-style: italic;}
.fdv-matrice .vp {background: #832A2C; color: #F3ECDC; border-color: #832A2C;}
.fdv-matrice .fp {background: #F3B4AE; color: #5A1E20; border-color: #F3B4AE;}
.fdv-resume {display: flex; flex-wrap: wrap; gap: .4rem 2rem; font-size: 1rem; margin: .2rem 0 .8rem;}
.fdv-resume b {font-family: "Instrument Serif", serif; font-weight: 400; font-size: 1.7rem; color: #832A2C; margin-right: .3rem;}
.fdv-registre .ligne {display: grid; grid-template-columns: 4.5rem minmax(0, 1.4fr) minmax(0, 1fr) minmax(0, 1fr) minmax(0, 1.3fr) 7rem; gap: 1rem; align-items: center; padding: .6rem 0; border-bottom: 1px solid #D8C9B0;}
.fdv-registre .tete {font-size: .7rem; letter-spacing: .14em; text-transform: uppercase; color: #832A2C; padding-bottom: .3rem;}
.fdv-registre .v {font-family: "Newsreader", serif; font-weight: 300; font-variation-settings: "opsz" 72; font-size: 1.9rem; line-height: 1; color: #832A2C;}
.fdv-pastille {justify-self: end; background: #F3B4AE; color: #5A1E20; border-radius: 999px; padding: .2rem .9rem; font-size: .85rem;}
.fdv-pied {display: flex; flex-wrap: wrap; justify-content: space-between; gap: 1rem; margin-top: 3.5rem; padding-top: .7rem; border-top: 1px solid #D8C9B0; font-size: .72rem; letter-spacing: .16em; text-transform: uppercase; color: #832A2C;}
</style>"""


# ---------------------------------------------------------------- page

st.set_page_config(page_title="Un bon vin, selon le champion", page_icon=":material/wine_bar:",
                   layout="wide")
st.html(CSS)

champion = charger_champion()
modele = champion["modele"]
seuil = seuil_de(modele)
test_size = float(champion["params"].get("test_size", 0.3))
X, y, X_test, y_test = charger_donnees(test_size)
COLONNES = list(X.columns)
version = champion["version"]

st.html(f"""
<div class="fdv-haut"><span>{MODEL_NAME} · alias champion</span><span>Registry DagsHub · version {version}</span></div>
<h1 class="fdv-titre">Un <em>bon</em> vin,<br>selon le <em>champion</em></h1>
<div class="fdv-intro"><span class="num">/v{version}</span>
<p>Le modèle en service, tiré du Model Registry. Il a appris sur {fr(len(X), 0)} vinhos verdes,
rouges et blancs, à reconnaître ceux que les experts notent 7 sur 10 ou plus.
Composez un vin : il rend son verdict.</p></div>
<div class="fdv-bandeau"><span>Préparer</span><span>✤</span><span>Entraîner</span><span>✤</span>
<span>Enregistrer</span><span>✤</span><span>Surveiller</span><span>✤</span><span>Servir</span></div>
""")

if champion["source"] == "local":
    st.warning(f"DagsHub ne répond pas : l'app utilise la copie locale du champion. "
               f"({champion['erreur']})", icon=":material/cloud_off:")

onglet_simu, onglet_coulisses = st.tabs(["Le simulateur", "Les coulisses"])

# ---------------------------------------------------------------- onglet 1 : simulateur

with onglet_simu:
    if "couleur" not in st.session_state:
        vin_median(X, "Rouge")

    gauche, droite = st.columns([1.15, 1], gap="large")

    with gauche:
        st.html('<h2 class="fdv-h2">Composez <em>votre</em> vin</h2>'
                '<p class="fdv-lead">Onze mesures chimiques et une couleur, rien d\'autre : '
                "c'est tout ce que le modèle voit d'un vin.</p>")
        st.segmented_control("Couleur", ["Rouge", "Blanc"], key="couleur", required=True)
        b1, b2 = st.columns(2)
        b1.button("Partir d'un vrai vin", on_click=tirer_vin, args=(X_test, y_test),
                  type="primary", icon=":material/casino:", width="stretch")
        b2.button("Revenir au vin médian", on_click=vin_median,
                  args=(X, st.session_state["couleur"]), icon=":material/restart_alt:", width="stretch")

        for groupe in GROUPES:
            st.html(f'<div class="fdv-surtitre">{groupe}</div>')
            grille = st.columns(2, gap="medium")
            colonnes_groupe = [c for c, v in VARIABLES.items() if v[2] == groupe]
            for i, col in enumerate(colonnes_groupe):
                libelle, unite, _, dec = VARIABLES[col]
                pas = 10.0 ** -dec
                bas = np.floor(X[col].min() / pas) * pas
                haut = np.ceil(X[col].max() / pas) * pas
                grille[i % 2].slider(f"{libelle} ({unite})" if unite else libelle,
                                     float(round(bas, dec)), float(round(haut, dec)),
                                     step=pas, format=f"%.{dec}f", key=f"v_{col}")

    couleur = st.session_state["couleur"]
    vin = {col: st.session_state[f"v_{col}"] for col in VARIABLES}
    vin["is_red"] = 1.0 if couleur == "Rouge" else 0.0
    vin["is_white"] = 1.0 - vin["is_red"]
    X_vin = pd.DataFrame([vin])[COLONNES]
    p = float(modele.predict_proba(X_vin)[0, 1])
    bon = bool(modele.predict(X_vin)[0] == 1)

    note = ""
    origine = st.session_state.get("origine")
    if origine:
        intact = couleur == origine["couleur"] and all(
            abs(vin[c] - origine["valeurs"][c]) < 1e-9 for c in VARIABLES)
        if intact:
            verite = "noté 7 ou plus" if origine["bon"] else "noté moins de 7"
            juste = ("Le champion a vu juste." if bon == bool(origine["bon"])
                     else "Le champion se trompe sur celui-ci.")
            note = (f'Vin n°&nbsp;{origine["index"]} du jeu de test, {verite} par les experts. '
                    f"<em>{juste}</em>")
        else:
            note = f'Inspiré du vin n°&nbsp;{origine["index"]} du jeu de test, puis retouché.'

    verdict = "Un <em>bon</em> vin." if bon else "Pas un bon vin, <em>pas encore</em>."
    with droite:
        with st.container(key="verdict"):
            st.html(f"""
<div class="fdv-carte">
<div class="fdv-carte-haut"><span>Le verdict du champion</span><span>{MODEL_NAME} · v{version}</span></div>
<div class="fdv-carte-grille">
{verre(p, seuil, ROSE if couleur == "Rouge" else PAILLE)}
<div>
<div class="fdv-gros">{pct(p)}</div>
<div class="fdv-sous">de chances d'être un bon vin</div>
<div class="fdv-verdict">{verdict}</div>
<p class="fdv-explique">Le champion ne dit « bon » qu'au-delà de {pct(seuil, 1)} :
un seuil haut, pour que ses « bons » soient fiables.</p>
</div></div>
{f'<div class="fdv-origine">{note}</div>' if note else ""}
</div>""")

            poids = importances(modele, COLONNES)
            if poids is not None:
                bons = X[y == 1]
                lignes = []
                for col, w in poids.head(6).items():
                    if col == "couleur":
                        libelle, valeur = "Couleur", couleur
                        reference = f"{pct((bons['is_red'] == 1).mean())} de rouges"
                    else:
                        libelle, _, _, dec = VARIABLES[col]
                        valeur, reference = fr(vin[col], dec), fr(bons[col].mean(), dec)
                    lignes.append(
                        f'<div class="fdv-imp"><span>{libelle}</span>'
                        f'<span class="barre"><i style="width:{w / poids.max() * 100:.0f}%"></i></span>'
                        f'<span class="val">{valeur}<small>bons vins&nbsp;: {reference}</small></span></div>')
                st.html('<h3 class="fdv-h3">Ce qui <em>compte</em> pour le modèle</h3>'
                        '<p class="fdv-petit">Les six variables qui pèsent le plus dans ses décisions, '
                        "et votre vin face à la moyenne des bons vins.</p>" + "".join(lignes))

# ---------------------------------------------------------------- onglet 2 : coulisses

with onglet_coulisses:
    params = champion["params"]
    profondeur = params.get("max_depth", "None")
    run_id = champion["run_id"]
    lignes_params = [
        ("Algorithme", ALGOS.get(params.get("model"), params.get("model", "?"))),
        ("Classes", "rééquilibrées" if params.get("class_weight") == "balanced" else "telles quelles"),
        ("Arbres", params.get("n_estimators", "?") if params.get("model") != "logreg" else "—"),
        ("Profondeur", "illimitée" if profondeur in ("None", None) else profondeur),
        ("Seuil", fr(seuil, 3)),
        ("Optimisé pour", f"F{params.get('beta', '0.5')}".replace(".", ",")),
        ("Run", html.escape(str(champion["run_name"]))),
        ("Identifiant", html.escape(str(run_id))[:12] + "…"),
    ]
    st.html(f"""
<div class="fdv-bande">
<div>
<div class="fdv-surtitre">Le modèle en service</div>
<div class="fdv-version">v{version}</div>
<div class="fdv-alias">{MODEL_NAME} · alias <em>champion</em></div>
<div class="fdv-date">Enregistré le {date_fr(champion["enregistre"])} dans le Registry DagsHub</div>
</div>
<dl class="fdv-params">{"".join(f"<dt>{k}</dt><dd>{v}</dd>" for k, v in lignes_params)}</dl>
</div>""")
    a, b, _ = st.columns([1, 1, 1.4])
    if champion["experiment_id"]:
        a.link_button("Voir le run sur DagsHub", width="stretch", icon=":material/open_in_new:",
                      url=f"{mlflow.get_tracking_uri()}/#/experiments/{champion['experiment_id']}/runs/{run_id}")
    b.button("Recharger le champion", on_click=recharger, icon=":material/refresh:", width="stretch",
             help="Relit l'alias champion dans le Registry : utile juste après un lancement du DAG.")

    # --- les chiffres
    m = champion["metrics"]
    tuiles = [("Precision", "precision", "Quand il dit « bon », il a raison"),
              ("F0.5", "f05", "La métrique du champion / challenger"),
              ("Recall", "recall", "La part des bons vins qu'il repère"),
              ("AUC", "auc", "La qualité de son classement"),
              ("F1", "f1", "Precision et recall à parts égales"),
              ("Accuracy", "accuracy", "Tous vins confondus")]
    st.html('<h2 class="fdv-h2">Les <em>chiffres</em></h2>'
            f'<p class="fdv-lead">Mesurés par train.py sur le jeu de test ({pct(test_size)} des vins, '
            "jamais vus à l'entraînement) et enregistrés dans MLflow.</p>"
            '<div class="fdv-tuiles">' + "".join(
                f'<div class="fdv-tuile"><div class="l">{nom}</div>'
                f'<div class="n">{fr(m[cle], 3) if cle in m else "—"}</div><div class="d">{desc}</div></div>'
                for nom, cle, desc in tuiles) + "</div>")

    p_test = modele.predict_proba(X_test[COLONNES])[:, 1]
    pred_test = modele.predict(X_test[COLONNES])
    tn, fp, fn, tp = confusion_matrix(y_test, pred_test, labels=[0, 1]).ravel()
    precision_recalc = precision_score(y_test, pred_test, zero_division=0)

    gauche, droite = st.columns([1, 1.2], gap="large")
    with gauche:
        if "precision" in m:
            ok = abs(precision_recalc - m["precision"]) < 1e-9
            controle = (f"MLflow annonçait {fr(m['precision'], 3)} : "
                        + ("<em>les deux concordent.</em>" if ok else "<em>écart à vérifier.</em>"))
        else:
            controle = ""
        st.html(f"""
<h3 class="fdv-h3">Sur les {fr(len(X_test), 0)} vins <em>de test</em></h3>
<div class="fdv-matrice">
<div></div><div class="tete">Prédit bon</div><div class="tete">Prédit pas bon</div>
<div class="cote">Vraiment bon</div>
<div class="case vp"><b>{tp}</b><span>bons vins repérés</span></div>
<div class="case"><b>{fn}</b><span>bons vins manqués</span></div>
<div class="cote">Pas bon</div>
<div class="case fp"><b>{fp}</b><span>fausses alertes</span></div>
<div class="case"><b>{tn}</b><span>bien écartés</span></div>
</div>
<p class="fdv-petit">Recalculé à l'instant avec le champion : precision {fr(precision_recalc, 3)}. {controle}</p>""")

    with droite:
        st.html('<h3 class="fdv-h3">Pourquoi ce <em>seuil</em>&nbsp;?</h3>'
                '<p class="fdv-petit">Plus le seuil monte, plus ses « bons » sont sûrs (precision), '
                "mais plus il en laisse passer (recall). train.py garde celui qui maximise le F0.5 "
                "en validation croisée, sans regarder le jeu de test.</p>")
        prec, rec, seuils = precision_recall_curve(y_test, p_test)
        prec, rec = prec[:-1], rec[:-1]
        f05 = np.where(prec + rec > 0, 1.25 * prec * rec / np.maximum(0.25 * prec + rec, 1e-12), 0.0)
        courbes = (pd.DataFrame({"Seuil": seuils, "Precision": prec, "Recall": rec, "F0.5": f05})
                   .melt("Seuil", var_name="Métrique", value_name="Valeur"))
        lignes = alt.Chart(courbes).mark_line(strokeWidth=2.2).encode(
            x=alt.X("Seuil:Q", scale=alt.Scale(domain=[0, 1]), title="Seuil de décision"),
            y=alt.Y("Valeur:Q", scale=alt.Scale(domain=[0, 1]), title=None),
            color=alt.Color("Métrique:N", title=None, legend=alt.Legend(orient="top"),
                            scale=alt.Scale(domain=["Precision", "Recall", "F0.5"],
                                            range=[BORDEAUX, ROSE_FONCE, "#B89A74"])),
            tooltip=[alt.Tooltip("Seuil:Q", format=".3f"), "Métrique:N",
                     alt.Tooltip("Valeur:Q", format=".3f")])
        repere = pd.DataFrame({"Seuil": [seuil], "Valeur": [0.05], "texte": [f"champion : {fr(seuil, 3)}"]})
        regle = alt.Chart(repere).mark_rule(color=ENCRE, strokeDash=[4, 4]).encode(x="Seuil:Q")
        etiquette = alt.Chart(repere).mark_text(align="right", dx=-6, fontStyle="italic", color=ENCRE,
                                                fontSize=13).encode(x="Seuil:Q", y="Valeur:Q", text="texte:N")
        st.altair_chart((lignes + regle + etiquette).properties(height=300), width="stretch")

    # --- un lot de vins
    st.html('<h2 class="fdv-h2">Un <em>lot</em> de vins</h2>'
            '<p class="fdv-lead">Tirés au hasard dans le jeu de test : le modèle ne les a jamais vus.</p>')
    if "graine" not in st.session_state:
        st.session_state["graine"] = 17
    c1, c2 = st.columns([2, 1], vertical_alignment="bottom")
    taille = c1.slider("Nombre de vins", 5, 40, 12, key="taille_lot")
    c2.button("Tirer un autre lot", on_click=nouveau_lot, icon=":material/casino:", width="stretch")

    lot = X_test.sample(taille, random_state=st.session_state["graine"])
    p_lot = modele.predict_proba(lot[COLONNES])[:, 1]
    pred_lot = modele.predict(lot[COLONNES])
    vrai = y_test.loc[lot.index].to_numpy()
    justes = int((pred_lot == vrai).sum())
    st.html(f"""<div class="fdv-resume">
<span><b>{justes}/{taille}</b>bien classés</span>
<span><b>{int(vrai.sum())}</b>bons vins dans le lot, dont {int(((pred_lot == 1) & (vrai == 1)).sum())} repérés</span>
<span><b>{int(((pred_lot == 1) & (vrai == 0)).sum())}</b>fausse(s) alerte(s)</span></div>""")
    tableau = pd.DataFrame({
        "Vin n°": lot.index,
        "Couleur": np.where(lot["is_red"] == 1, "Rouge", "Blanc"),
        "Alcool": lot["alcohol"].round(1),
        "Acidité volatile": lot["volatile acidity"],
        "Sulfates": lot["sulphates"],
        "Densité": lot["density"],
        "Probabilité": p_lot,
        "Verdict": np.where(pred_lot == 1, "Bon", "Pas bon"),
        "Experts": np.where(vrai == 1, "Bon", "Pas bon"),
        "Juste": np.where(pred_lot == vrai, "✓", "✗"),
    })
    st.dataframe(tableau, hide_index=True, width="stretch", height=(taille + 1) * 35 + 3, column_config={
        "Vin n°": st.column_config.NumberColumn(format="%d"),
        "Alcool": st.column_config.NumberColumn("Alcool (% vol.)", format="%.1f"),
        "Acidité volatile": st.column_config.NumberColumn("Acidité volatile (g/L)", format="%.3f"),
        "Sulfates": st.column_config.NumberColumn("Sulfates (g/L)", format="%.2f"),
        "Densité": st.column_config.NumberColumn(format="%.4f"),
        "Probabilité": st.column_config.ProgressColumn(min_value=0.0, max_value=1.0, format="percent"),
    })

    # --- le registre
    st.html('<h2 class="fdv-h2">Le <em>registre</em></h2>'
            f'<p class="fdv-lead">Toutes les versions de {MODEL_NAME}. register_if_better.py ne crée une '
            "version, et ne lui donne l'alias champion, que si le challenger bat strictement le champion "
            "en F0.5 sur le même jeu de test : relancer le DAG sur les mêmes données ne change donc rien.</p>")
    try:
        versions = versions_registre()
    except Exception as err:
        st.info(f"Registre indisponible pour l'instant ({str(err).splitlines()[0][:120]}).")
    else:
        entete = ('<div class="ligne tete"><span>Version</span><span>Run</span><span>F0.5</span>'
                  "<span>Precision</span><span>Enregistrée le</span><span></span></div>")
        st.html('<div class="fdv-registre">' + entete + "".join(
            f'<div class="ligne"><span class="v">v{v["version"]}</span>'
            f'<span>{html.escape(str(v["run"]))}</span>'
            f'<span>{fr(v["f05"], 3) if v["f05"] is not None else "—"}</span>'
            f'<span>{fr(v["precision"], 3) if v["precision"] is not None else "—"}</span>'
            f'<span>{date_fr(v["date"])}</span>'
            f'<span>{"<span class=fdv-pastille>champion</span>" if v["champion"] else ""}</span></div>'
            for v in versions) + "</div>")

st.html('<div class="fdv-pied"><span>Projet MLOps · EFREI M2 Data Engineering and AI</span>'
        "<span>✤</span><span>Données UCI Wine Quality · CC BY 4.0</span></div>")
