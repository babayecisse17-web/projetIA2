import streamlit as st
import requests
import pandas as pd

from io import BytesIO
from PIL import Image


API_URL = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="CBIR - Recherche d'images",
    page_icon="🖼️",
    layout="wide"
)

st.title("🖼️ CBIR - Recherche d'images similaires")

st.write(
    "Téléversez une image pour retrouver les images "
    "visuellement similaires dans notre base de données."
)

st.divider()

DESCRIPTEURS = {
    "glcm": "GLCM",
    "haralick": "Haralick",
    "bitdesc": "Bitdesc",
    "bitdesc_haralick": "Bitdesc + Haralick",
    "bitdesc_glcm": "Bitdesc + GLCM"
}

DISTANCES = {
    "euclidean": "Euclidienne",
    "cityblock": "Manhattan",
    "chebyshev": "Chebyshev",
    "canberra": "Canberra"
}


def verifier_api():
    try:
        reponse = requests.get(
            f"{API_URL}/health",
            timeout=5
        )
        reponse.raise_for_status()
        return True
    except requests.RequestException:
        return False


def charger_options():
    reponse = requests.get(
        f"{API_URL}/options",
        timeout=10
    )
    reponse.raise_for_status()
    return reponse.json()


def rechercher_images(image, descripteur, distance, nombre):
    fichiers = {
        "fichier": (
            image.name,
            image.getvalue(),
            image.type
        )
    }

    donnees = {
        "descripteur": descripteur,
        "distance": distance,
        "k": nombre
    }

    reponse = requests.post(
        f"{API_URL}/recherche",
        files=fichiers,
        data=donnees,
        timeout=120
    )

    reponse.raise_for_status()
    return reponse.json()


def charger_image(index):
    reponse = requests.get(
        f"{API_URL}/images/{index}",
        timeout=15
    )

    reponse.raise_for_status()

    return Image.open(
        BytesIO(reponse.content)
    )


if verifier_api():
    st.sidebar.success("🟢 API connectée")
else:
    st.sidebar.error("🔴 API non disponible")
    st.error(
        "Impossible de contacter l'API FastAPI. "
        "Vérifiez que le serveur est démarré."
    )
    st.stop()


try:
    options = charger_options()
    descripteurs_api = options["descripteurs"]
    distances_api = options["distances"]

except requests.RequestException as erreur:
    st.error(f"Impossible de récupérer les options : {erreur}")
    st.stop()


with st.sidebar:
    st.header("⚙️ Paramètres de recherche")

    descripteurs_disponibles = [
        element["nom"]
        for element in descripteurs_api
    ]

    descripteur_selectionne = st.selectbox(
        "Choisir un descripteur",
        descripteurs_disponibles,
        format_func=lambda x: DESCRIPTEURS.get(x, x)
    )

    distances_disponibles = [
        element["nom"]
        for element in distances_api
    ]

    distance_selectionnee = st.selectbox(
        "Choisir une distance",
        distances_disponibles,
        format_func=lambda x: DISTANCES.get(x, x)
    )

    nombre_resultats = st.slider(
        "Nombre d'images similaires",
        min_value=5,
        max_value=30,
        value=10
    )

    st.divider()

    st.subheader("Descripteurs disponibles")

    for element in descripteurs_api:
        nom = DESCRIPTEURS.get(
            element["nom"],
            element["nom"]
        )

        st.write(
            f"**{nom} :** {element['dimension']} caractéristiques"
        )

    st.divider()

    st.subheader("Distances disponibles")

    for element in distances_api:
        nom = DISTANCES.get(
            element["nom"],
            element["nom"]
        )
        st.write(f"- {nom}")


st.header("1. Charger une image")

image_chargee = st.file_uploader(
    "Sélectionnez une image",
    type=["jpg", "jpeg", "png", "bmp", "tiff"]
)


if image_chargee is not None:
    try:
        image_pil = Image.open(
            BytesIO(image_chargee.getvalue())
        )

        image_grise = image_pil.convert("L")

        st.subheader("Image sélectionnée")

        colonne1, colonne2 = st.columns(2)

        with colonne1:
            st.image(
                image_pil,
                caption="Image originale",
                use_container_width=True
            )

        with colonne2:
            st.image(
                image_grise,
                caption="Image en niveaux de gris",
                use_container_width=True
            )

    except Exception:
        st.error("Impossible de lire l'image sélectionnée.")
        st.stop()

    st.divider()

    st.header("2. Lancer la recherche")

    if st.button(
        "🔍 Rechercher les images similaires",
        type="primary",
        use_container_width=True
    ):
        with st.spinner("Recherche en cours..."):
            try:
                resultat = rechercher_images(
                    image_chargee,
                    descripteur_selectionne,
                    distance_selectionnee,
                    nombre_resultats
                )

                st.session_state["resultats"] = resultat

                st.session_state["configuration"] = {
                    "descripteur": descripteur_selectionne,
                    "distance": distance_selectionnee
                }

            except requests.HTTPError as erreur:
                if erreur.response is not None:
                    try:
                        detail = erreur.response.json().get(
                            "detail",
                            erreur.response.text
                        )
                    except ValueError:
                        detail = erreur.response.text
                else:
                    detail = str(erreur)

                st.error(f"Erreur pendant la recherche : {detail}")

            except requests.RequestException as erreur:
                st.error(f"Impossible de contacter l'API : {erreur}")

            except Exception as erreur:
                st.error(f"Une erreur est survenue : {erreur}")


if "resultats" in st.session_state:
    resultat = st.session_state["resultats"]
    configuration = st.session_state["configuration"]

    st.divider()
    st.header("3. Résultats de la recherche")

    nom_descripteur = DESCRIPTEURS.get(
        configuration["descripteur"],
        configuration["descripteur"]
    )

    nom_distance = DISTANCES.get(
        configuration["distance"],
        configuration["distance"]
    )

    st.success(
        f"{resultat['nombre_resultats']} images retrouvées "
        f"avec {nom_descripteur} et la distance {nom_distance}."
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Images retrouvées",
            resultat["nombre_resultats"]
        )

    with col2:
        st.metric(
            "Distance utilisée",
            nom_distance
        )

    with col3:
        st.metric(
            "Temps d'exécution",
            f"{resultat['temps_ms']:.2f} ms"
        )

    st.divider()
    st.subheader("Images similaires")

    resultats = resultat["resultats"]
    colonnes = st.columns(5)

    for i, element in enumerate(resultats):
        with colonnes[i % 5]:
            st.markdown(f"### Rang {element['rang']}")

            try:
                image_similaire = charger_image(
                    element["index"]
                )

                st.image(
                    image_similaire,
                    use_container_width=True
                )

            except Exception:
                st.warning("Image indisponible")

            st.write(f"**Nom :** {element['nom']}")
            st.write(f"**Classe :** {element['classe']}")
            st.write(
                f"**Distance :** {element['distance']:.4f}"
            )

    st.divider()
    st.subheader("📊 Répartition des résultats par classe")

    classes = [
        element["classe"]
        for element in resultats
    ]

    tableau_classes = (
        pd.Series(classes)
        .value_counts()
        .reset_index()
    )

    tableau_classes.columns = [
        "Classe",
        "Nombre d'images"
    ]

    st.dataframe(
        tableau_classes,
        use_container_width=True,
        hide_index=True
    )


st.divider()

st.caption(
    "Projet CBIR - Recherche d'images par contenu visuel"
)
