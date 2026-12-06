# Projet 1 — CBIR : Recherche d'images par contenu

## 1. Présentation

Ce projet consiste à développer un moteur de recherche d'images similaires basé sur leur contenu visuel (CBIR — Content-Based Image Retrieval).

L'utilisateur peut téléverser une image, choisir un descripteur, une distance et le nombre de résultats souhaités. Le système retourne les images les plus similaires présentes dans la collection.

## 2. Technologies utilisées

- Python
- OpenCV
- NumPy
- SciPy
- Scikit-image
- Mahotas
- Bitdesc
- Scikit-learn
- FastAPI
- Streamlit
- Pandas
- Pillow
- Joblib

## 3. Structure du projet

```text
projetIA2/
│
├── dataset/
│   └── dataset/
│       ├── animals/
│       ├── Iris/
│       └── wildfire/
│
├── signatures/
│   ├── signature_glcm.npy
│   ├── signature_haralick.npy
│   ├── signature_bitdesc.npy
│   ├── signature_bitdesc_haralick.npy
│   ├── signature_bitdesc_glcm.npy
│   ├── metadata_images.pickle
│   ├── scaler_bitdesc_haralick.joblib
│   └── scaler_bitdesc_glcm.joblib
│
├── descriptor.py
├── extractor.py
├── api.py
├── app.py
├── evaluation.ipynb
├── rapport_cbir.pdf
├── requirements.txt
└── README.md
```

## 4. Environnement virtuel

Créer un environnement virtuel :

```bash
python -m venv .venv
```

Activer l'environnement sous Windows PowerShell :

```powershell
.venv\Scripts\Activate.ps1
```

## 5. Installation des dépendances

Installer les bibliothèques :

```bash
pip install -r requirements.txt
```

## 6. Préparation des données

Placer le jeu de données fourni dans le dossier :

```text
dataset/dataset/
```

Conserver l'organisation des dossiers par classe.

Les images ne sont pas incluses dans le dépôt GitHub.

## 7. Indexation des images

Pour générer les cinq bases de signatures :

```bash
python extractor.py
```

Cette opération produit :

- La base GLCM.
- La base Haralick.
- La base Bitdesc.
- La combinaison Bitdesc + Haralick.
- La combinaison Bitdesc + GLCM.

Les deux bases combinées sont normalisées avec StandardScaler.

Les normaliseurs et les métadonnées sont également sauvegardés.

## 8. Lancement de l'API FastAPI

Dans un premier terminal :

```bash
uvicorn api:app --reload --port 8000
```

L'API est accessible à l'adresse :

```text
http://127.0.0.1:8000
```

Documentation interactive :

```text
http://127.0.0.1:8000/docs
```

### Routes disponibles

| Méthode | Route | Fonction |
|---|---|---|
| GET | /health | Vérifier le fonctionnement de l'API |
| GET | /options | Obtenir les descripteurs et distances |
| POST | /recherche | Rechercher des images similaires |
| GET | /images/{index} | Afficher une image |

## 9. Lancement de Streamlit

Dans un deuxième terminal, activer l'environnement virtuel puis exécuter :

```bash
streamlit run app.py
```

L'interface permet de :

- Téléverser une image.
- Choisir parmi cinq descripteurs.
- Choisir parmi quatre distances.
- Sélectionner entre 5 et 30 résultats.
- Visualiser les images similaires.
- Consulter les distances et les classes des résultats.

## 10. Évaluation

L'évaluation est réalisée dans le notebook :

```text
evaluation.ipynb
```

La métrique utilisée est la précision@10 (P@10).

Les 20 configurations sont évaluées à partir des cinq descripteurs et des quatre distances :

- Euclidienne.
- Manhattan.
- Chebyshev.
- Canberra.

Les résultats sont présentés dans le rapport PDF.

## 11. Résultat principal

La meilleure configuration obtenue lors de l'évaluation est :

**Bitdesc + Canberra : 46,34 % de P@10.**

La deuxième meilleure configuration est Bitdesc + Haralick avec Manhattan : 44,44 %.

## 12. Utilisation de l'intelligence artificielle

Des outils d'intelligence artificielle générative ont été utilisés comme aide à la compréhension de certaines notions, au débogage, à l'amélioration du code et à la rédaction de la documentation du projet.

Les tests et l'exécution du projet ont été réalisés dans l'environnement de développement.

## 13. Auteur

Projet réalisé dans le cadre du cours 420-IAB-TT à l'Institut Teccart.