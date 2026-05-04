
##### DIALLO MAMADOU CHERIF - UNIVERSITE CLERMONT AUVERGNE
---

# 🧾 Table Detection - Document AI (DETR)

Ce projet implémente un système de détection automatique de tableaux dans des documents (factures et relevés bancaires) à l’aide d’un modèle de deep learning basé sur **DETR (Detection Transformer)**.

---

## 🚀 Objectif du projet

Le projet vise à :

* Détecter automatiquement les tableaux dans des images de documents
* Extraire les coordonnées des tableaux détectés
* Découper (crop) les zones contenant les tableaux
* Tester le système avec **pytest**

---

## 🧠 Modèle utilisé

Nous utilisons le modèle :

👉 `TahaDouaji/detr-doc-table-detection`

Basé sur :

👉 **DETR (Detection Transformer)**

Ce modèle permet de détecter :

* tableaux bordés
* tableaux sans bordure

---

## 📦 Installation

### 1. Cloner le projet

```bash
git clone <repo-url>
cd projet-dataleon
```

---

### 2. Créer un environnement virtuel

```bash
python -m venv venv
venv\Scripts\activate   # Windows
```

---

### 3. Installer les dépendances

```bash
pip install -r requirements.txt
```

---

## 📁 Structure du projet

```
app/
│   detector.py        # Classe principale de détection

tests/
│   test_detector.py   # Tests pytest
│   data/              # Images de test

main.py                # Script de test rapide
```

---

## ⚙️ Utilisation

### 🔍 Détection de tableaux

```python
from app.detector import TableDetector

detector = TableDetector()

results = detector.predict("tests/data/invoice_sample.jpg")

print(results)
```

---

### ✂️ Découpage d’un tableau pour bien visualiser le retour

```python
from PIL import Image

image = Image.open("tests/data/invoice_sample.jpg")

box = results[0]["box"]

detector.crop_table(image, box, "cropped_table.jpg")
```

---

## 📊 Format de sortie

Le modèle retourne :

```python
[
  {
    "label": "table",
    "score": 0.98,
    "box": [x1, y1, x2, y2]
  }
]
```

---

## 🧪 Lancer les tests

```bash
pytest -v
```

---

## ✅ Scénarios testés

### ✔ Cas de succès

* Détection de tableaux dans factures
* Détection de tableaux dans documents bancaires

### ❌ Cas d’erreur

* Image sans table
* Fichier inexistant

---

## ⚠️ Limites du modèle

* Peut générer des faux positifs sur des blocs de texte structurés
* Sensible au seuil de confiance (`threshold`)
* Ne comprend pas le contenu des tableaux (uniquement localisation)

---

## 👨‍💻 Auteur

Projet réalisé dans le cadre d’un test technique backend / IA.

---

## 📌 Note

Ce projet utilise des modèles pré-entraînés provenant de Hugging Face et nécessite une connexion internet lors du premier chargement.

---

