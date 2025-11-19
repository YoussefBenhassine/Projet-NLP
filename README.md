# 🦠 Projet NLP - Analyse d'Articles sur les Maladies Animales

Projet complet de traitement NLP pour analyser des articles de news sur les maladies animales. Le pipeline inclut le scraping web, l'extraction de contenu, l'analyse NLP, et la création d'un dashboard interactif.

## 📁 Structure du Projet

```
projet-NLP/
├── data/
│   ├── urls.csv                 # Fichier CSV avec les URLs à analyser
│   ├── raw_html/                # Pages HTML brutes téléchargées
│   ├── extracted/               # Textes extraits (format JSON)
│   └── final_dataset.csv        # Dataset final enrichi (généré)
├── notebooks/
│   └── preprocessing.ipynb      # Notebook d'analyse exploratoire
├── src/
│   ├── __init__.py
│   ├── scraper.py               # Module de scraping web
│   ├── extractor.py             # Module d'extraction de contenu
│   ├── nlp_pipeline.py          # Pipeline NLP complet
│   ├── utils.py                 # Fonctions utilitaires
│   └── main.py                  # Script principal d'orchestration
├── dashboard/
│   └── app.py                   # Dashboard Streamlit
├── requirements.txt             # Dépendances Python
└── README.md                    # Ce fichier
```

## 🚀 Installation

### 1. Cloner ou télécharger le projet

```bash
cd projet-NLP
```

### 2. Créer un environnement virtuel (recommandé)

```bash
python -m venv venv
source venv/bin/activate  # Sur Linux/Mac
# ou
venv\Scripts\activate     # Sur Windows
```

### 3. Installer les dépendances

```bash
pip install -r requirements.txt
```

### 4. Installer les modèles spaCy

Pour le français :
```bash
python -m spacy download fr_core_news_sm
```

Pour l'anglais (si nécessaire) :
```bash
python -m spacy download en_core_web_sm
```

### 5. Préparer le fichier URLs

Assurez-vous que `data/urls.csv` contient une colonne `url` avec les URLs à analyser :

```csv
url
https://www.who.int/news-room/fact-sheets/detail/rabies
https://www.cdc.gov/flu/avianflu/index.htm
...
```

## 📊 Utilisation

### Pipeline Complet

Exécuter le pipeline complet (scraping → extraction → NLP) :

```bash
python -m src.main
```

Ou avec des options :

```bash
# Forcer la réexécution de toutes les étapes
python -m src.main --force-redo

# Exécuter seulement une étape spécifique
python -m src.main --step 1  # Scraping uniquement
python -m src.main --step 2  # Extraction uniquement
python -m src.main --step 3  # NLP uniquement
```

### Étapes Individuelles

#### 1. Scraping

```python
from src.scraper import WebScraper

scraper = WebScraper()
results = scraper.scrape_from_csv("data/urls.csv")
```

#### 2. Extraction

```python
from src.extractor import ContentExtractor

extractor = ContentExtractor()
articles = extractor.extract_all()
```

#### 3. Analyse NLP

```python
from src.nlp_pipeline import NLPPipeline

pipeline = NLPPipeline()
df = pipeline.process_batch(articles)
df.to_csv("data/final_dataset.csv", index=False)
```

### Notebook d'Analyse

Ouvrir le notebook Jupyter pour l'analyse exploratoire :

```bash
jupyter notebook notebooks/preprocessing.ipynb
```

Ou avec JupyterLab :

```bash
jupyter lab notebooks/preprocessing.ipynb
```

### Dashboard Streamlit

Lancer le dashboard interactif :

```bash
streamlit run dashboard/app.py
```

Le dashboard sera accessible à l'adresse : `http://localhost:8501`

## 📋 Colonnes du Dataset Final

Le fichier `data/final_dataset.csv` contient les colonnes suivantes :

- **url** : URL de l'article source
- **title** : Titre de l'article
- **text** : Texte complet de l'article
- **date** : Date de publication (format jj-mm-aaaa)
- **language** : Langue détectée (fr, en, etc.)
- **num_characters** : Nombre de caractères
- **num_words** : Nombre de mots
- **num_sentences** : Nombre de phrases
- **location** : Lieux mentionnés (séparés par virgule)
- **disease** : Maladies détectées (séparées par virgule)
- **source** : Type de source (Facebook, Média, Site officiel, Autre)
- **summary_50_words** : Résumé de 50 mots
- **summary_100_words** : Résumé de 100 mots
- **summary_150_words** : Résumé de 150 mots
- **organizations** : Organisations mentionnées
- **persons** : Personnes mentionnées
- **other_entities** : Autres entités nommées

## 🔧 Configuration

### Modifier le délai entre requêtes

Dans `src/scraper.py` :

```python
scraper = WebScraper(delay=2.0)  # 2 secondes entre chaque requête
```

### Changer le modèle de résumé

Dans `src/nlp_pipeline.py` :

```python
pipeline = NLPPipeline(model_name="facebook/bart-large-cnn")
```

### Gérer la base de données des maladies

Le système utilise maintenant une base de données JSON externe (`data/diseases_database.json`) au lieu d'une liste codée en dur.

**Ajouter une maladie :**
```bash
python add_disease.py
```

Ou éditez directement `data/diseases_database.json`.

Voir `MANAGE_DISEASES.md` pour plus de détails.

## 🛠️ Technologies Utilisées

- **Scraping** : `requests`, `beautifulsoup4`, `newspaper3k`
- **NLP** : `spacy`, `nltk`, `langdetect`, `transformers`
- **Résumé** : `transformers` (modèles BART/BERT)
- **Analyse** : `pandas`, `numpy`
- **Visualisation** : `matplotlib`, `seaborn`, `plotly`, `wordcloud`
- **Dashboard** : `streamlit`

## ⚠️ Notes Importantes

1. **Respect des robots.txt** : Le scraper inclut un délai entre les requêtes. Respectez les conditions d'utilisation des sites web.

2. **Modèles spaCy** : Assurez-vous d'installer les modèles spaCy appropriés pour votre langue principale.

3. **Résumés** : Le premier chargement du modèle de résumé peut prendre du temps (téléchargement du modèle).

4. **Erreurs** : Le pipeline gère automatiquement les erreurs (URLs inaccessibles, HTML vide, etc.) et continue le traitement.

5. **Performance** : Pour de grandes quantités d'URLs, le traitement peut prendre du temps, notamment pour l'analyse NLP.

## 📝 Exemple d'Utilisation Complète

```python
from src.main import Pipeline

# Créer le pipeline
pipeline = Pipeline(
    urls_csv="data/urls.csv",
    output_csv="data/final_dataset.csv"
)

# Exécuter tout le pipeline
df = pipeline.run_full_pipeline()

# Ou étape par étape
pipeline.step1_scrape()
articles = pipeline.step2_extract()
df = pipeline.step3_nlp(articles)
```

## 🤝 Contribution

Pour améliorer le projet :

1. Ajouter de nouvelles maladies dans `ANIMAL_DISEASES`
2. Améliorer l'extraction de dates
3. Ajouter de nouvelles visualisations dans le dashboard
4. Optimiser les performances du pipeline

## 📄 Licence

Ce projet est fourni à des fins éducatives et de recherche.

## 🆘 Support

En cas de problème :

1. Vérifiez que toutes les dépendances sont installées
2. Vérifiez que les modèles spaCy sont téléchargés
3. Consultez les logs d'erreur dans la console
4. Assurez-vous que le fichier `urls.csv` est correctement formaté

---

**Bon analyse ! 🚀**

