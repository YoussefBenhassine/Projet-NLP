"""
Pipeline NLP complet : analyse de texte et détection de maladies
Consolidation de nlp_pipeline.py et disease_detector.py
"""
import os
import re
import json
from typing import Dict, List, Optional, Set
from pathlib import Path
import pandas as pd
from langdetect import detect, LangDetectException
import spacy
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.corpus import stopwords
import nltk

# Import transformers de manière conditionnelle
try:
    from transformers import pipeline
    TRANSFORMERS_AVAILABLE = True
except (ImportError, RuntimeError) as e:
    TRANSFORMERS_AVAILABLE = False
    print(f"⚠️ Transformers non disponible. Les résumés utiliseront une méthode simple.")

# Télécharger les ressources NLTK
try:
    nltk.download('punkt', quiet=True)
    nltk.download('stopwords', quiet=True)
except:
    pass

# Liste de fallback pour les maladies
ANIMAL_DISEASES_FALLBACK = [
    'grippe aviaire', 'avian flu', 'influenza aviaire', 'h5n1', 'h7n9',
    'rage', 'rabies', 'rabia',
    'peste porcine', 'swine flu', 'peste porcine africaine', 'african swine fever',
    'fièvre aphteuse', 'foot and mouth disease', 'fmd',
    'brucellose', 'brucellosis',
    'tuberculose bovine', 'bovine tuberculosis',
    'maladie de la vache folle', 'mad cow disease', 'bse',
    'fièvre catarrhale', 'bluetongue',
    'maladie de newcastle', 'newcastle disease',
    'grippe porcine', 'swine influenza',
    'peste équine', 'equine plague',
    'leishmaniose', 'leishmaniasis',
    'trypanosomiase', 'trypanosomiasis',
    'anthrax', 'charbon',
    'salmonellose', 'salmonellosis',
    'campylobactériose', 'campylobacteriosis',
    'listeriose', 'listeriosis',
    'zoonose', 'zoonosis', 'zoonoses'
]


# ============================================================================
# CLASSE DISEASE DETECTOR (intégrée)
# ============================================================================

class DiseaseDetector:
    """Détecteur de maladies animales basé sur une base de données"""
    
    def __init__(self, database_path: str = "data/diseases_database.json"):
        self.database_path = database_path
        self.diseases_db = self._load_database()
        self.all_terms = self._build_search_terms()
    
    def _load_database(self) -> Dict:
        """Charge la base de données des maladies"""
        try:
            if os.path.exists(self.database_path):
                with open(self.database_path, 'r', encoding='utf-8') as f:
                    return json.load(f)
            else:
                print(f"⚠️ Base de données non trouvée: {self.database_path}")
                return {"diseases": []}
        except Exception as e:
            print(f"⚠️ Erreur chargement base de données: {e}")
            return {"diseases": []}
    
    def _build_search_terms(self) -> Dict[str, List[str]]:
        """Construit un dictionnaire de tous les termes de recherche"""
        terms_map = {}
        
        for disease in self.diseases_db.get("diseases", []):
            name = disease.get("name", "").lower()
            synonyms = [s.lower() for s in disease.get("synonyms", [])]
            
            if name:
                if name not in terms_map:
                    terms_map[name] = []
                terms_map[name].append(name)
            
            for synonym in synonyms:
                if synonym not in terms_map:
                    terms_map[synonym] = []
                terms_map[synonym].append(name)
            
            for lang, lang_terms in disease.get("languages", {}).items():
                for term in lang_terms:
                    term_lower = term.lower()
                    if term_lower not in terms_map:
                        terms_map[term_lower] = []
                    terms_map[term_lower].append(name)
        
        return terms_map
    
    def detect_diseases(self, text: str, language: str = None) -> List[str]:
        """Détecte les maladies dans un texte"""
        if not text:
            return []
        
        text_lower = text.lower()
        diseases_found = set()
        
        for term, disease_names in self.all_terms.items():
            if len(term) > 2:
                pattern = r'\b' + re.escape(term) + r'\b'
                if re.search(pattern, text_lower, re.IGNORECASE):
                    diseases_found.update(disease_names)
        
        for disease in self.diseases_db.get("diseases", []):
            name = disease.get("name", "").lower()
            synonyms = [s.lower() for s in disease.get("synonyms", [])]
            
            for synonym in synonyms:
                if len(synonym) <= 5 and synonym.isupper():
                    pattern = r'\b' + re.escape(synonym) + r'\b'
                    if re.search(pattern, text, re.IGNORECASE):
                        diseases_found.add(name)
        
        return sorted(list(diseases_found))


# ============================================================================
# CLASSE NLP PIPELINE
# ============================================================================

class NLPPipeline:
    """Pipeline complet d'analyse NLP"""
    
    def __init__(self, model_name: str = "facebook/bart-large-cnn", 
                 disease_db_path: str = "data/diseases_database.json"):
        self.model_name = model_name
        self.summarizer = None
        self.nlp = None
        
        # Initialiser le détecteur de maladies
        try:
            self.disease_detector = DiseaseDetector(database_path=disease_db_path)
        except Exception as e:
            print(f"⚠️ Erreur initialisation DiseaseDetector: {e}")
            self.disease_detector = None
        
        # Initialiser spaCy
        try:
            self.nlp = spacy.load("fr_core_news_sm")
        except OSError:
            try:
                self.nlp = spacy.load("en_core_web_sm")
            except OSError:
                print("Attention: spaCy model non trouvé.")
                self.nlp = None
    
    def detect_language(self, text: str) -> str:
        """Détecte la langue du texte"""
        if not text or len(text) < 10:
            return 'unknown'
        try:
            return detect(text[:1000])
        except LangDetectException:
            return 'unknown'
    
    def get_text_stats(self, text: str) -> Dict:
        """Calcule les statistiques de base du texte"""
        if not text:
            return {'num_characters': 0, 'num_words': 0, 'num_sentences': 0}
        
        num_characters = len(text)
        try:
            words = word_tokenize(text)
            num_words = len([w for w in words if w.isalnum()])
            sentences = sent_tokenize(text)
            num_sentences = len(sentences)
        except:
            num_words = len(text.split())
            num_sentences = len(re.split(r'[.!?]+', text))
        
        return {
            'num_characters': num_characters,
            'num_words': num_words,
            'num_sentences': num_sentences
        }
    
    def extract_entities(self, text: str) -> Dict:
        """Extrait les entités nommées (lieux, organisations, etc.)"""
        if not self.nlp or not text:
            return {
                'locations': [],
                'organizations': [],
                'persons': [],
                'other_entities': []
            }
        
        try:
            doc = self.nlp(text[:10000])
            locations = []
            organizations = []
            persons = []
            other_entities = []
            
            for ent in doc.ents:
                if ent.label_ in ['LOC', 'GPE', 'FAC']:
                    locations.append(ent.text)
                elif ent.label_ in ['ORG']:
                    organizations.append(ent.text)
                elif ent.label_ in ['PERSON']:
                    persons.append(ent.text)
                else:
                    other_entities.append(ent.text)
            
            return {
                'locations': list(set(locations)),
                'organizations': list(set(organizations)),
                'persons': list(set(persons)),
                'other_entities': list(set(other_entities))
            }
        except Exception as e:
            print(f"Erreur extraction entités: {e}")
            return {
                'locations': [],
                'organizations': [],
                'persons': [],
                'other_entities': []
            }
    
    def detect_disease(self, text: str, language: str = None) -> List[str]:
        """Détecte les maladies mentionnées dans le texte"""
        if self.disease_detector:
            return self.disease_detector.detect_diseases(text, language=language)
        
        # Fallback
        text_lower = text.lower()
        diseases_found = []
        for disease in ANIMAL_DISEASES_FALLBACK:
            if disease.lower() in text_lower:
                diseases_found.append(disease)
        return list(set(diseases_found))
    
    def detect_source(self, url: str) -> str:
        """Détecte la source de l'article"""
        url_lower = url.lower()
        
        if 'facebook' in url_lower or 'fb.com' in url_lower:
            return 'Facebook'
        elif any(domain in url_lower for domain in ['who.int', 'cdc.gov', 'fao.org', 'oie.int', 'efsa.europa.eu', 'anses.fr', 'gouvernement.fr']):
            return 'Site officiel'
        elif any(domain in url_lower for domain in ['news', 'media', 'press', 'journal', 'lemonde', 'figaro', 'bbc', 'cnn', 'reuters']):
            return 'Média'
        else:
            return 'Autre'
    
    def generate_summary(self, text: str, max_length: int = 100) -> str:
        """Génère un résumé du texte"""
        if not text or len(text) < 50:
            return ""
        
        if not TRANSFORMERS_AVAILABLE:
            return self._simple_summary(text, max_length)
        
        if self.summarizer is None:
            try:
                self.summarizer = pipeline("summarization", model=self.model_name)
            except Exception as e:
                print(f"⚠️ Erreur chargement modèle résumé: {e}")
                return self._simple_summary(text, max_length)
        
        try:
            text_truncated = text[:2000]
            summary = self.summarizer(text_truncated, max_length=max_length, min_length=max_length//2, do_sample=False)
            if isinstance(summary, list) and len(summary) > 0:
                return summary[0].get('summary_text', '')
            return ""
        except Exception as e:
            print(f"⚠️ Erreur génération résumé: {e}")
            return self._simple_summary(text, max_length)
    
    def _simple_summary(self, text: str, max_words: int) -> str:
        """Résumé simple basé sur les premières phrases"""
        try:
            sentences = sent_tokenize(text)
            summary = []
            word_count = 0
            
            for sentence in sentences:
                words = sentence.split()
                if word_count + len(words) <= max_words:
                    summary.append(sentence)
                    word_count += len(words)
                else:
                    remaining = max_words - word_count
                    if remaining > 10:
                        partial = ' '.join(words[:remaining])
                        summary.append(partial)
                    break
            
            result = ' '.join(summary)
            result_words = result.split()
            if len(result_words) > max_words * 1.2:
                result = ' '.join(result_words[:max_words])
            
            return result
        except:
            words = text.split()[:max_words]
            return ' '.join(words)
    
    def process_article(self, article_data: Dict) -> Dict:
        """Traite un article complet avec toutes les analyses NLP"""
        text = article_data.get('text', '')
        title = article_data.get('title', '')
        url = article_data.get('url', '')
        
        full_text = f"{title} {text}".strip()
        
        language = self.detect_language(full_text)
        stats = self.get_text_stats(text)
        entities = self.extract_entities(full_text)
        diseases = self.detect_disease(full_text, language=language)
        source = self.detect_source(url)
        
        summary_50 = self.generate_summary(text, max_length=50)
        summary_100 = self.generate_summary(text, max_length=100)
        summary_150 = self.generate_summary(text, max_length=150)
        
        return {
            'url': url,
            'title': title,
            'text': text,
            'date': article_data.get('date', ''),
            'language': language,
            'num_characters': stats['num_characters'],
            'num_words': stats['num_words'],
            'num_sentences': stats['num_sentences'],
            'location': ', '.join(entities['locations'][:5]),
            'disease': ', '.join(diseases) if diseases else '',
            'source': source,
            'summary_50_words': summary_50,
            'summary_100_words': summary_100,
            'summary_150_words': summary_150,
            'organizations': ', '.join(entities['organizations'][:5]),
            'persons': ', '.join(entities['persons'][:5]),
            'other_entities': ', '.join(entities['other_entities'][:5])
        }
    
    def process_batch(self, articles: List[Dict]) -> pd.DataFrame:
        """Traite une liste d'articles et retourne un DataFrame"""
        results = []
        
        for article in articles:
            try:
                processed = self.process_article(article)
                results.append(processed)
            except Exception as e:
                print(f"Erreur traitement article {article.get('url', 'unknown')}: {e}")
                continue
        
        df = pd.DataFrame(results)
        return df


