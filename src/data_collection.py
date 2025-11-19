"""
Module de collecte de données : scraping web et extraction de contenu
Consolidation de scraper.py, extractor.py et utils.py
"""
import os
import json
import time
import re
import hashlib
import requests
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, List, Any
from tqdm import tqdm
from bs4 import BeautifulSoup
import pandas as pd
import newspaper
from newspaper import Article
from dateutil import parser as date_parser


# ============================================================================
# FONCTIONS UTILITAIRES
# ============================================================================

def get_url_hash(url: str) -> str:
    """Génère un hash MD5 pour une URL (nom de fichier unique)"""
    return hashlib.md5(url.encode()).hexdigest()


def ensure_dir(path: str) -> None:
    """Crée un répertoire s'il n'existe pas"""
    Path(path).mkdir(parents=True, exist_ok=True)


def save_json(data: Dict[Any, Any], filepath: str) -> None:
    """Sauvegarde un dictionnaire en JSON"""
    ensure_dir(os.path.dirname(filepath))
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def load_json(filepath: str) -> Dict[Any, Any]:
    """Charge un fichier JSON"""
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)


# ============================================================================
# CLASSE SCRAPER
# ============================================================================

class WebScraper:
    """Classe pour scraper les pages web"""
    
    def __init__(self, output_dir: str = "data/raw_html", delay: float = 1.0):
        """
        Args:
            output_dir: Répertoire de sortie pour les fichiers HTML
            delay: Délai entre les requêtes (en secondes)
        """
        self.output_dir = output_dir
        self.delay = delay
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
        })
        ensure_dir(output_dir)
    
    def download_html(self, url: str) -> Optional[str]:
        """Télécharge le contenu HTML d'une URL"""
        try:
            response = self.session.get(url, timeout=30, allow_redirects=True)
            response.raise_for_status()
            return response.text
        except requests.exceptions.RequestException as e:
            print(f"Erreur lors du téléchargement de {url}: {e}")
            return None
    
    def save_html(self, url: str, html_content: str) -> str:
        """Sauvegarde le contenu HTML dans un fichier"""
        url_hash = get_url_hash(url)
        filename = f"{url_hash}.html"
        filepath = os.path.join(self.output_dir, filename)
        
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(html_content)
        
        return filepath
    
    def scrape_urls(self, urls: list) -> dict:
        """Scrape une liste d'URLs"""
        results = {}
        
        for url in tqdm(urls, desc="Scraping URLs"):
            html_content = self.download_html(url)
            
            if html_content:
                filepath = self.save_html(url, html_content)
                results[url] = filepath
            else:
                results[url] = None
            
            time.sleep(self.delay)
        
        return results
    
    def scrape_from_csv(self, csv_path: str = "data/urls.csv") -> dict:
        """Scrape les URLs depuis un fichier CSV"""
        df = pd.read_csv(csv_path)
        urls = df['url'].tolist()
        return self.scrape_urls(urls)


# ============================================================================
# CLASSE EXTRACTOR
# ============================================================================

class ContentExtractor:
    """Classe pour extraire le contenu des pages HTML"""
    
    def __init__(self, raw_html_dir: str = "data/raw_html", 
                 extracted_dir: str = "data/extracted"):
        """
        Args:
            raw_html_dir: Répertoire contenant les fichiers HTML bruts
            extracted_dir: Répertoire de sortie pour les extractions
        """
        self.raw_html_dir = raw_html_dir
        self.extracted_dir = extracted_dir
        ensure_dir(extracted_dir)
    
    def extract_with_newspaper(self, url: str, html_content: str) -> Dict:
        """Extrait le contenu avec newspaper3k"""
        try:
            article = Article(url)
            article.set_html(html_content)
            article.parse()
            
            return {
                'title': article.title or '',
                'text': article.text or '',
                'date': article.publish_date.isoformat() if article.publish_date else None
            }
        except Exception as e:
            print(f"Erreur newspaper3k pour {url}: {e}")
            return {'title': '', 'text': '', 'date': None}
    
    def extract_with_bs4(self, html_content: str) -> Dict:
        """Extraction de fallback avec BeautifulSoup"""
        soup = BeautifulSoup(html_content, 'html.parser')
        
        # Extraire le titre
        title = ''
        if soup.title:
            title = soup.title.get_text(strip=True)
        elif soup.find('h1'):
            title = soup.find('h1').get_text(strip=True)
        
        # Extraire le texte principal
        for script in soup(["script", "style", "nav", "footer", "header"]):
            script.decompose()
        
        text = soup.get_text(separator=' ', strip=True)
        text = ' '.join(text.split())
        
        return {'title': title, 'text': text, 'date': None}
    
    def extract_date_from_text(self, text: str, html_content: str) -> Optional[str]:
        """Tente d'extraire une date depuis le texte ou le HTML"""
        date_patterns = [
            r'\d{1,2}[-/]\d{1,2}[-/]\d{4}',
            r'\d{4}[-/]\d{1,2}[-/]\d{1,2}',
            r'\d{1,2}\s+\w+\s+\d{4}',
        ]
        
        for pattern in date_patterns:
            matches = re.findall(pattern, text[:2000])
            if matches:
                try:
                    date_obj = date_parser.parse(matches[0], fuzzy=True)
                    return date_obj.strftime('%d-%m-%Y')
                except:
                    continue
        
        soup = BeautifulSoup(html_content, 'html.parser')
        meta_date = soup.find('meta', property='article:published_time') or \
                   soup.find('meta', {'name': 'date'}) or \
                   soup.find('meta', {'name': 'pubdate'})
        
        if meta_date:
            try:
                date_str = meta_date.get('content') or meta_date.get('value')
                date_obj = date_parser.parse(date_str)
                return date_obj.strftime('%d-%m-%Y')
            except:
                pass
        
        return None
    
    def extract_from_html_file(self, html_filepath: str, url: str) -> Dict:
        """Extrait le contenu depuis un fichier HTML"""
        try:
            with open(html_filepath, 'r', encoding='utf-8') as f:
                html_content = f.read()
        except Exception as e:
            print(f"Erreur lecture fichier {html_filepath}: {e}")
            return None
        
        extracted = self.extract_with_newspaper(url, html_content)
        
        if not extracted['text'] or len(extracted['text']) < 100:
            bs4_result = self.extract_with_bs4(html_content)
            if not extracted['title']:
                extracted['title'] = bs4_result['title']
            if not extracted['text'] or len(extracted['text']) < len(bs4_result['text']):
                extracted['text'] = bs4_result['text']
        
        if not extracted['date']:
            date_str = self.extract_date_from_text(extracted['text'], html_content)
            extracted['date'] = date_str
        
        extracted['url'] = url
        return extracted
    
    def extract_all(self, url_mapping_file: str = None) -> list:
        """Extrait le contenu de tous les fichiers HTML"""
        results = []
        
        url_mapping = {}
        if url_mapping_file and os.path.exists(url_mapping_file):
            mapping_data = load_json(url_mapping_file)
            for url_hash, data in mapping_data.items():
                url_mapping[url_hash] = data['url']
        
        html_files = list(Path(self.raw_html_dir).glob('*.html'))
        
        for html_file in html_files:
            url_hash = html_file.stem
            url = url_mapping.get(url_hash)
            
            if not url:
                with open(html_file, 'r', encoding='utf-8') as f:
                    html_content = f.read()
                
                soup = BeautifulSoup(html_content, 'html.parser')
                canonical = soup.find('link', {'rel': 'canonical'})
                if canonical:
                    url = canonical.get('href')
                elif soup.find('meta', property='og:url'):
                    url = soup.find('meta', property='og:url').get('content')
            
            if not url:
                url = f"file://{html_file.name}"
            
            extracted = self.extract_from_html_file(str(html_file), url)
            if extracted:
                json_path = os.path.join(self.extracted_dir, f"{url_hash}.json")
                save_json(extracted, json_path)
                results.append(extracted)
        
        return results


