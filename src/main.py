"""
Script principal pour orchestrer le pipeline complet
"""
import os
import json
import pandas as pd
from pathlib import Path
from tqdm import tqdm

from .data_collection import WebScraper, ContentExtractor, get_url_hash, save_json, load_json, ensure_dir
from .nlp_analysis import NLPPipeline


class Pipeline:
    """Pipeline complet de traitement"""
    
    def __init__(self, 
                 urls_csv: str = "data/urls.csv",
                 raw_html_dir: str = "data/raw_html",
                 extracted_dir: str = "data/extracted",
                 output_csv: str = "data/final_dataset.csv"):
        """
        Args:
            urls_csv: Fichier CSV avec les URLs
            raw_html_dir: Répertoire pour les HTML bruts
            extracted_dir: Répertoire pour les extractions JSON
            output_csv: Fichier CSV final
        """
        self.urls_csv = urls_csv
        self.raw_html_dir = raw_html_dir
        self.extracted_dir = extracted_dir
        self.output_csv = output_csv
        self.url_mapping_file = os.path.join(raw_html_dir, "url_mapping.json")
        
        # Initialiser les composants
        self.scraper = WebScraper(output_dir=raw_html_dir, delay=1.0)
        self.extractor = ContentExtractor(raw_html_dir=raw_html_dir, extracted_dir=extracted_dir)
        self.nlp_pipeline = NLPPipeline()
    
    def save_url_mapping(self, url_to_filepath: dict):
        """Sauvegarde le mapping URL -> fichier HTML"""
        mapping = {}
        for url, filepath in url_to_filepath.items():
            if filepath:
                url_hash = get_url_hash(url)
                mapping[url_hash] = {
                    'url': url,
                    'filepath': filepath
                }
        save_json(mapping, self.url_mapping_file)
    
    def load_url_mapping(self) -> dict:
        """Charge le mapping URL -> fichier HTML"""
        if os.path.exists(self.url_mapping_file):
            return load_json(self.url_mapping_file)
        return {}
    
    def step1_scrape(self, force_redo: bool = False):
        """Étape 1: Scraper les URLs"""
        print("=" * 60)
        print("ÉTAPE 1: Scraping des URLs")
        print("=" * 60)
        
        # Vérifier si déjà fait
        if not force_redo and os.path.exists(self.url_mapping_file):
            print("Scraping déjà effectué. Utiliser force_redo=True pour refaire.")
            return
        
        # Lire les URLs
        df = pd.read_csv(self.urls_csv)
        urls = df['url'].tolist()
        print(f"Nombre d'URLs à scraper: {len(urls)}")
        
        # Scraper
        results = self.scraper.scrape_urls(urls)
        
        # Sauvegarder le mapping
        self.save_url_mapping(results)
        
        success_count = sum(1 for v in results.values() if v)
        print(f"\n✓ Scraping terminé: {success_count}/{len(urls)} URLs téléchargées")
    
    def step2_extract(self, force_redo: bool = False):
        """Étape 2: Extraire le contenu"""
        print("\n" + "=" * 60)
        print("ÉTAPE 2: Extraction du contenu")
        print("=" * 60)
        
        # Charger le mapping URL -> fichier
        url_mapping = self.load_url_mapping()
        
        if not url_mapping:
            print("Erreur: Aucun mapping URL trouvé. Exécutez d'abord step1_scrape().")
            return []
        
        # Extraire pour chaque URL
        articles = []
        for url_hash, mapping_data in tqdm(url_mapping.items(), desc="Extraction"):
            url = mapping_data['url']
            html_filepath = mapping_data['filepath']
            
            if not html_filepath or not os.path.exists(html_filepath):
                print(f"Fichier HTML manquant pour {url}")
                continue
            
            # Vérifier si déjà extrait
            json_path = os.path.join(self.extracted_dir, f"{url_hash}.json")
            if not force_redo and os.path.exists(json_path):
                try:
                    article = load_json(json_path)
                    articles.append(article)
                    continue
                except:
                    pass
            
            # Extraire
            extracted = self.extractor.extract_from_html_file(html_filepath, url)
            if extracted and extracted.get('text'):
                save_json(extracted, json_path)
                articles.append(extracted)
        
        print(f"\n✓ Extraction terminée: {len(articles)} articles extraits")
        return articles
    
    def step3_nlp(self, articles: list = None, force_redo: bool = False):
        """Étape 3: Analyse NLP"""
        print("\n" + "=" * 60)
        print("ÉTAPE 3: Analyse NLP")
        print("=" * 60)
        
        # Charger les articles si non fournis
        if articles is None:
            articles = []
            for json_file in Path(self.extracted_dir).glob('*.json'):
                try:
                    article = load_json(str(json_file))
                    articles.append(article)
                except:
                    continue
        
        if not articles:
            print("Aucun article à traiter. Exécutez d'abord step2_extract().")
            return None
        
        print(f"Traitement de {len(articles)} articles...")
        
        # Traiter avec le pipeline NLP
        df = self.nlp_pipeline.process_batch(articles)
        
        # Sauvegarder le dataset final
        ensure_dir(os.path.dirname(self.output_csv))
        # Nettoyer les retours à la ligne dans les colonnes texte pour améliorer la lisibilité
        df_clean = df.copy()
        text_columns = ['title', 'text', 'summary_50_words', 'summary_100_words', 'summary_150_words']
        for col in text_columns:
            if col in df_clean.columns:
                df_clean[col] = df_clean[col].astype(str).str.replace('\n', ' ', regex=False).str.replace('\r', ' ', regex=False)
                df_clean[col] = df_clean[col].str.replace('  ', ' ', regex=False)  # Remplacer doubles espaces
        
        # Sauvegarder avec quoting pour gérer les guillemets et virgules
        # Gérer le cas où le fichier est ouvert
        try:
            df_clean.to_csv(self.output_csv, index=False, encoding='utf-8-sig', quoting=1)  # quoting=1 = QUOTE_ALL
        except PermissionError:
            # Si le fichier est verrouillé, sauvegarder avec un nom alternatif
            import datetime
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            alt_filename = self.output_csv.replace('.csv', f'_{timestamp}.csv')
            print(f"\n⚠️  Le fichier {self.output_csv} est verrouillé (probablement ouvert dans Excel).")
            print(f"💾 Sauvegarde dans: {alt_filename}")
            df_clean.to_csv(alt_filename, index=False, encoding='utf-8-sig', quoting=1)
            self.output_csv = alt_filename  # Mettre à jour le chemin pour l'affichage
        
        print(f"\n✓ Analyse NLP terminée")
        print(f"✓ Dataset final sauvegardé: {self.output_csv}")
        print(f"  Colonnes: {', '.join(df.columns)}")
        print(f"  Lignes: {len(df)}")
        
        return df
    
    def run_full_pipeline(self, force_redo: bool = False):
        """Exécute le pipeline complet"""
        print("\n" + "🚀 DÉMARRAGE DU PIPELINE COMPLET" + "\n")
        
        # Étape 1: Scraping
        self.step1_scrape(force_redo=force_redo)
        
        # Étape 2: Extraction
        articles = self.step2_extract(force_redo=force_redo)
        
        # Étape 3: NLP
        df = self.step3_nlp(articles=articles, force_redo=force_redo)
        
        print("\n" + "=" * 60)
        print("✅ PIPELINE TERMINÉ AVEC SUCCÈS")
        print("=" * 60)
        print(f"Dataset final disponible: {self.output_csv}")
        
        return df


def main():
    """Point d'entrée principal"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Pipeline NLP pour analyse d\'articles')
    parser.add_argument('--force-redo', action='store_true', 
                       help='Forcer la réexécution de toutes les étapes')
    parser.add_argument('--step', choices=['1', '2', '3', 'all'], default='all',
                       help='Étape à exécuter (1=scrape, 2=extract, 3=nlp, all=tout)')
    
    args = parser.parse_args()
    
    pipeline = Pipeline()
    
    if args.step == '1':
        pipeline.step1_scrape(force_redo=args.force_redo)
    elif args.step == '2':
        pipeline.step2_extract(force_redo=args.force_redo)
    elif args.step == '3':
        pipeline.step3_nlp(force_redo=args.force_redo)
    else:
        pipeline.run_full_pipeline(force_redo=args.force_redo)


if __name__ == "__main__":
    main()

