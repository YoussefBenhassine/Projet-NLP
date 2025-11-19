"""
Package src pour le projet NLP
"""
from .data_collection import WebScraper, ContentExtractor
from .nlp_analysis import NLPPipeline, DiseaseDetector
from .main import Pipeline

__all__ = ['WebScraper', 'ContentExtractor', 'NLPPipeline', 'DiseaseDetector', 'Pipeline']
