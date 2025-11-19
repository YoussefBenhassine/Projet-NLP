"""
Script simplifié pour exécuter le pipeline complet
"""
import sys
import os
from pathlib import Path

# Ajouter src au path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

# Changer vers le répertoire du projet
os.chdir(project_root)

try:
    from src.main import Pipeline
except ImportError as e:
    print(f"❌ Erreur d'import: {e}")
    print("Assurez-vous d'être dans le répertoire du projet et que toutes les dépendances sont installées.")
    sys.exit(1)

if __name__ == "__main__":
    print("🚀 Démarrage du pipeline NLP...\n")
    
    try:
        pipeline = Pipeline()
        df = pipeline.run_full_pipeline()
        
        if df is not None and len(df) > 0:
            print(f"\n✅ Pipeline terminé avec succès!")
            print(f"📊 Dataset final: {len(df)} articles")
            print(f"📁 Fichier: data/final_dataset.csv")
        else:
            print("\n⚠️ Pipeline terminé mais aucun article n'a été traité.")
            print("Vérifiez les URLs dans data/urls.csv et votre connexion internet.")
    except Exception as e:
        print(f"\n❌ Erreur lors de l'exécution du pipeline: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

