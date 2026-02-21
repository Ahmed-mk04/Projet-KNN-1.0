import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
import joblib
import os

def load_data(filepath):
    """
    Charge le dataset à partir d'un fichier CSV.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Le fichier {filepath} est introuvable.")
    return pd.read_csv(filepath)

def preprocess_data(df):
    """
    Nettoyage, encodage et normalisation des données.
    
    Justification de l'encodage :
    - Pour les symptômes (Oui/Non), nous utilisons un mappage binaire Simple (0/1) 
      car il n'y a pas de hiérarchie complexe.
    - Pour la cible (Diagnostic), nous utilisons LabelEncoder pour transformer les 
      noms de maladies en entiers exploitables par k-NN.
    """
    
    # 1. Gestion des valeurs manquantes (Suppression pour ce projet pédagogique)
    df = df.dropna()
    
    # 2. Encodage des symptômes (Oui/Non -> 1/0)
    # On applique cela à toutes les colonnes sauf 'Diagnostic'
    symptom_cols = [col for col in df.columns if col != 'Diagnostic']
    for col in symptom_cols:
        df[col] = df[col].map({'Oui': 1, 'Non': 0, 'Qui': 1}).fillna(0).astype(int)
        
    # 3. Encodage de la variable cible
    le = LabelEncoder()
    df['Diagnostic'] = le.fit_transform(df['Diagnostic'])
    
    # Sauvegarde de l'encodeur pour l'interface utilisateur
    os.makedirs('models', exist_ok=True)
    joblib.dump(le, 'models/label_encoder.pkl')
    
    # 4. Séparation Features (X) et Cible (y)
    X = df.drop('Diagnostic', axis=1)
    y = df['Diagnostic']
    
    # 5. Normalisation (Important pour k-NN car basé sur la distance euclidienne)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Sauvegarde du scaler
    joblib.dump(scaler, 'models/scaler.pkl')
    
    return X_scaled, y, le.classes_

if __name__ == "__main__":
    # Test rapide
    try:
        data = load_data('data/dataset.csv')
        X, y, classes = preprocess_data(data)
        print("Classes détectées :", classes)
        print("Forme de X :", X.shape)
        print("Preprocessing terminé avec succès.")
    except Exception as e:
        print(f"Erreur lors du preprocessing : {e}")
