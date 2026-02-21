import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import pandas as pd
import os

def display_metrics(y_true, y_pred, classes):
    """
    Calcule et affiche les métriques de performance.
    """
    # 1. Accuracy
    acc = accuracy_score(y_true, y_pred)
    print(f"\nAccuracy Globale : {acc:.2f}")
    
    # 2. Classification Report
    # On identifie les classes effectivement présentes dans y_true ou y_pred
    labels_present = np.unique(np.concatenate((y_true, y_pred)))
    target_names_present = [classes[i] for i in labels_present]
    
    report = classification_report(y_true, y_pred, labels=labels_present, target_names=target_names_present)
    print("\nRapport de Classification :")
    print(report)
    
    # 3. Matrice de Confusion
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', xticklabels=classes, yticklabels=classes, cmap='Blues')
    plt.title('Matrice de Confusion')
    plt.ylabel('Réel')
    plt.xlabel('Prédit')
    
    if not os.path.exists('models'):
        os.makedirs('models')
    plt.savefig('models/confusion_matrix.png')
    print("Matrice de confusion sauvegardée dans 'models/confusion_matrix.png'")

def interpret_results():
    """
    Explication pédagogique des métriques pour un jury médical.
    """
    interpretation = """
    --- INTERPRÉTATION MÉDICALE ---
    - Precision : Parmi les cas diagnostiqués comme 'Malade', combien le sont réellement ? 
      (Éviter les faux positifs pour ne pas inquiéter inutilement).
    - Recall (Sensibilité) : Parmi tous les vrais malades, combien avons-nous réussi à détecter ?
      (CRITIQUE : En médecine, on veut minimiser les FAUX NÉGATIFS pour ne pas rater une maladie grave).
    - F1-Score : Équilibre entre précision et recall.
    """
    print(interpretation)

if __name__ == "__main__":
    import sys
    sys.path.append(os.path.join(os.path.dirname(__file__), '.'))
    from train import run_training
    
    # On entraîne pour obtenir les données de test
    X_test, y_test, model, classes = run_training()
    
    # Prédictions
    y_pred = model.predict(X_test)
    
    # Évaluation
    display_metrics(y_test, y_pred, classes)
    interpret_results()
