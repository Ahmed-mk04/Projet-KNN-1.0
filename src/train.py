import matplotlib.pyplot as plt
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '.'))

from preprocessing import load_data, preprocess_data
from model import get_knn_model

def find_best_k(X_train, X_test, y_train, y_test, max_k=15):
    """
    Méthode du coude (Elbow Method) pour identifier le k optimal.
    Elle calcule le taux d'erreur pour différentes valeurs de k.
    """
    error_rates = []
    
    # On teste k de 1 jusqu'à max_k (ou la taille du dataset)
    limit = min(max_k, len(X_train))
    
    for i in range(1, limit):
        knn = get_knn_model(n_neighbors=i)
        knn.fit(X_train, y_train)
        pred_i = knn.predict(X_test)
        error_rates.append(np.mean(pred_i != y_test))
    
    # Visualisation
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, limit), error_rates, color='blue', linestyle='dashed', marker='o', 
             markerfacecolor='red', markersize=10)
    plt.title("Taux d'erreur vs Valeur de K")
    plt.xlabel('K')
    plt.ylabel("Taux d'erreur")
    
    # On s'assure que le dossier models existe
    if not os.path.exists('models'):
        os.makedirs('models')
        
    plt.savefig('models/elbow_method.png')
    print("Graphique de la méthode du coude sauvegardé dans 'models/elbow_method.png'")
    
    # Trouver le k avec l'erreur minimale
    best_k = error_rates.index(min(error_rates)) + 1
    return best_k

def run_training():
    print("Début de l'entraînement...")
    
    # Chargement et Preprocessing
    df = load_data('data/dataset.csv')
    X, y, classes = preprocess_data(df)
    
    # Division Train/Test
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    
    # Optimisation de k
    best_k = find_best_k(X_train, X_test, y_train, y_test)
    print(f"Meilleure valeur de k identifiée : {best_k}")
    
    # Entraînement final
    final_model = get_knn_model(n_neighbors=best_k)
    final_model.fit(X_train, y_train)
    
    # Sauvegarde du modèle
    joblib.dump(final_model, 'models/knn_model.pkl')
    print("Modèle final sauvegardé dans 'models/knn_model.pkl'")
    
    return X_test, y_test, final_model, classes

if __name__ == "__main__":
    run_training()
