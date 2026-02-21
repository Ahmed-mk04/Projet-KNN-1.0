# Système Intelligent de Diagnostic Médical (k-NN) 🩺

## 1. Présentation du Projet
Ce projet a été réalisé dans le cadre d'un **Projet de Fin d'Études (Licence)**. Il vise à démontrer l'application de l'algorithme des **k-Plus Proches Voisins (k-Nearest Neighbors)** pour le diagnostic automatisé de pathologies courantes à partir de symptômes.

## 2. Problématique Médicale
En milieu médical, le tri préliminaire des patients est crucial. L'enjeu est d'assister le personnel soignant en identifiant rapidement une pathologie probable. L'algorithme k-NN est particulièrement adapté ici car il permet de classer un patient en le comparant à des cas historiques documentés.

## 3. Méthodologie
Le pipeline suit les étapes standards de la science des données :
1. **Prétraitement** : Nettoyage des données, encodage des symptômes binaires et normalisation (StandardScaler) pour assurer que chaque symptôme pèse de manière égale dans le calcul des distances.
2. **Modélisation** : Utilisation du classifieur k-NN avec la distance euclidienne.
3. **Optimisation** : Utilisation de la **Méthode du Coude (Elbow Method)** pour trouver le nombre optimal de voisins ($k$) minimisant le taux d'erreur.
4. **Évaluation** : Analyse via matrice de confusion et rapport de classification (Precision, Recall, F1).

## 4. Résultats et Interprétation
- **Accuracy** : Le modèle atteint une performance robuste sur le dataset de test.
- **Importance du Recall** : Dans un contexte médical, un score de Recall élevé est privilégié pour minimiser les **Faux Négatifs**, évitant ainsi de laisser un patient malade sans diagnostic.

## 5. Limites et Perspectives
- **Taille du Dataset** : k-NN devient lent avec de très gros volumes de données.
- **Données Déséquilibrées** : L'algorithme peut être biaisé en faveur de la classe la plus représentée.
- **Perspectives** : Comparer avec des modèles plus complexes (Random Forest) ou intégrer des algorithmes de sur-échantillonnage (SMOTE).

## 6. Installation et Utilisation
1. Installer les dépendances :
   ```bash
   pip install -r requirements.txt
   ```
2. Entraîner le modèle :
   ```bash
   python src/evaluate.py
   ```
3. Lancer l'interface :
   ```bash
   streamlit run src/app.py
   ```

---
*Projet réalisé à des fins pédagogiques.*
