from sklearn.neighbors import KNeighborsClassifier

def get_knn_model(n_neighbors=5, metric='euclidean'):
    """
    Initialise et retourne un modèle k-Nearest Neighbors.
    
    Fondements Théoriques :
    -----------------------
    - k-NN est un algorithme d'apprentissage supervisé non-paramétrique.
    - Principe : Pour prédire la classe d'un nouveau point, l'algorithme cherche 
      les 'k' points les plus proches dans l'espace multidimensionnel.
    - Distance : 
        * Euclidienne : Racine carrée de la somme des carrés des différences (L2).
        * Manhattan : Somme des valeurs absolues des différences (L1).
    - Vote Majoritaire : La classe la plus représentée parmi les k voisins est 
      attribuée au nouveau point.
    - Influence de k : 
        * Un petit k est sensible au bruit (overfitting).
        * Un grand k lisse trop la frontière (underfitting).
    """
    model = KNeighborsClassifier(n_neighbors=n_neighbors, metric=metric)
    return model
