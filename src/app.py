import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# Configuration de la page
st.set_page_config(page_title="Diagnostic Médical IA", page_icon="🩺", layout="centered")

# Style CSS pour une esthétique premium
st.markdown("""
    <style>
    .main {
        background-color: #f5f7f9;
    }
    .stButton>button {
        width: 100%;
        border-radius: 20px;
        height: 3em;
        background-color: #007bff;
        color: white;
        font-weight: bold;
    }
    .result-card {
        padding: 20px;
        border-radius: 15px;
        background-color: white;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        text-align: center;
    }
    </style>
    """, unsafe_allow_html=True)

def load_resources():
    """Charge le modèle, le scaler et l'encodeur."""
    try:
        model = joblib.load('models/knn_model.pkl')
        scaler = joblib.load('models/scaler.pkl')
        le = joblib.load('models/label_encoder.pkl')
        return model, scaler, le
    except:
        st.error("Ressources manquantes. Veuillez lancer l'entraînement (train.py) d'abord.")
        return None, None, None

def main():
    st.title("🩺 Assistant de Diagnostic Intelligent")
    st.write("Sélectionnez vos symptômes pour obtenir une prédiction basée sur l'algorithme k-NN.")
    
    model, scaler, le = load_resources()
    
    if model:
        st.subheader("📋 Liste des Symptômes")
        
        # Organisation en colonnes pour une meilleure visibilité
        col1, col2, col3 = st.columns(3)
        
        with col1:
            fievre = st.checkbox("Fièvre")
            toux = st.checkbox("Toux")
            fatigue = st.checkbox("Fatigue")
            maux_tete = st.checkbox("Maux de Tête")
            douleur_thoracique = st.checkbox("Douleur Thoracique")
        
        with col2:
            essoufflement = st.checkbox("Essoufflement")
            perte_gout = st.checkbox("Perte Goût / Odorat")
            maux_gorge = st.checkbox("Maux de Gorge")
            ecoulement_nasal = st.checkbox("Écoulement Nasal")
            douleurs_muscu = st.checkbox("Douleurs Musculaires")
            
        with col3:
            nausees = st.checkbox("Nausées")
            frissons = st.checkbox("Frissons")
            vertiges = st.checkbox("Vertiges")
            eruption = st.checkbox("Éruption Cutanée")
            
        # Création du vecteur d'entrée (doit correspondre à l'ordre du dataset)
        # Lordre est crucial : Fievre,Toux,Fatigue,MauxDeTete,DouleurThoracique,Essoufflement,PerteGoutOdorat,MauxDeGorge,EcoulementNasal,DouleursMusculaires,Nausees,Frissons,Vertiges,EruptionCutanee
        input_data = np.array([[
            1 if fievre else 0,
            1 if toux else 0,
            1 if fatigue else 0,
            1 if maux_tete else 0,
            1 if douleur_thoracique else 0,
            1 if essoufflement else 0,
            1 if perte_gout else 0,
            1 if maux_gorge else 0,
            1 if ecoulement_nasal else 0,
            1 if douleurs_muscu else 0,
            1 if nausees else 0,
            1 if frissons else 0,
            1 if vertiges else 0,
            1 if eruption else 0
        ]])
        
        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("Lancer le Diagnostic"):
            # Normalisation
            input_scaled = scaler.transform(input_data)
            
            # Prédiction
            prediction = model.predict(input_scaled)
            pred_class = le.inverse_transform(prediction)[0]
            
            # Probabilités
            probs = model.predict_proba(input_scaled)
            max_prob = np.max(probs) * 100
            
            # Affichage du résultat
            st.markdown(f"""
            <div class="result-card">
                <h3>Résultat du Diagnostic</h3>
                <h1 style="color: #e63946;">{pred_class}</h1>
                <p>Indice de confiance : <strong>{max_prob:.1f}%</strong></p>
            </div>
            """, unsafe_allow_html=True)
            
            if max_prob < 50:
                st.warning("⚠️ L'indice de confiance est faible. Consultez un professionnel de santé.")
                
            st.info("Note : Ceci est un projet pédagogique et ne remplace pas un avis médical réel.")

if __name__ == "__main__":
    main()
