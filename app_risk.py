import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from streamlit_option_menu import option_menu
from sklearn.calibration import calibration_curve
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve, brier_score_loss

# --- CONFIGURATION DE LA PAGE ---
st.set_page_config(page_title="Dashboard IRB - Pilotage des Risques", layout="wide", initial_sidebar_state="expanded")

# --- BANNIÈRE TITRE ---
st.markdown("""
    <div style="background-color:#1e3a8a; padding:20px; border-radius:10px; border-bottom: 5px solid #fbbf24;">
        <h1 style="color:white; text-align:center; font-size:30px; font-family:sans-serif;">
            <strong>Projet : Modélisation des paramètres Bâlois | Direction des Risques | 2026</strong>
        </h1>
    </div>
    """, unsafe_allow_html=True)
st.write("") 

# --- GESTION DU STOCKAGE DES DONNÉES (Session State) ---
if 'df_master' not in st.session_state:
    st.session_state.df_master = None

# --- FONCTION DE CHARGEMENT / GÉNÉRATION ---
@st.cache_data
def get_bank_data(uploaded_file=None, sampling_rate=1.0):
    if uploaded_file is not None:
        data = pd.read_csv(uploaded_file)
        if sampling_rate < 1.0:
            data = data.sample(frac=sampling_rate, random_state=42)
        return data
    
    np.random.seed(42)
    n = 10000
    df = pd.DataFrame({
        'ID_Contrepartie': range(1, n + 1),
        'Age_Client': np.random.randint(18, 75, n),
        'Revenu_Net_Annuel': np.random.normal(38000, 12000, n).clip(12000),
        'Rating_Interne': np.random.randint(100, 900, n), 
        'Ratio_DTI': np.random.uniform(0.1, 0.55, n) 
    })
    logit = (0.006 * (900 - df['Rating_Interne'])) + (6.5 * df['Ratio_DTI']) - 5.5
    df['Defaut_12M'] = np.random.binomial(1, 1 / (1 + np.exp(-logit)))
    
    # Injection de quelques NaNs et Doublons pour la démo
    df.loc[0:5, 'Revenu_Net_Annuel'] = np.nan
    df = pd.concat([df, df.iloc[[0, 1]]], ignore_index=True) 
    
    bins = [0, 350, 550, 750, 1000]
    labels = ['Grade D (High Risk)', 'Grade C', 'Grade B', 'Grade A (Low Risk)']
    df['Classe_Risque'] = pd.cut(df['Rating_Interne'], bins=bins, labels=labels)
    return df

# --- SIDEBAR ---
with st.sidebar:
    st.title("Risk Analytics")
    menu = option_menu(
        menu_title="Menu Principal",
        options=["Intégration & Qualité", "Traitement des Données", "Analyse du Portefeuille", "Calibration du Modèle PD", "Tests de Résistance"],
        icons=["cloud-upload", "tools", "bar-chart-line", "gear", "graph-down"],
        default_index=0,
        styles={"nav-link-selected": {"background-color": "#1e3a8a"}}
    )
    
    st.divider()
    file = st.file_uploader("Charger un fichier IRB (CSV)", type=["csv"])
    
    use_sampling = st.checkbox("Activer l'échantillonnage", value=False)
    sample_size = 1.0
    if use_sampling:
        sample_size = st.slider("Conserver (%)", 5, 95, 20) / 100

    if st.button("Réinitialiser la base"):
        st.session_state.df_master = None
        st.rerun()

# Initialisation
if st.session_state.df_master is None:
    st.session_state.df_master = get_bank_data(file, sampling_rate=sample_size)

df = st.session_state.df_master

# Badge d'état dans la Sidebar
has_nan = df.isnull().sum().sum() > 0
has_dup = df.duplicated(subset=['ID_Contrepartie']).any()

with st.sidebar:
    st.write("---")
    st.write("**État du Portefeuille :**")
    if not has_nan and not has_dup:
        st.success("Base prête pour calcul")
    else:
        st.error("Nettoyage requis")

# --- 1. INTÉGRATION & QUALITÉ ---
if menu == "Intégration & Qualité":
    st.header("Diagnostic de Qualité")
    purs = df.duplicated().sum()
    impurs = df.duplicated(subset=['ID_Contrepartie']).sum() - purs
    
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Lignes", len(df))
    k2.metric("Doublons Purs", purs)
    k3.metric("Doublons Impurs", impurs)
    k4.metric("Valeurs NaNs", df.isnull().sum().sum())
    
    st.dataframe(df.head(10), use_container_width=True)

# --- 2. TRAITEMENT DES DONNÉES ---
elif menu == "Traitement des Données":
    st.header("Nettoyage et Export")
    
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Gestion des Doublons")
        if st.button("Supprimer Doublons Purs"):
            df = df.drop_duplicates()
            st.session_state.df_master = df
            st.rerun()
        if st.button("Résoudre Doublons Impurs"):
            df = df.drop_duplicates(subset=['ID_Contrepartie'], keep='last')
            st.session_state.df_master = df
            st.rerun()

    with c2:
        st.subheader("Gestion des Manquants")
        cols_nan = df.columns[df.isnull().any()].tolist()
        if cols_nan:
            target_cols = st.multiselect("Colonnes :", cols_nan)
            method = st.radio("Méthode :", ["Médiane", "Zéro", "Suppression"])
            if st.button("Appliquer Imputation"):
                if method == "Médiane":
                    for c in target_cols: df[c] = df[c].fillna(df[c].median())
                elif method == "Zéro":
                    for c in target_cols: df[c] = df[c].fillna(0)
                else: df = df.dropna(subset=target_cols)
                st.session_state.df_master = df
                st.rerun()
        else:
            st.write("Aucun NaN détecté.")

    st.divider()
    st.subheader("Exportation de la base nettoyée")
    csv = df.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="Télécharger le fichier IRB nettoyé (CSV)",
        data=csv,
        file_name='portefeuille_irb_nettoye.csv',
        mime='text/csv',
        help="Télécharge la version actuelle de la base après vos traitements."
    )

# --- 3. ANALYSE DU PORTEFEUILLE ---
elif menu == "Analyse du Portefeuille":
    st.header("Analyse Statistique")
    col1, col2 = st.columns(2)
    with col1:
        st.write("**Répartition par Rating Grade**")
        fig, ax = plt.subplots()
        df['Classe_Risque'].value_counts().sort_index().plot(kind='bar', color='#1e3a8a', ax=ax)
        st.pyplot(fig)
    with col2:
        st.write("**Boxplot Revenu vs Défaut**")
        fig, ax = plt.subplots()
        sns.boxplot(x='Defaut_12M', y='Revenu_Net_Annuel', data=df, palette='YlGnBu', ax=ax)
        st.pyplot(fig)

# --- 4. CALIBRATION DU MODÈLE PD ---
elif menu == "Calibration du Modèle PD":
    st.header("🧪 Calibration de la Probabilité de Défaut")
    
    if has_nan:
        st.error("La base contient des valeurs manquantes. Passez par l'onglet 'Traitement des Données' avant de calibrer.")
    else:
        # Préparation des données
        features = ['Age_Client', 'Rating_Interne', 'Ratio_DTI']
        X, y = df[features], df['Defaut_12M']
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Entraînement
        model = LogisticRegression().fit(X_train, y_train)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        # Métriques
        m1, m2, m3 = st.columns(3)
        auc_v = roc_auc_score(y_test, y_pred_proba)
        m1.metric("Gini (Discrimination)", f"{(2 * auc_v - 1):.4f}")
        m2.metric("AUC", f"{auc_v:.4f}")
        m3.metric("Brier Score (Calibration)", f"{brier_score_loss(y_test, y_pred_proba):.4f}")
        
        # Graphiques
        col_chart1, col_chart2 = st.columns(2)
        
        with col_chart1:
            st.subheader("Courbe ROC")
            fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
            fig_roc, ax_roc = plt.subplots()
            ax_roc.plot(fpr, tpr, color='#1e3a8a', label=f'AUC = {auc_v:.2f}')
            ax_roc.plot([0, 1], [0, 1], '--', color='gray')
            ax_roc.set_xlabel("Taux de Faux Positifs")
            ax_roc.set_ylabel("Taux de Vrais Positifs")
            st.pyplot(fig_roc)
            
        with col_chart2:
            st.subheader("Calibration Plot")
            # Calcul de la courbe de calibration
            prob_true, prob_pred = calibration_curve(y_test, y_pred_proba, n_bins=10)
            
            fig_cal, ax_cal = plt.subplots()
            ax_cal.plot(prob_pred, prob_true, "s-", label="Modèle PD", color='#1e3a8a')
            ax_cal.plot([0, 1], [0, 1], "--", label="Parfaitement calibré", color="gray")
            ax_cal.set_xlabel("Probabilité prédite")
            ax_cal.set_ylabel("Fréquence réelle de défaut")
            ax_cal.legend()
            st.pyplot(fig_cal)
            
        st.info("""
        **Comment lire ce graphique ?**
        - Si la courbe est sur la diagonale grise : Le modèle est parfaitement calibré.
        - Si la courbe est au-dessus : Le modèle sous-estime le risque.
        - Si la courbe est en-dessous : Le modèle sur-estime le risque (trop prudent).
        """)

# --- 5. TESTS DE RÉSISTANCE ---
elif menu == "Tests de Résistance":
    st.header("Scénarios de Stress-Testing")
    features = ['Age_Client', 'Rating_Interne', 'Ratio_DTI']
    model_full = LogisticRegression().fit(df[features], df['Defaut_12M'])
    
    choc_rating = st.sidebar.slider("Choc Rating (%)", 0, 50, 15)
    choc_dti = st.sidebar.slider("Choc DTI (%)", 0, 100, 25)
    
    df_st = df.copy()
    df_st['Rating_Interne'] *= (1 - choc_rating/100)
    df_st['Ratio_DTI'] *= (1 + choc_dti/100)
    
    p_base, p_stress = model_full.predict_proba(df[features])[:, 1], model_full.predict_proba(df_st[features])[:, 1]
    
    r1, r2 = st.columns([1, 2])
    r1.metric("PD Baseline", f"{p_base.mean():.2%}")
    r1.metric("PD Stressée", f"{p_stress.mean():.2%}", delta=f"+{((p_stress.mean()/p_base.mean())-1):.1%}")
    with r2:
        fig, ax = plt.subplots()
        sns.kdeplot(p_base, fill=True, label="Baseline")
        sns.kdeplot(p_stress, fill=True, color="red", label="Stress")
        st.pyplot(fig)

st.divider()
st.caption("Projet : Modélisation des paramètres Bâlois | Direction des Risques | 2026")