import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import pickle, json
from sklearn.metrics import roc_curve, precision_recall_curve
import warnings
warnings.filterwarnings("ignore")

st.set_page_config(page_title="Fraud Detection — E-commerce", page_icon="🔍", layout="wide")

st.markdown("""
<style>
    .metric-card { background: linear-gradient(135deg, #1e3a5f, #2d6a9f); border-radius: 12px; padding: 20px; text-align: center; color: white; }
    .fraud-card  { background: linear-gradient(135deg, #7f1d1d, #dc2626); border-radius: 12px; padding: 20px; text-align: center; color: white; }
    .safe-card   { background: linear-gradient(135deg, #14532d, #16a34a); border-radius: 12px; padding: 20px; text-align: center; color: white; }
</style>""", unsafe_allow_html=True)

FEATURES = ["account_age_days","total_transactions_user","avg_amount_user","amount",
            "promo_used","avs_match","cvv_result","three_ds_flag","shipping_distance_km","hour",
            "channel","merchant_category","country","bin_country"]

@st.cache_data
def load_data():
    df = pd.read_csv("transactions.csv")
    df["transaction_time"] = pd.to_datetime(df["transaction_time"])
    df["hour"] = df["transaction_time"].dt.hour
    return df

@st.cache_resource
def load_models():
    try:
        with open("model_rf.pkl","rb") as f: rf = pickle.load(f)
        with open("model_lr.pkl","rb") as f: lr = pickle.load(f)
        with open("encoders.pkl","rb") as f: enc = pickle.load(f)
        with open("metrics.json","r") as f: met = json.load(f)
        tr = pd.read_parquet("test_results.parquet")
        return rf, lr, enc, met, tr, True
    except FileNotFoundError:
        return None, None, None, None, None, False

df = load_data()
rf, lr, encoders, metrics, test_results, models_ready = load_models()

st.sidebar.image("https://img.icons8.com/fluency/96/fraud.png", width=80)
st.sidebar.title("🔍 Fraud Detection")
page = st.sidebar.radio("Navigation", ["📊 Dashboard","🤖 Modèles ML","🔮 Prédiction"])
st.sidebar.markdown("---")
st.sidebar.markdown(f"**Dataset :** {len(df):,} transactions")
st.sidebar.markdown(f"**Fraudes :** {df['is_fraud'].sum():,} ({df['is_fraud'].mean()*100:.2f}%)")
if models_ready: st.sidebar.success("✅ Modèles chargés")
else: st.sidebar.error("⚠️ Lance `python train.py`")

# ── PAGE 1 ─────────────────────────────────────────────────────────────────────
if page == "📊 Dashboard":
    st.title("📊 Tableau de Bord — Détection de Fraude E-commerce")
    st.markdown("---")
    fraud = df[df["is_fraud"]==1]; legit = df[df["is_fraud"]==0]
    col1,col2,col3,col4 = st.columns(4)
    with col1: st.markdown(f'<div class="metric-card"><h2>{len(df):,}</h2><p>Total Transactions</p></div>', unsafe_allow_html=True)
    with col2: st.markdown(f'<div class="fraud-card"><h2>{len(fraud):,}</h2><p>Frauduleuses</p></div>', unsafe_allow_html=True)
    with col3: st.markdown(f'<div class="safe-card"><h2>{len(legit):,}</h2><p>Légitimes</p></div>', unsafe_allow_html=True)
    with col4: st.markdown(f'<div class="metric-card"><h2>{df["is_fraud"].mean()*100:.2f}%</h2><p>Taux de Fraude</p></div>', unsafe_allow_html=True)
    st.markdown("<br>",unsafe_allow_html=True)
    col1,col2 = st.columns(2)
    with col1:
        fig = px.pie(values=[len(legit),len(fraud)], names=["Légitime","Fraude"],
                     color_discrete_sequence=["#16a34a","#dc2626"], title="Répartition", hole=0.4)
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        d = df.groupby("merchant_category")["is_fraud"].mean().reset_index()
        d.columns=["Catégorie","Taux"]; d=d.sort_values("Taux",ascending=True)
        fig = px.bar(d,x="Taux",y="Catégorie",orientation="h",color="Taux",color_continuous_scale="Reds",title="Fraude par catégorie marchand")
        st.plotly_chart(fig, use_container_width=True)
    col1,col2 = st.columns(2)
    with col1:
        d = df.groupby("hour")["is_fraud"].mean().reset_index()
        fig = px.line(d,x="hour",y="is_fraud",title="Fraude par heure",labels={"hour":"Heure","is_fraud":"Taux"},color_discrete_sequence=["#dc2626"])
        fig.update_traces(fill="tozeroy",fillcolor="rgba(220,38,38,0.1)")
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        d = df.groupby("country")["is_fraud"].agg(["sum","mean"]).reset_index()
        d.columns=["Pays","Fraudes","Taux"]; d=d.sort_values("Fraudes",ascending=False).head(10)
        fig = px.bar(d,x="Pays",y="Fraudes",color="Taux",color_continuous_scale="Reds",title="Top 10 pays — Fraudes")
        st.plotly_chart(fig, use_container_width=True)
    col1,col2 = st.columns(2)
    with col1:
        fig = px.histogram(df[df["amount"]<1000],x="amount",color="is_fraud",barmode="overlay",
                           color_discrete_map={0:"#16a34a",1:"#dc2626"},title="Distribution montants (<1000$)")
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        d = df.groupby("channel")["is_fraud"].agg(["sum","count","mean"]).reset_index()
        d.columns=["Canal","Fraudes","Total","Taux"]
        fig = px.bar(d,x="Canal",y="Fraudes",color="Taux",color_continuous_scale="Reds",title="Fraudes web vs app",text="Fraudes")
        st.plotly_chart(fig, use_container_width=True)

# ── PAGE 2 ─────────────────────────────────────────────────────────────────────
elif page == "🤖 Modèles ML":
    st.title("🤖 Évaluation des Modèles")
    if not models_ready:
        st.error("⚠️ Modèles non trouvés. Lance d'abord :")
        st.code("python train.py", language="bash"); st.stop()
    st.info(f"Entraîné sur **{metrics['train_size']:,}** transactions | Testé sur **{metrics['test_size']:,}**")
    st.markdown("---")
    model_choice = st.selectbox("Modèle", ["Random Forest","Logistic Regression"])
    key = "random_forest" if model_choice=="Random Forest" else "logistic_regression"
    m = metrics[key]
    col1,col2,col3,col4 = st.columns(4)
    col1.metric("AUC-ROC",f"{m['auc']:.4f}")
    col2.metric("Précision (fraude)",f"{m['precision']:.4f}")
    col3.metric("Recall (fraude)",f"{m['recall']:.4f}")
    col4.metric("F1-Score (fraude)",f"{m['f1']:.4f}")
    col1,col2 = st.columns(2)
    with col1:
        cm = np.array(m["confusion_matrix"])
        fig = px.imshow(cm,text_auto=True,color_continuous_scale="Blues",
                        labels=dict(x="Prédit",y="Réel"),x=["Légitime","Fraude"],y=["Légitime","Fraude"],
                        title=f"Matrice de Confusion — {model_choice}")
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        prob_col = "rf_prob" if key=="random_forest" else "lr_prob"
        fpr,tpr,_ = roc_curve(test_results["y_true"], test_results[prob_col])
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=fpr,y=tpr,name=f"{model_choice} (AUC={m['auc']:.4f})",line=dict(color="#dc2626",width=2)))
        fig.add_trace(go.Scatter(x=[0,1],y=[0,1],name="Aléatoire",line=dict(color="gray",dash="dash")))
        fig.update_layout(title="Courbe ROC",xaxis_title="Taux Faux Positifs",yaxis_title="Taux Vrais Positifs")
        st.plotly_chart(fig, use_container_width=True)
    if key=="random_forest":
        st.subheader("📌 Importance des features")
        imp = pd.DataFrame({"Feature":list(m["feature_importances"].keys()),
                            "Importance":list(m["feature_importances"].values())}).sort_values("Importance",ascending=True)
        fig = px.bar(imp,x="Importance",y="Feature",orientation="h",color="Importance",
                     color_continuous_scale="Blues",title="Importance des variables")
        st.plotly_chart(fig, use_container_width=True)
    st.subheader("📊 Courbe Précision-Rappel")
    prob_col = "rf_prob" if key=="random_forest" else "lr_prob"
    precision,recall,_ = precision_recall_curve(test_results["y_true"], test_results[prob_col])
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=recall,y=precision,fill="tozeroy",fillcolor="rgba(220,38,38,0.1)",
                              line=dict(color="#dc2626"),name="Précision-Rappel"))
    fig.update_layout(xaxis_title="Recall",yaxis_title="Précision",title="Courbe Précision-Rappel")
    st.plotly_chart(fig, use_container_width=True)

# ── PAGE 3 ─────────────────────────────────────────────────────────────────────
elif page == "🔮 Prédiction":
    st.title("🔮 Prédiction en Temps Réel")
    if not models_ready:
        st.error("⚠️ Modèles non trouvés. Lance d'abord :")
        st.code("python train.py", language="bash"); st.stop()
    st.info("Remplis les caractéristiques d'une transaction pour obtenir un score de risque.")
    col1,col2 = st.columns(2)
    with col1:
        st.subheader("📋 Informations utilisateur")
        account_age   = st.slider("Ancienneté du compte (jours)", 0, 3000, 365)
        total_tx      = st.slider("Nombre total de transactions", 1, 500, 50)
        avg_amount    = st.number_input("Montant moyen habituel ($)", 0.0, 5000.0, 100.0)
        amount        = st.number_input("Montant de cette transaction ($)", 1.0, 20000.0, 150.0)
        shipping_dist = st.number_input("Distance de livraison (km)", 0.0, 10000.0, 200.0)
        hour          = st.slider("Heure de la transaction", 0, 23, 14)
    with col2:
        st.subheader("🔐 Sécurité & Contexte")
        channel      = st.selectbox("Canal", ["web","app"])
        merchant_cat = st.selectbox("Catégorie marchand", ["electronics","travel","fashion","grocery","gaming"])
        country      = st.selectbox("Pays", sorted(df["country"].unique().tolist()))
        bin_country  = st.selectbox("Pays de la carte BIN", sorted(df["bin_country"].unique().tolist()))
        promo_used   = st.selectbox("Promo utilisée", [0,1])
        avs_match    = st.selectbox("AVS Match", [0,1])
        cvv_result   = st.selectbox("CVV Result", [0,1])
        three_ds     = st.selectbox("3DS Flag", [0,1])
    if st.button("🔍 Analyser la transaction", type="primary"):
        def safe_encode(enc, val):
            return enc.transform([val])[0] if val in enc.classes_ else 0
        inp = pd.DataFrame([[
            account_age, total_tx, avg_amount, amount,
            promo_used, avs_match, cvv_result, three_ds, shipping_dist, hour,
            safe_encode(encoders["channel"], channel),
            safe_encode(encoders["merchant_category"], merchant_cat),
            safe_encode(encoders["country"], country),
            safe_encode(encoders["bin_country"], bin_country),
        ]], columns=FEATURES)
        rf_prob  = rf.predict_proba(inp)[0][1]
        lr_prob  = lr.predict_proba(inp)[0][1]
        avg_prob = (rf_prob + lr_prob) / 2
        st.markdown("---")
        st.subheader("📈 Résultat")
        col1,col2,col3 = st.columns(3)
        col1.metric("Random Forest",f"{rf_prob*100:.1f}%")
        col2.metric("Logistic Regression",f"{lr_prob*100:.1f}%")
        col3.metric("Score combiné",f"{avg_prob*100:.1f}%")
        fig = go.Figure(go.Indicator(
            mode="gauge+number", value=avg_prob*100,
            title={"text":"Score de risque fraude (%)"},
            gauge={"axis":{"range":[0,100]},
                   "bar":{"color":"#dc2626" if avg_prob>0.5 else "#16a34a"},
                   "steps":[{"range":[0,30],"color":"#dcfce7"},{"range":[30,60],"color":"#fef9c3"},{"range":[60,100],"color":"#fee2e2"}],
                   "threshold":{"line":{"color":"black","width":4},"thickness":0.75,"value":50}}))
        st.plotly_chart(fig, use_container_width=True)
        if avg_prob > 0.5:   st.error(f"🚨 **TRANSACTION SUSPECTE** — Score : {avg_prob*100:.1f}%")
        elif avg_prob > 0.3: st.warning(f"⚠️ **À SURVEILLER** — Score : {avg_prob*100:.1f}%")
        else:                st.success(f"✅ **TRANSACTION LÉGITIME** — Score : {avg_prob*100:.1f}%")
