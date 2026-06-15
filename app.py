import streamlit as st
import numpy as np
import pandas as pd
from sklearn.neural_network import MLPClassifier
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, mean_absolute_error
import plotly.graph_objects as go
import datetime

# ==========================================
# 1. DATASET GENERATOR (UPDATED & BALANCED)
# ==========================================
def generate_synthetic_data(n_samples=1000):
    """
    Menghasilkan dataset sintetis yang seimbang antara kelas Sehat dan Kurang Sehat
    agar Neural Network lebih sensitif dan akurat dalam mendeteksi kondisi Sehat.
    """
    np.random.seed(42)
    n_half = n_samples // 2
    
    # 1. Kelompok data dengan kebiasaan ideal (Pasti Sehat)
    jam_game_s = np.random.uniform(0, 6, n_half)
    jam_tidur_s = np.random.uniform(7.5, 10, n_half)
    minum_air_s = np.random.uniform(2.2, 4.5, n_half)
    olahraga_s = np.random.uniform(40, 90, n_half)
    
    # 2. Kelompok data dengan kebiasaan acak (Campuran/Kurang Sehat)
    jam_game_k = np.random.uniform(4, 16, n_half)
    jam_tidur_k = np.random.uniform(4, 11, n_half)
    minum_air_k = np.random.uniform(0.5, 4.0, n_half)
    olahraga_k = np.random.uniform(0, 100, n_half)
    
    # Gabungkan kedua kelompok
    jam_game = np.concatenate([jam_game_s, jam_game_k])
    jam_tidur = np.concatenate([jam_tidur_s, jam_tidur_k])
    minum_air = np.concatenate([minum_air_s, minum_air_k])
    olahraga = np.concatenate([olahraga_s, olahraga_k])
    
    # LOGIKA BARU: Memberikan batasan yang lebih aman (Safety Margin)
    # Kita set batas air di 1.8L agar input 2.0L milik user berada aman di dalam zona SEHAT
    sehat = (jam_tidur >= 6.5) & (minum_air >= 1.8) & (olahraga >= 25) & (jam_game <= 8.5)
    y_class = sehat.astype(int)
    
    # Target Kalori
    base_calories = 1800 + (olahraga * 5) - (jam_game * 20) + (jam_tidur * 30) - (np.maximum(0, 8 - minum_air * 2) * 50)
    y_cal = np.clip(base_calories, 1200, 4000)
    
    X = np.column_stack((jam_game, jam_tidur, minum_air, olahraga))
    return X, y_class, y_cal

# ==========================================
# 2. RBF NETWORK FROM SCRATCH
# ==========================================
class RBFNetwork:
    def __init__(self, n_centers=50):
        self.n_centers = n_centers
        self.centers = None
        self.gamma = None
        self.output_weights = LinearRegression()

    def fit(self, X, y):
        kmeans = KMeans(n_clusters=self.n_centers, random_state=42, n_init=10)
        kmeans.fit(X)
        self.centers = kmeans.cluster_centers_

        dists = np.linalg.norm(self.centers[:, np.newaxis] - self.centers, axis=2)
        avg_dist = np.sum(dists) / (self.n_centers**2 - self.n_centers + 1e-8) 
        self.gamma = 1.0 / (2 * (avg_dist**2) + 1e-8)

        Phi = self._calculate_rbf(X)
        self.output_weights.fit(Phi, y)

    def _calculate_rbf(self, X):
        Phi = np.zeros((X.shape[0], self.n_centers))
        for i, c in enumerate(self.centers):
            sq_dists = np.sum((X - c)**2, axis=1)
            Phi[:, i] = np.exp(-self.gamma * sq_dists)
        return Phi

    def predict(self, X):
        Phi = self._calculate_rbf(X)
        return self.output_weights.predict(Phi)

# ==========================================
# 3. TRAINING & CACHING MODEL
# ==========================================
@st.cache_resource
def train_models():
    X, y_class, y_cal = generate_synthetic_data(1000)
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    X_train, X_test, yc_train, yc_test, yr_train, yr_test = train_test_split(
        X_scaled, y_class, y_cal, test_size=0.2, random_state=42
    )
    
    mlp_model = MLPClassifier(
        hidden_layer_sizes=(64, 32, 16),
        activation='relu',
        solver='adam',
        learning_rate_init=0.001,
        max_iter=500,
        random_state=42,
        early_stopping=True
    )
    mlp_model.fit(X_train, yc_train)
    mlp_acc = accuracy_score(yc_test, mlp_model.predict(X_test))
    
    rbf_model = RBFNetwork(n_centers=50)
    rbf_model.fit(X_train, yr_train)
    rbf_mae = mean_absolute_error(yr_test, rbf_model.predict(X_test))
    
    return mlp_model, rbf_model, scaler, mlp_acc, rbf_mae

# ==========================================
# 4. UTILITY & VISUALIZATION FUNCTIONS
# ==========================================
def create_gauge(value, title, max_val, color_stops, unit=""):
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value,
        title={'text': title, 'font': {'size': 14, 'color': 'white'}},
        number={'suffix': unit, 'font': {'size': 20, 'color': 'white'}},
        gauge={
            'axis': {'range': [None, max_val], 'tickwidth': 1, 'tickcolor': "white"},
            'bar': {'color': "rgba(255,255,255,0.3)"},
            'bgcolor': "black",
            'borderwidth': 2,
            'bordercolor': "gray",
            'steps': color_stops
        }
    ))
    fig.update_layout(height=180, margin=dict(l=20, r=20, t=40, b=20), paper_bgcolor="rgba(0,0,0,0)", font={'color': "white"})
    return fig

def create_radar_chart(user_data):
    categories = ['Jam Game (inv)', 'Jam Tidur', 'Minum Air (x3)', 'Olahraga (min/10)']
    user_values = [
        max(0, 12 - user_data[0]), 
        user_data[1],              
        user_data[2] * 3,          
        user_data[3] / 10          
    ]
    ideal_values = [12-4, 8, 2.5*3, 60/10] 
    
    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(
        r=user_values + [user_values[0]],
        theta=categories + [categories[0]],
        fill='toself',
        name='Kondisi Kamu',
        line_color='#00D4FF'
    ))
    fig.add_trace(go.Scatterpolar(
        r=ideal_values + [ideal_values[0]],
        theta=categories + [categories[0]],
        fill='toself',
        name='Gamer Ideal',
        line_color='#00C48C'
    ))
    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 12])),
        showlegend=True,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color='white'),
        height=350, margin=dict(l=40, r=40, t=40, b=40)
    )
    return fig

# ==========================================
# 5. STREAMLIT APP & UI
# ==========================================
st.set_page_config(page_title="Gamer Health Assistant", page_icon="🎮", layout="wide")

st.markdown("""
    <style>
    .stApp { background-color: #0f0f1a; color: #ffffff; }
    h1, h2, h3 { color: #00D4FF; font-family: 'Courier New', Courier, monospace; }
    .card-sehat { background-color: rgba(0, 196, 140, 0.1); border: 2px solid #00C48C; border-radius: 10px; padding: 15px; margin-bottom: 15px; }
    .card-kurang { background-color: rgba(255, 107, 107, 0.1); border: 2px solid #FF6B6B; border-radius: 10px; padding: 15px; margin-bottom: 15px; }
    .card-kalori { background-color: rgba(123, 47, 190, 0.1); border: 2px solid #7B2FBE; border-radius: 10px; padding: 15px; margin-bottom: 15px; }
    .metric-text { font-size: 24px; font-weight: bold; margin: 0; padding: 0; }
    .sub-text { font-size: 14px; color: #aaaaaa; }
    div[data-testid="stMetricValue"] { color: #00D4FF !important; }
    </style>
""", unsafe_allow_html=True)

if 'history' not in st.session_state:
    st.session_state.history = []

with st.spinner("Initializing AI Models..."):
    mlp_model, rbf_model, scaler, mlp_acc, rbf_mae = train_models()

# --- SIDEBAR ---
with st.sidebar:
    st.title("⚙️ Engine Info")
    st.markdown("### Neural Networks")
    st.markdown("**1. Backpropagation (MLP)**\n- *Task*: Klasifikasi Sehat/Kurang Sehat\n- *Layer*: 64 -> 32 -> 16\n- *Activation*: ReLU")
    st.markdown(f"🎯 **Akurasi**: {mlp_acc*100:.1f}%")
    
    st.markdown("**2. RBF Network**\n- *Task*: Estimasi Kalori\n- *Kernel*: Gaussian\n- *Centers*: 50 (K-Means)")
    st.markdown(f"📉 **MAE**: {rbf_mae:.1f} kkal")
    
    if st.button("🔄 Regenerate Models"):
        st.cache_resource.clear()
        st.rerun()

# --- HEADER ---
st.markdown("<h1>🎮 Gamer Health Assistant</h1>", unsafe_allow_html=True)
st.markdown("### Pantau kesehatanmu, raih game-mu!")
st.write("---")

# --- MAIN LAYOUT ---
col_left, col_right = st.columns([4, 6])

with col_left:
    st.subheader("🎛️ Input Panel")
    
    jam_game = st.slider("Jam Bermain Game (jam/hari)", 0.0, 16.0, 4.0, 0.5)
    jam_tidur = st.slider("Jam Tidur (jam/hari)", 0.0, 12.0, 7.0, 0.5)
    minum_air = st.slider("Minum Air (liter/hari)", 0.0, 5.0, 2.0, 0.1)
    olahraga = st.slider("Aktivitas Olahraga (menit/hari)", 0, 120, 30, 5)
    
    st.markdown("#### Real-time Gauge")
    g_col1, g_col2 = st.columns(2)
    with g_col1:
        st.plotly_chart(create_gauge(
            jam_tidur, "Tidur", 12,
            [{'range': [0, 5], 'color': "#FF6B6B"}, {'range': [5, 7], 'color': "#FFA500"}, {'range': [7, 12], 'color': "#00C48C"}], "j"
        ), use_container_width=True)
    with g_col2:
        st.plotly_chart(create_gauge(
            minum_air, "Air", 5,
            [{'range': [0, 1], 'color': "#FF6B6B"}, {'range': [1, 2], 'color': "#FFA500"}, {'range': [2, 5], 'color': "#00C48C"}], "L"
        ), use_container_width=True)

with col_right:
    st.subheader("📊 Output Panel")
    
    user_input = np.array([[jam_game, jam_tidur, minum_air, olahraga]])
    user_input_scaled = scaler.transform(user_input)
    
    # MLP Predict
    kondisi_pred = mlp_model.predict(user_input_scaled)[0]
    kondisi_proba = mlp_model.predict_proba(user_input_scaled)[0]
    prob_kurang = kondisi_proba[0] * 100
    prob_sehat = kondisi_proba[1] * 100
    
    # RBF Predict
    kalori_pred = rbf_model.predict(user_input_scaled)[0]
    
    # Health Score
    health_score = (
        min(jam_tidur / 8.0, 1) * 0.30 +
        min(minum_air / 2.5, 1) * 0.25 +
        min(olahraga / 60.0, 1) * 0.25 +
        max(0, (8 - jam_game) / 8.0) * 0.20
    ) * 100
    
    st.metric(label="Overall Health Score", value=f"{health_score:.1f} / 100")
    st.progress(int(health_score))
    
    # Card 1: Status
    is_sehat = (kondisi_pred == 1)
    card_class = "card-sehat" if is_sehat else "card-kurang"
    status_text = "██ SEHAT ██" if is_sehat else "⚠️ KURANG SEHAT"
    color_text = "#00C48C" if is_sehat else "#FF6B6B"
    
    st.markdown(f"""
    <div class="{card_class}">
        <h4>🏥 Kondisi Tubuh</h4>
        <p class="metric-text" style="color: {color_text};">{status_text}</p>
        <p class="sub-text">Confidence: <b>{max(prob_sehat, prob_kurang):.1f}%</b></p>
    </div>
    """, unsafe_allow_html=True)
    st.markdown(f"<small>Sehat: {prob_sehat:.1f}% | Kurang: {prob_kurang:.1f}%</small>", unsafe_allow_html=True)
    st.progress(int(prob_sehat))
    
    # Card 2: Kalori
    istirahat_cal = 1800 + (jam_tidur * 30)
    olah_cal = olahraga * 5
    game_pen = jam_game * 20
    hidrasi_pen = max(0, 8 - minum_air * 2) * 50
    
    st.markdown(f"""
    <div class="card-kalori">
        <h4>🔥 Estimasi Kebutuhan Kalori</h4>
        <p class="metric-text" style="color: #00D4FF;">{kalori_pred:,.0f} kkal/hari</p>
        <hr style="border-color: #7B2FBE; opacity: 0.5;">
        <p class="sub-text" style="margin:0;">🛌 Istirahat & Basal: +{istirahat_cal:.0f} kkal</p>
        <p class="sub-text" style="margin:0;">💪 Olahraga: +{olah_cal:.0f} kkal</p>
        <p class="sub-text" style="margin:0;">🎮 Gaming penalty (sedentary): -{game_pen:.0f} kkal</p>
        <p class="sub-text" style="margin:0;">💧 Dehidrasi penalty: -{hidrasi_pen:.0f} kkal</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Card 3: Rekomendasi
    st.markdown("#### 💡 Rekomendasi:")
    rekomendasi = []
    if jam_tidur < 7: rekomendasi.append(f"• Kurang tidur! Tambah jam tidurmu {7-jam_tidur:.1f} jam lagi.")
    else: rekomendasi.append("• Kamu sudah tidur cukup, pertahankan!")
    
    if minum_air < 2.0: rekomendasi.append(f"• Hidrasi kurang. Minum {2.0-minum_air:.1f}L air lagi hari ini.")
    else: rekomendasi.append("• Hidrasi optimal, ginjalmu berterima kasih.")
    
    if jam_game > 8: rekomendasi.append(f"• Terlalu lama di depan layar. Coba kurangi {jam_game-8:.1f} jam.")
    
    if olahraga < 30: rekomendasi.append("• Kurang gerak. Sempatkan jalan santai atau peregangan 30 menit.")
    else: rekomendasi.append("• Aktivitas fisikmu sangat baik untuk mengimbangi sesi gaming.")
    
    for r in rekomendasi:
        st.markdown(r)

# --- COMPARISON & HISTORY ---
st.write("---")
col_bot1, col_bot2 = st.columns(2)

with col_bot1:
    with st.expander("Lihat Kondisi Ideal vs Kondisi Saya"):
        st.plotly_chart(create_radar_chart([jam_game, jam_tidur, minum_air, olahraga]), use_container_width=True)

with col_bot2:
    with st.expander("Riwayat Sesi Saat Ini"):
        now = datetime.datetime.now().strftime("%H:%M:%S")
        status_str = "Sehat" if is_sehat else "Kurang Sehat"
        new_entry = {"Waktu": now, "Game (j)": jam_game, "Tidur (j)": jam_tidur, "Air (L)": minum_air, "Olahraga (m)": olahraga, "Status": status_str, "Kalori": int(kalori_pred)}
        
        if len(st.session_state.history) == 0 or st.session_state.history[-1]["Status"] != status_str or st.session_state.history[-1]["Kalori"] != int(kalori_pred):
            st.session_state.history.append(new_entry)
            if len(st.session_state.history) > 5:
                st.session_state.history.pop(0)
                
        df_hist = pd.DataFrame(st.session_state.history)
        st.dataframe(df_hist.iloc[::-1], use_container_width=True)