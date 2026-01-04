import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn import tree

from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import NearMiss

# =========================
# KONFIGURASI HALAMAN
# =========================
st.set_page_config(page_title="Prediksi Churn Spotify", layout="centered")

st.markdown("""
<style>
.main-title {
    font-size:2.5rem;
    font-weight:bold;
    color:#1DB954;
    text-align:center;
    margin-bottom:0.5em;
}
.subtitle {
    color:#555;
    text-align:center;
    margin-bottom:1.5em;
}
.stButton>button {
    background-color: #1DB954;
    color: white;
    font-weight: bold;
    border-radius: 8px;
    border: none;
    padding: 0.5em 2em;
}
.stButton>button:hover {
    background-color: #14833b;
}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-title"> Prediksi Churn Pengguna Spotify</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Analisis perilaku pengguna dan prediksi churn dengan Machine Learning</div>', unsafe_allow_html=True)

# =========================
# LOAD DATA
# =========================
@st.cache_data
def load_data():
    return pd.read_csv("spotify_churn_dataset.csv")

data = load_data()

# Mapping kolom dataset ke fitur yang diinginkan
# 1. Tipe_Subskripsi (dari subscription_type)
subs_map = {'Free': 0, 'Student': 1, 'Family': 1, 'Premium': 1}
data['Tipe_Subskripsi'] = data['subscription_type'].map(subs_map)

# 2. Waktu_Dengar (dari listening_time)
data['Waktu_Dengar'] = data['listening_time']

# 3. Lagu_per_Hari (dari songs_played_per_day)
data['Lagu_per_Hari'] = data['songs_played_per_day']

# 4. Tingkat_Skip (dari skip_rate)
data['Tingkat_Skip'] = data['skip_rate']

# 5. Tipe_Perangkat (dari device_type)
device_map = {'Desktop': 0, 'Mobile': 1, 'Web': 2}
data['Tipe_Perangkat'] = data['device_type'].map(device_map)

# 6. Iklan_per_Minggu (dari ads_listened_per_week)
data['Iklan_per_Minggu'] = data['ads_listened_per_week']

# 7. Dengar_Offline (dari offline_listening)
data['Dengar_Offline'] = data['offline_listening']

# 8. Status_Churn (dari is_churned)
data['Status_Churn'] = data['is_churned']

# =========================
# FEATURE ENGINEERING
# =========================
# 1. Engagement Score - skor gabungan dari berbagai aktivitas
from sklearn.preprocessing import MinMaxScaler
temp_scaler = MinMaxScaler()
listening_norm = temp_scaler.fit_transform(data[['listening_time']]).flatten()
songs_norm = temp_scaler.fit_transform(data[['songs_played_per_day']]).flatten()

data['Engagement_Score'] = (
    0.30 * listening_norm +
    0.25 * songs_norm +
    0.20 * (1 - data['skip_rate']) +
    0.15 * data['offline_listening'] +
    0.10 * data['Tipe_Subskripsi']
)

# 2. Konsistensi - proxy untuk seberapa rutin pengguna menggunakan Spotify
data['Konsistensi'] = (
    data['Tipe_Subskripsi'] * 0.4 +
    data['offline_listening'] * 0.3 +
    (1 - data['skip_rate']) * 0.3
).clip(0, 1)

# 3. Tren Penggunaan - simulasi apakah engagement naik/turun
data['Tren_Penggunaan'] = (
    data['Engagement_Score'] - 0.5
).clip(-1, 1)

# 4. Beban Iklan - untuk user free, seberapa banyak iklan relatif terhadap usage
data['Beban_Iklan'] = np.where(
    data['Tipe_Subskripsi'] == 0,
    data['ads_listened_per_week'] / (data['listening_time'] + 1),
    0
)

# 5. Utilisasi Premium - seberapa banyak fitur premium dipakai (untuk user berbayar)
data['Utilisasi_Premium'] = np.where(
    data['Tipe_Subskripsi'] == 1,
    data['offline_listening'] * 0.5 + (1 - data['skip_rate']) * 0.5,
    0
)

# Ambil hanya kolom yang dibutuhkan (termasuk fitur baru)
data = data[[
    'Tipe_Subskripsi',
    'Waktu_Dengar',
    'Lagu_per_Hari',
    'Tingkat_Skip',
    'Tipe_Perangkat',
    'Iklan_per_Minggu',
    'Dengar_Offline',
    'Engagement_Score',
    'Konsistensi',
    'Tren_Penggunaan',
    'Beban_Iklan',
    'Utilisasi_Premium',
    'Status_Churn'
]]

# =========================
# SIDEBAR
# =========================
with st.sidebar:
    st.image("https://storage.googleapis.com/pr-newsroom-wp/1/2018/11/Spotify_Logo_CMYK_Green.png", width=180)
    st.markdown("<h2 style='color:#1DB954;text-align:center;margin-bottom:0.2em;'>Spotify Churn</h2>", unsafe_allow_html=True)
    st.markdown("<div style='text-align:center;color:#888;font-size:0.95em;margin-bottom:1em;'>Prediksi & Analisis Pengguna</div>", unsafe_allow_html=True)
    menu = st.radio(
        "Menu",
        ["EDA Dataset",
        "Prediksi Churn",
        "Evaluasi Model",
        "Statistik Lain",
        "SMOTE vs NearMiss",
        "Decision Tree",
        "Random Forest",
        "Tentang"]
    )
    st.markdown("---")
    st.markdown("<div style='font-size:0.9em;color:#555;'>\n<b>NABIEL SYAROF AZZAKY dan ACHMAD VARIS ABDUSSALAM</b><br>UNIVERESITAS ARY GINANJAR<br>2025</div>", unsafe_allow_html=True)

# =========================
# PREPROCESSING
# =========================
X = data.drop(columns=['Status_Churn'])
y = data['Status_Churn']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = MinMaxScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc = scaler.transform(X_test)

# =========================
# TRAIN MODEL
# =========================
rf = RandomForestClassifier(n_estimators=50, random_state=42)
rf.fit(X_train_sc, y_train)
y_pred = rf.predict(X_test_sc)

# =========================
# MENU 1: EDA
# =========================
if menu == "EDA Dataset":
    st.header("Exploratory Data Analysis (EDA)")

    st.subheader("Tampilan Data")
    st.dataframe(data.head())

    st.subheader("Distribusi Status Churn")
    fig, ax = plt.subplots()
    data['Status_Churn'].value_counts().plot(
        kind='pie',
        autopct='%1.1f%%',
        labels=['Tidak Churn', 'Churn'],
        colors=['lightgreen', 'salmon'],
        ax=ax
    )
    ax.set_ylabel("")
    st.pyplot(fig)

    st.subheader("Korelasi Antar Fitur")
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(data.corr(), annot=True, cmap='coolwarm', ax=ax)
    st.pyplot(fig)

# =========================
# MENU 2: PREDIKSI CHURN
# =========================
elif menu == "Prediksi Churn":
    st.header("Prediksi Churn Pengguna")
    st.markdown("Masukkan data pengguna untuk menganalisis risiko berhenti berlangganan.")
    
    # ====== SECTION 1: INFORMASI LANGGANAN ======
    st.subheader("Informasi Langganan")
    col1, col2 = st.columns(2)
    
    with col1:
        Tipe_Subskripsi = st.selectbox(
            "Tipe Subskripsi",
            options=[0, 1],
            format_func=lambda x: "Gratis (Free)" if x == 0 else "Berbayar (Premium/Family/Student)",
            help="Pengguna berbayar cenderung lebih loyal"
        )
    
    with col2:
        Dengar_Offline = st.selectbox(
            "Menggunakan Fitur Offline?",
            options=[0, 1],
            format_func=lambda x: "Tidak" if x == 0 else "Ya",
            help="Penggunaan offline menunjukkan engagement tinggi"
        )
    
    # ====== LAMA BERLANGGANAN (KHUSUS USER BERBAYAR) ======
    if Tipe_Subskripsi == 1:  # Jika user berbayar
        st.subheader("Durasi Langganan")
        col1, col2 = st.columns(2)
        
        with col1:
            Lama_Berlangganan = st.slider(
                "Lama Berlangganan (bulan)",
                min_value=1,
                max_value=60,
                value=6,
                step=1,
                help="Berapa lama user sudah berlangganan premium (dalam bulan)"
            )
        
        with col2:
            # Tampilkan tingkat loyalitas berdasarkan lama berlangganan
            st.markdown("**Tingkat Loyalitas:**")
            if Lama_Berlangganan <= 3:
                st.warning("🆕 **Pelanggan Baru** (1-3 bulan)")
                tingkat_loyalitas = "Baru"
                loyalitas_score = 0.25
            elif Lama_Berlangganan <= 12:
                st.info("👤 **Pelanggan Reguler** (4-12 bulan)")
                tingkat_loyalitas = "Reguler"
                loyalitas_score = 0.5
            elif Lama_Berlangganan <= 24:
                st.success("⭐ **Pelanggan Setia** (1-2 tahun)")
                tingkat_loyalitas = "Setia"
                loyalitas_score = 0.75
            else:
                st.success("🏆 **Pelanggan Sangat Setia** (>2 tahun)")
                tingkat_loyalitas = "Sangat Setia"
                loyalitas_score = 1.0
            
            # Progress bar untuk visualisasi loyalitas
            st.progress(loyalitas_score)
    else:
        Lama_Berlangganan = 0
        tingkat_loyalitas = "N/A"
        loyalitas_score = 0
    
    # ====== SECTION 2: POLA PENGGUNAAN ======
    st.subheader("Pola Penggunaan")
    
    # Kolom berbeda tergantung tipe subskripsi
    if Tipe_Subskripsi == 0:  # Gratis - tampilkan input iklan
        col1, col2, col3 = st.columns(3)
        
        with col1:
            Waktu_Dengar = st.slider(
                "Waktu Dengar (menit/minggu)",
                min_value=0,
                max_value=2000,
                value=500,
                step=50,
                help="Rata-rata waktu mendengarkan per minggu"
            )
        
        with col2:
            Lagu_per_Hari = st.slider(
                "Lagu per Hari",
                min_value=0,
                max_value=100,
                value=20,
                step=1,
                help="Jumlah lagu yang diputar per hari"
            )
        
        with col3:
            Iklan_per_Minggu = st.slider(
                "Iklan per Minggu",
                min_value=0,
                max_value=100,
                value=20,
                step=1,
                help="Jumlah iklan yang didengarkan (khusus pengguna gratis)"
            )
    else:  # Berbayar - tidak ada input iklan
        col1, col2 = st.columns(2)
        
        with col1:
            Waktu_Dengar = st.slider(
                "Waktu Dengar (menit/minggu)",
                min_value=0,
                max_value=2000,
                value=500,
                step=50,
                help="Rata-rata waktu mendengarkan per minggu"
            )
        
        with col2:
            Lagu_per_Hari = st.slider(
                "Lagu per Hari",
                min_value=0,
                max_value=100,
                value=20,
                step=1,
                help="Jumlah lagu yang diputar per hari"
            )
        
        Iklan_per_Minggu = 0  # Set 0 untuk pengguna berbayar
        
        # Tampilkan info durasi langganan di bagian ini juga
        st.markdown(f"📅 **Durasi Langganan:** {Lama_Berlangganan} bulan ({tingkat_loyalitas})")
        st.caption("Semakin lama berlangganan, semakin kecil risiko churn")
    
    # ====== SECTION 3: METRIK ENGAGEMENT ======
    st.subheader("Metrik Engagement")
    col1, col2 = st.columns(2)
    
    with col1:
        Tingkat_Skip = st.slider(
            "Tingkat Skip Lagu",
            min_value=0.0,
            max_value=1.0,
            value=0.3,
            step=0.05,
            help="Persentase lagu yang di-skip (0 = tidak pernah skip, 1 = selalu skip)"
        )
        # Visual indicator untuk skip rate
        if Tingkat_Skip < 0.3:
            st.success("Skip rate rendah - Pengguna menikmati lagu-lagunya")
        elif Tingkat_Skip < 0.6:
            st.warning("Skip rate sedang - Perlu perhatian")
        else:
            st.error("Skip rate tinggi - Pengguna sering melewati lagu")
    
    with col2:
        Tipe_Perangkat = st.selectbox(
            "Perangkat Utama",
            options=[0, 1, 2],
            format_func=lambda x: ["Desktop", "Mobile", "Web Browser"][x],
            help="Perangkat yang paling sering digunakan"
        )
    
    # ====== SECTION 4: ANALISIS POLA ======
    st.subheader("Analisis Pola")
    
    if Tipe_Subskripsi == 0:  # User FREE
        col1, col2 = st.columns(2)
        
        with col1:
            Tren_Penggunaan_Input = st.selectbox(
                "Tren Penggunaan",
                options=["Meningkat", "Stabil", "Menurun"],
                index=1,
                help="Tren aktivitas pengguna dalam beberapa waktu terakhir"
            )
        
        with col2:
            Konsistensi_Input = st.selectbox(
                "Konsistensi Penggunaan",
                options=["Rendah", "Sedang", "Tinggi"],
                index=1,
                help="Seberapa konsisten pengguna menggunakan aplikasi"
            )
        
        # Set default untuk fitur subscribe
        Utilisasi_Premium_Input = "Sedang"
        
    else:  # User SUBSCRIBE
        col1, col2 = st.columns(2)
        
        with col1:
            Tren_Penggunaan_Input = st.selectbox(
                "Tren Penggunaan",
                options=["Meningkat", "Stabil", "Menurun"],
                index=1,
                help="Tren aktivitas pengguna dalam beberapa waktu terakhir"
            )
        
        with col2:
            Utilisasi_Premium_Input = st.selectbox(
                "Utilisasi Fitur Premium",
                options=["Rendah", "Sedang", "Tinggi"],
                index=1,
                help="Seberapa sering pengguna menggunakan fitur premium"
            )
        
        # Set default untuk fitur free
        Konsistensi_Input = "Sedang"
    
    # ====== SUBMIT BUTTON ======
    st.markdown("---")
    if st.button("Prediksi Risiko Churn", use_container_width=True, type="primary"):
        # Hitung fitur engineering untuk input
        # Engagement Score
        listening_norm_input = Waktu_Dengar / 2000  # Normalize berdasarkan max slider
        songs_norm_input = Lagu_per_Hari / 100
        engagement_score = (
            0.30 * listening_norm_input +
            0.25 * songs_norm_input +
            0.20 * (1 - Tingkat_Skip) +
            0.15 * Dengar_Offline +
            0.10 * Tipe_Subskripsi
        )
        
        # Konsistensi
        konsistensi = min(1.0, max(0.0,
            Tipe_Subskripsi * 0.4 +
            Dengar_Offline * 0.3 +
            (1 - Tingkat_Skip) * 0.3
        ))
        
        # Tren Penggunaan
        tren_penggunaan = min(1.0, max(-1.0, engagement_score - 0.5))
        
        # Beban Iklan
        beban_iklan = Iklan_per_Minggu / (Waktu_Dengar + 1) if Tipe_Subskripsi == 0 else 0
        
        # Utilisasi Premium
        utilisasi_premium = (Dengar_Offline * 0.5 + (1 - Tingkat_Skip) * 0.5) if Tipe_Subskripsi == 1 else 0
        
        input_data = pd.DataFrame({
            'Tipe_Subskripsi': [Tipe_Subskripsi],
            'Waktu_Dengar': [Waktu_Dengar],
            'Lagu_per_Hari': [Lagu_per_Hari],
            'Tingkat_Skip': [Tingkat_Skip],
            'Tipe_Perangkat': [Tipe_Perangkat],
            'Iklan_per_Minggu': [Iklan_per_Minggu],
            'Dengar_Offline': [Dengar_Offline],
            'Engagement_Score': [engagement_score],
            'Konsistensi': [konsistensi],
            'Tren_Penggunaan': [tren_penggunaan],
            'Beban_Iklan': [beban_iklan],
            'Utilisasi_Premium': [utilisasi_premium]
        })
        input_sc = scaler.transform(input_data)
        pred = rf.predict(input_sc)[0]
        prob = rf.predict_proba(input_sc)[0]
        
        # ====== HITUNG RISIKO CHURN BERDASARKAN AKTIVITAS (LOGIKA SEDERHANA) ======
        # Aktivitas TINGGI → User AKTIF → Churn RENDAH (akan bertahan)
        # Aktivitas RENDAH → User TIDAK AKTIF → Churn TINGGI (akan pergi)
        
        # Tentukan level aktivitas berdasarkan input
        # Waktu dengar: 0-500 rendah, 500-1000 sedang, >1000 tinggi
        # Lagu per hari: 0-15 rendah, 15-35 sedang, >35 tinggi
        # Skip rate: >0.5 buruk, 0.3-0.5 sedang, <0.3 bagus
        
        # Hitung skor aktivitas (skala 0-100)
        skor_waktu = min(100, (Waktu_Dengar / 1500) * 100)  # Max 1500 menit = 100%
        skor_lagu = min(100, (Lagu_per_Hari / 60) * 100)    # Max 60 lagu = 100%
        skor_skip = (1 - Tingkat_Skip) * 100                 # Skip 0 = 100%, Skip 1 = 0%
        
        # Konversi Tren Penggunaan ke skor
        tren_map = {"Meningkat": 100, "Stabil": 60, "Menurun": 20}
        skor_tren = tren_map.get(Tren_Penggunaan_Input, 60)
        
        if Tipe_Subskripsi == 0:  # User FREE
            # Untuk user free: toleransi iklan + konsistensi penting
            skor_iklan = min(100, (Iklan_per_Minggu / 60) * 100)
            
            # Konversi Konsistensi ke skor
            konsistensi_map = {"Tinggi": 100, "Sedang": 60, "Rendah": 20}
            skor_konsistensi = konsistensi_map.get(Konsistensi_Input, 60)
            
            # Bobot: Waktu 35%, Lagu 25%, Tren 15%, Konsistensi 15%, Iklan 5%, Skip 5%
            skor_aktivitas = (
                (skor_waktu * 0.35) + 
                (skor_lagu * 0.25) + 
                (skor_tren * 0.15) + 
                (skor_konsistensi * 0.15) + 
                (skor_iklan * 0.05) + 
                (skor_skip * 0.05)
            )
        else:  # User SUBSCRIBE
            # Untuk subscribe: lama berlangganan + utilisasi premium penting
            skor_lama = min(100, (Lama_Berlangganan / 36) * 100) if Lama_Berlangganan > 0 else 0
            skor_offline = Dengar_Offline * 100
            
            # Konversi Utilisasi Premium ke skor
            utilisasi_map = {"Tinggi": 100, "Sedang": 60, "Rendah": 20}
            skor_utilisasi = utilisasi_map.get(Utilisasi_Premium_Input, 60)
            
            # Bobot: Waktu 30%, Lagu 20%, Tren 15%, Utilisasi 15%, Lama 10%, Offline 5%, Skip 5%
            skor_aktivitas = (
                (skor_waktu * 0.30) + 
                (skor_lagu * 0.20) + 
                (skor_tren * 0.15) + 
                (skor_utilisasi * 0.15) + 
                (skor_lama * 0.10) + 
                (skor_offline * 0.05) + 
                (skor_skip * 0.05)
            )
        
        # Konversi ke persentase 0-1
        skor_aktivitas = skor_aktivitas / 100
        
        # RISIKO CHURN = KEBALIKAN DARI AKTIVITAS
        # Aktivitas tinggi (skor 0.8) → Churn rendah (0.2) → User akan BERTAHAN
        # Aktivitas rendah (skor 0.2) → Churn tinggi (0.8) → User akan PERGI
        risiko_churn = 1 - skor_aktivitas
        
        # Probabilitas akhir (untuk tampilan)
        adjusted_prob = [skor_aktivitas, risiko_churn]  # [bertahan, churn]
        
        # ====== TAMPILKAN HASIL ======
        st.markdown("---")
        st.subheader("Hasil Analisis Risiko Churn")
        
        # ====== CEK AKTIVITAS RENDAH - WARNING LANGSUNG ======
        # Jika aktivitas rendah, tampilkan peringatan SEBELUM hasil prediksi
        aktivitas_warning = False
        warning_messages = []
        
        if Waktu_Dengar < 200:
            aktivitas_warning = True
            warning_messages.append(f"📉 **Waktu Dengar SANGAT RENDAH:** {Waktu_Dengar} menit/minggu (di bawah 200)")
        elif Waktu_Dengar < 400:
            aktivitas_warning = True
            warning_messages.append(f"⚠️ **Waktu Dengar Rendah:** {Waktu_Dengar} menit/minggu (di bawah 400)")
        
        if Lagu_per_Hari < 5:
            aktivitas_warning = True
            warning_messages.append(f"📉 **Lagu per Hari SANGAT RENDAH:** {Lagu_per_Hari} lagu (di bawah 5)")
        elif Lagu_per_Hari < 15:
            aktivitas_warning = True
            warning_messages.append(f"⚠️ **Lagu per Hari Rendah:** {Lagu_per_Hari} lagu (di bawah 15)")
        
        if Tingkat_Skip > 0.6:
            aktivitas_warning = True
            warning_messages.append(f"📉 **Skip Rate TINGGI:** {Tingkat_Skip*100:.0f}% (di atas 60%)")
        elif Tingkat_Skip > 0.4:
            aktivitas_warning = True
            warning_messages.append(f"⚠️ **Skip Rate Cukup Tinggi:** {Tingkat_Skip*100:.0f}% (di atas 40%)")
        
        # Tampilkan warning jika ada aktivitas rendah
        if aktivitas_warning:
            # Bedakan pesan untuk user FREE vs BERBAYAR
            if Tipe_Subskripsi == 0:  # User FREE
                st.warning("""
                ### � PERHATIAN: User Free Tidak Aktif
                
                Pengguna ini jarang menggunakan Spotify. Karena mereka **user free**, 
                fokus utama bukan mencegah churn, tapi **meningkatkan engagement**!
                """)
                for msg in warning_messages:
                    st.info(msg)
                
                st.markdown("""
                ---
                ### 🎵 STRATEGI RE-ENGAGEMENT UNTUK USER FREE:
                
                **1. Personalisasi Rekomendasi Musik:**
                - Hadirkan playlist "Made For You" berdasarkan lagu yang sering diputar
                - Rekomendasi berdasarkan genre favorit mereka
                - "Discover Weekly" dengan lagu-lagu yang mungkin disukai
                
                **2. Notifikasi yang Menarik:**
                - "Artis favorit kamu baru saja rilis lagu baru!"
                - "Playlist berdasarkan mood kamu hari ini"
                - "Fans [artis] juga suka lagu-lagu ini..."
                
                **3. Fitur Discovery:**
                - Daily Mix berdasarkan riwayat dengar
                - "Karena kamu suka [lagu], coba dengarkan ini"
                - Highlight trending songs di genre yang sering didengar
                
                **4. Gamifikasi:**
                - Wrapped mini bulanan: "Bulan ini kamu belum dengar musik, yuk mulai lagi!"
                - Streak challenge: "Dengarkan musik 7 hari berturut-turut"
                - Badge collector untuk discovery lagu baru
                
                **5. Push Notification Cerdas:**
                - Kirim notifikasi di jam-jam biasa mereka aktif
                - Reminder: "Sudah lama tidak dengar musik, ini playlist untukmu"
                """)
                st.markdown("---")
            
            else:  # User BERBAYAR
                st.error("""
                ### 🚨 PERINGATAN SERIUS: Pelanggan Berbayar Tidak Aktif!
                
                Terdeteksi pola penggunaan yang **memerlukan perhatian khusus**.
                Pelanggan berbayar dengan aktivitas rendah berisiko tinggi untuk **CANCEL SUBSCRIPTION**!
                """)
                for msg in warning_messages:
                    st.warning(msg)
                
                st.markdown("""
                ---
                ### 🔴 TINDAKAN PENCEGAHAN CHURN:
                
                **1. Intervensi Langsung:**
                - Hubungi via email personal dengan subject menarik
                - Push notification: "Hei, kami kangen kamu!"
                - In-app message saat mereka buka aplikasi
                
                **2. Tawaran Retensi:**
                - Diskon perpanjangan langganan
                - Downgrade ke paket lebih murah daripada cancel
                - Pause subscription sementara
                
                **3. Cari Tahu Masalah:**
                - Survey singkat: "Apa yang bisa kami perbaiki?"
                - Cek apakah ada masalah teknis
                - Apakah mereka beralih ke kompetitor?
                
                **4. Value Reminder:**
                - Ingatkan fitur premium yang mereka bayar tapi tidak pakai
                - "Kamu punya akses offline, sudah coba download playlist?"
                - Highlight fitur yang tidak ada di versi gratis
                """)
                st.markdown("---")
        
        # ====== DETEKSI USER FREE YANG SANGAT AKTIF ======
        # Jika user FREE dengan aktivitas tinggi, tawarkan promo premium
        if Tipe_Subskripsi == 0:  # User Free
            user_free_aktif = False
            aktivitas_positif = []
            
            # Cek aktivitas tinggi untuk user free
            if Waktu_Dengar >= 800:
                user_free_aktif = True
                aktivitas_positif.append(f"✅ **Waktu Dengar Tinggi:** {Waktu_Dengar} menit/minggu")
            
            if Lagu_per_Hari >= 30:
                user_free_aktif = True
                aktivitas_positif.append(f"✅ **Lagu per Hari Tinggi:** {Lagu_per_Hari} lagu/hari")
            
            if Iklan_per_Minggu >= 30:
                user_free_aktif = True
                aktivitas_positif.append(f"✅ **Toleransi Iklan Tinggi:** {Iklan_per_Minggu} iklan/minggu (sangat loyal!)")
            
            if Tingkat_Skip <= 0.2:
                user_free_aktif = True
                aktivitas_positif.append(f"✅ **Skip Rate Rendah:** {Tingkat_Skip*100:.0f}% (menikmati musiknya)")
            
            # Jika memenuhi minimal 2 kriteria aktif
            if len(aktivitas_positif) >= 2:
                st.success("""
                ### 🌟 USER FREE POTENSIAL TERDETEKSI!
                
                Pengguna ini **sangat aktif** menggunakan Spotify meskipun masih versi gratis.
                Ini adalah kandidat ideal untuk **konversi ke Premium**!
                """)
                
                for msg in aktivitas_positif:
                    st.info(msg)
                
                st.markdown("""
                ---
                ### 💎 REKOMENDASI AKSI:
                
                **1. Tawarkan Promo Premium Khusus:**
                - Diskon 50% untuk 3 bulan pertama
                - Trial Premium 1 bulan GRATIS
                - Promo "Bebas Iklan Selamanya" dengan harga spesial
                
                **2. Berikan Reward Loyalitas:**
                - Badge "Power User" di profil
                - Akses eksklusif ke playlist curated
                - Early access ke fitur baru
                
                **3. Personal Touch:**
                - Kirim email personalisasi dengan statistik penggunaan mereka
                - "Kamu sudah mendengarkan {waktu} menit musik bulan ini! Upgrade ke Premium untuk pengalaman tanpa batas"
                
                **4. Highlight Pain Points:**
                - "Kamu sudah mendengar {iklan} iklan minggu ini. Dengan Premium, nikmati musik TANPA GANGGUAN!"
                """)
                st.markdown("---")
            
            # User free dengan aktivitas moderat - tetap potensial
            elif Waktu_Dengar >= 500 or Lagu_per_Hari >= 20:
                st.info(f"""
                ### 💡 USER FREE AKTIF
                
                Pengguna free ini cukup aktif dengan:
                - Waktu dengar: **{Waktu_Dengar} menit/minggu**
                - Lagu per hari: **{Lagu_per_Hari}**
                - Iklan per minggu: **{Iklan_per_Minggu}**
                
                **Rekomendasi:** Pantau terus aktivitasnya dan siapkan penawaran premium 
                ketika mereka mencapai threshold tertentu.
                """)
                st.markdown("---")
        
        # Progress bars untuk probabilitas
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**Kemungkinan Berhenti (Churn)**")
            st.progress(adjusted_prob[1])
            st.markdown(f"### {adjusted_prob[1]*100:.1f}%")
        
        with col2:
            st.markdown("**Kemungkinan Bertahan**")
            st.progress(adjusted_prob[0])
            st.markdown(f"### {adjusted_prob[0]*100:.1f}%")
        
        # Tampilkan skor aktivitas
        st.markdown("---")
        tipe_user = "Free" if Tipe_Subskripsi == 0 else "Subscribe"
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("📊 Skor Aktivitas", f"{skor_aktivitas*100:.0f}%")
        with col2:
            st.metric("👤 Tipe User", tipe_user)
        with col3:
            if skor_aktivitas >= 0.7:
                st.success("**Status: AKTIF** 🟢")
            elif skor_aktivitas >= 0.4:
                st.warning("**Status: MODERAT** 🟡")
            else:
                st.error("**Status: TIDAK AKTIF** 🔴")
        
        # Interpretasi risiko dengan bahasa sederhana
        st.markdown("---")
        st.subheader("Apa Artinya?")
        
        churn_prob = adjusted_prob[1]
        
        # Jika aktivitas rendah, tingkatkan level warning meskipun model memprediksi rendah
        if aktivitas_warning and churn_prob <= 0.3:
            st.warning("""
            ### ⚠️ PERHATIAN KHUSUS - Aktivitas Rendah!
            
            **Meskipun model memprediksi risiko rendah**, aktivitas pengguna menunjukkan 
            tanda-tanda yang perlu diwaspadai. User yang jarang menggunakan layanan 
            bisa tiba-tiba berhenti berlangganan.
            
            **Saran:**
            - Kirim notifikasi untuk menarik kembali perhatian
            - Rekomendasikan konten baru yang menarik
            - Cek apakah ada masalah teknis yang menghambat penggunaan
            """)
        elif churn_prob <= 0.3:
            st.success("""
            ### ✅ RISIKO RENDAH (0-30%)
            
            **Artinya:** Pengguna ini kemungkinan besar akan tetap menggunakan Spotify. 
            Mereka terlihat puas dan aktif menggunakan aplikasi.
            
            **Saran:**
            - Pertahankan kualitas layanan seperti biasa
            - Berikan reward atau bonus sebagai apresiasi
            - Ajak mereka untuk merekomendasikan Spotify ke teman
            """)
        
        elif churn_prob <= 0.5:
            st.warning("""
            ### ⚠️ PERHATIAN KHUSUS (31-50%)
            
            **Artinya:** Pengguna ini mulai menunjukkan tanda-tanda kurang tertarik.
            PERLU PERHATIAN SEGERA sebelum berkembang menjadi risiko tinggi!
            
            **Saran:**
            - Pantau pola penggunaan secara berkala
            - Hubungi dengan email/notifikasi personal
            - Kirimkan rekomendasi playlist yang sesuai selera
            - Tawarkan promo atau trial fitur premium (jika masih gratis)
            - Tanyakan pendapat mereka tentang layanan
            """)
        
        elif churn_prob <= 0.7:
            st.error("""
            ### 🔴 RISIKO TINGGI (51-70%)
            
            **Artinya:** Pengguna ini kemungkinan besar akan berhenti menggunakan Spotify.
            Mereka menunjukkan tanda-tanda tidak puas atau jarang menggunakan aplikasi.
            
            **Saran:**
            - Segera hubungi mereka secara personal
            - Berikan diskon atau penawaran khusus
            - Tanyakan langsung apa masalah yang mereka alami
            - Jika berbayar, tawarkan paket yang lebih murah daripada berhenti total
            """)
        
        else:
            st.error("""
            ### 🚨 RISIKO SANGAT TINGGI (>70%)
            
            **Artinya:** Hampir pasti pengguna ini akan berhenti menggunakan Spotify.
            Mereka sudah sangat tidak aktif atau menunjukkan ketidakpuasan yang jelas.
            
            **Tindakan Darurat:**
            - Lakukan pendekatan darurat dengan diskon besar
            - Hubungi langsung melalui telepon atau chat
            - Jika sudah berhenti, coba tarik kembali dengan penawaran eksklusif
            - Catat alasan mereka berhenti untuk perbaikan layanan
            """)
        
        # Tampilkan detail fitur engagement
        with st.expander("Detail Teknis (untuk analisis lanjutan)"):
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Skor Engagement", f"{engagement_score:.2f}")
                st.metric("Konsistensi", f"{konsistensi:.2f}")
            with col2:
                st.metric("Tren Penggunaan", f"{tren_penggunaan:+.2f}")
                st.metric("Beban Iklan", f"{beban_iklan:.3f}")
            with col3:
                st.metric("Utilisasi Premium", f"{utilisasi_premium:.2f}")
                if Tipe_Subskripsi == 1:  # Jika user berbayar
                    st.metric("Lama Berlangganan", f"{Lama_Berlangganan} bulan")
                    st.metric("Skor Loyalitas", f"{loyalitas_score:.2f}")
        
        # Tampilkan insight khusus untuk user berbayar berdasarkan loyalitas DAN aktivitas
        if Tipe_Subskripsi == 1 and Lama_Berlangganan > 0:
            st.markdown("---")
            st.subheader("📊 Analisis Loyalitas & Aktivitas Pelanggan")
            
            # Hitung tingkat aktivitas berdasarkan behavior
            # Aktivitas rendah jika: waktu dengar < 200 menit/minggu ATAU lagu < 10/hari ATAU skip rate > 0.6
            aktivitas_rendah = Waktu_Dengar < 200 or Lagu_per_Hari < 10 or Tingkat_Skip > 0.6
            aktivitas_sedang = not aktivitas_rendah and (Waktu_Dengar < 500 or Lagu_per_Hari < 25)
            aktivitas_tinggi = not aktivitas_rendah and not aktivitas_sedang
            
            # Tentukan status berdasarkan KOMBINASI durasi dan aktivitas
            if aktivitas_rendah:
                tingkat_aktivitas = "Rendah"
                aktivitas_icon = "🔴"
            elif aktivitas_sedang:
                tingkat_aktivitas = "Sedang"
                aktivitas_icon = "🟡"
            else:
                tingkat_aktivitas = "Tinggi"
                aktivitas_icon = "🟢"
            
            # Tampilkan ringkasan
            col1, col2 = st.columns(2)
            with col1:
                st.metric("📅 Durasi Langganan", f"{Lama_Berlangganan} bulan", delta=tingkat_loyalitas)
            with col2:
                st.metric(f"{aktivitas_icon} Tingkat Aktivitas", tingkat_aktivitas)
            
            st.markdown("---")
            
            # ===== KASUS KRITIS: LAMA BERLANGGANAN TAPI TIDAK AKTIF =====
            if Lama_Berlangganan > 12 and aktivitas_rendah:
                st.error(f"""
                ### ⚠️ PERINGATAN SERIUS: User "Zombie" Terdeteksi!
                
                **Status:** Pelanggan sudah berlangganan **{Lama_Berlangganan} bulan** tapi **TIDAK AKTIF**
                
                **Masalah Utama:**
                - 📉 Waktu dengar: **{Waktu_Dengar} menit/minggu** (sangat rendah untuk user lama)
                - 🎵 Lagu per hari: **{Lagu_per_Hari}** (minim aktivitas)
                - ⏭️ Skip rate: **{Tingkat_Skip*100:.0f}%** {'(terlalu tinggi!)' if Tingkat_Skip > 0.5 else ''}
                
                **Interpretasi:**
                User ini kemungkinan besar **lupa membatalkan langganan** atau sudah beralih ke layanan lain.
                Mereka membayar tapi tidak menggunakan - ini adalah tanda churn yang SANGAT TINGGI!
                
                **Tindakan Darurat:**
                1. 📞 Hubungi segera via email/notifikasi personal
                2. 🎁 Tawarkan konten eksklusif untuk menarik kembali
                3. ❓ Tanyakan apakah ada masalah dengan layanan
                4. 💰 Pertimbangkan pause subscription daripada kehilangan total
                """)
            
            # ===== KASUS BAHAYA: DURASI SEDANG, AKTIVITAS RENDAH =====
            elif Lama_Berlangganan > 3 and aktivitas_rendah:
                st.warning(f"""
                ### 🟠 PERHATIAN: Aktivitas Menurun
                
                **Status:** Pelanggan {Lama_Berlangganan} bulan dengan **aktivitas rendah**
                
                **Indikator Masalah:**
                - 📉 Waktu dengar: **{Waktu_Dengar} menit/minggu**
                - 🎵 Lagu per hari: **{Lagu_per_Hari}**
                - ⏭️ Skip rate: **{Tingkat_Skip*100:.0f}%**
                
                **Interpretasi:**
                User ini mungkin mulai kehilangan minat atau menemukan alternatif lain.
                Perlu intervensi sebelum menjadi "zombie user".
                
                **Rekomendasi:**
                - Kirim reminder tentang fitur-fitur yang mungkin terlewat
                - Rekomendasikan playlist berdasarkan genre favorit mereka
                - Tanyakan feedback tentang pengalaman mereka
                """)
            
            # ===== KASUS IDEAL: LAMA DAN AKTIF =====
            elif Lama_Berlangganan > 12 and aktivitas_tinggi:
                st.success(f"""
                ### 🏆 PELANGGAN VIP: Loyal & Aktif!
                
                **Status:** Pelanggan **{Lama_Berlangganan} bulan** dengan **aktivitas tinggi**
                
                **Statistik Positif:**
                - ✅ Waktu dengar: **{Waktu_Dengar} menit/minggu** (sangat aktif!)
                - ✅ Lagu per hari: **{Lagu_per_Hari}** (engagement tinggi)
                - ✅ Skip rate: **{Tingkat_Skip*100:.0f}%** (menikmati musik)
                
                **Interpretasi:**
                Ini adalah pelanggan ideal! Mereka sudah lama berlangganan DAN aktif menggunakan.
                Risiko churn sangat rendah.
                
                **Rekomendasi:**
                - 🎖️ Berikan badge/reward loyalitas
                - 🎫 Akses prioritas ke konser/event eksklusif
                - 👥 Ajak menjadi brand ambassador
                - 🎁 Berikan referral bonus yang menarik
                """)
            
            # ===== KASUS BARU TAPI AKTIF =====
            elif Lama_Berlangganan <= 3 and aktivitas_tinggi:
                st.success(f"""
                ### ⭐ PELANGGAN BARU POTENSIAL!
                
                **Status:** Pelanggan baru **{Lama_Berlangganan} bulan** dengan **aktivitas tinggi**
                
                **Statistik Positif:**
                - ✅ Waktu dengar: **{Waktu_Dengar} menit/minggu**
                - ✅ Lagu per hari: **{Lagu_per_Hari}**
                
                **Interpretasi:**
                User baru yang sangat engaged! Mereka menunjukkan potensi menjadi pelanggan setia.
                
                **Rekomendasi:**
                - Pastikan pengalaman terus menyenangkan
                - Perkenalkan fitur-fitur premium lainnya
                - Kirim tips & trik untuk power user
                """)
            
            # ===== KASUS BARU DAN RENDAH AKTIVITAS =====
            elif Lama_Berlangganan <= 3 and aktivitas_rendah:
                st.error(f"""
                ### 🚨 RISIKO TINGGI: User Baru Tidak Engage
                
                **Status:** Pelanggan baru **{Lama_Berlangganan} bulan** dengan **aktivitas rendah**
                
                **Statistik Mengkhawatirkan:**
                - ⚠️ Waktu dengar: **{Waktu_Dengar} menit/minggu**
                - ⚠️ Lagu per hari: **{Lagu_per_Hari}**
                
                **Interpretasi:**
                User baru yang tidak aktif sangat mungkin akan cancel sebelum bulan berikutnya!
                
                **Tindakan Segera:**
                - Kirim onboarding email yang engaging
                - Tawarkan playlist personalized
                - Cari tahu hambatan penggunaan
                - Pertimbangkan extended trial jika perlu
                """)
            
            # ===== KASUS SEDANG =====
            else:
                st.info(f"""
                ### 👤 PELANGGAN STANDAR
                
                **Status:** Pelanggan **{Lama_Berlangganan} bulan** dengan aktivitas **{tingkat_aktivitas.lower()}**
                
                **Statistik:**
                - 📊 Waktu dengar: **{Waktu_Dengar} menit/minggu**
                - 🎵 Lagu per hari: **{Lagu_per_Hari}**
                - ⏭️ Skip rate: **{Tingkat_Skip*100:.0f}%**
                
                **Rekomendasi:**
                - Pantau perkembangan aktivitas secara berkala
                - Kirimkan konten yang relevan dengan preferensi
                - Berikan informasi tentang fitur baru
                """)

# =========================
# MENU 3: EVALUASI MODEL
# =========================
elif menu == "Evaluasi Model":
    st.header(" Evaluasi Model")
    accuracy = accuracy_score(y_test, y_pred)
    st.success(f" Akurasi Model: {accuracy:.2%}")
    st.markdown(f"<span style='color:#1DB954;font-weight:bold;'>Akurasi Model:</span> <b>{accuracy:.2%}</b>", unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("<h4 style='color:#1DB954;'> Confusion Matrix</h4>", unsafe_allow_html=True)
        cm = confusion_matrix(y_test, y_pred)
        fig, ax = plt.subplots(figsize=(6,5))
        sns.heatmap(
            cm,
            annot=True,
            fmt='d',
            cmap='Blues',
            xticklabels=['Tidak Churn', 'Churn'],
            yticklabels=['Tidak Churn', 'Churn'],
            ax=ax
        )
        ax.set_xlabel("Prediksi")
        ax.set_ylabel("Aktual")
        st.pyplot(fig, use_container_width=True)
    with col2:
        st.markdown("<h4 style='color:#1DB954;'> Classification Report</h4>", unsafe_allow_html=True)
        report = classification_report(
            y_test,
            y_pred,
            target_names=['Tidak_Churn', 'Status_Churn'],
            output_dict=True
        )
        st.dataframe(pd.DataFrame(report).transpose(), use_container_width=True, height=400)
    st.markdown("<h4 style='color:#1DB954;'> Feature Importance</h4>", unsafe_allow_html=True)
    importances = rf.feature_importances_
    feat_df = pd.DataFrame({
        'Fitur': X.columns,
        'Importance': importances
    }).sort_values(by='Importance', ascending=False)
    fig, ax = plt.subplots(figsize=(10,4))
    sns.barplot(x='Importance', y='Fitur', data=feat_df, ax=ax, palette='Greens')
    st.pyplot(fig, use_container_width=True)

# =========================
# MENU 4: STATISTIK LAIN
# =========================
elif menu == "Statistik Lain":
    st.header(" Statistik Lain Pengguna Spotify")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("<h4 style='color:#1DB954;'>Rata-rata Waktu Dengar</h4>", unsafe_allow_html=True)
        st.metric("Waktu Dengar (menit/minggu)", f"{data['Waktu_Dengar'].mean():.1f}")
        st.markdown("<h4 style='color:#1DB954;'>Rata-rata Lagu per Hari</h4>", unsafe_allow_html=True)
        st.metric("Lagu per Hari", f"{data['Lagu_per_Hari'].mean():.1f}")
    with col2:
        st.markdown("<h4 style='color:#1DB954;'>Distribusi Tipe Perangkat</h4>", unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(7,4))
        device_labels = ['Desktop', 'Mobile', 'Web']
        data['Tipe_Perangkat'].value_counts().sort_index().plot(kind='bar', color=['#1DB954','#14833b','#b2f7c1'], ax=ax)
        ax.set_xticklabels(device_labels, rotation=0)
        ax.set_ylabel('Jumlah Pengguna')
        st.pyplot(fig, use_container_width=True)
        st.markdown("<h4 style='color:#1DB954;'>Distribusi Tipe Subskripsi</h4>", unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(7,4))
        subs_labels = ['Gratis', 'Berbayar']
        data['Tipe_Subskripsi'].value_counts().sort_index().plot(kind='bar', color=['#b2f7c1','#1DB954'], ax=ax)
        ax.set_xticklabels(subs_labels, rotation=0)
        ax.set_ylabel('Jumlah Pengguna')
        st.pyplot(fig, use_container_width=True)

# =========================
# MENU 5 : SMOTE dan NearMiss
# =========================
elif menu == "SMOTE vs NearMiss":
    st.header("Perbandingan SMOTE vs NearMiss")

    smote = SMOTE(random_state=42)
    X_smote, y_smote = smote.fit_resample(X_train_sc, y_train)

    rf_smote = RandomForestClassifier(n_estimators=50, random_state=42)
    rf_smote.fit(X_smote, y_smote)
    y_pred_smote = rf_smote.predict(X_test_sc)

    acc_smote = accuracy_score(y_test, y_pred_smote)

    # NearMiss
    nm = NearMiss()
    X_nm, y_nm = nm.fit_resample(X_train_sc, y_train)

    rf_nm = RandomForestClassifier(n_estimators=50, random_state=42)
    rf_nm.fit(X_nm, y_nm)
    y_pred_nm = rf_nm.predict(X_test_sc)

    acc_nm = accuracy_score(y_test, y_pred_nm)

    # =========================
    # TAMPILKAN AKURASI
    # =========================
    st.subheader("Perbandingan Akurasi")

    acc_df = pd.DataFrame({
        'Metode': ['SMOTE', 'NearMiss'],
        'Akurasi': [acc_smote, acc_nm]
    })

    st.dataframe(acc_df)

    # =========================
    # GRAFIK AKURASI
    # =========================
    fig, ax = plt.subplots()
    sns.barplot(x='Metode', y='Akurasi', data=acc_df, ax=ax)
    ax.set_ylim(0, 1)
    st.pyplot(fig)

    # =========================
    # CONFUSION MATRIX
    # =========================
    st.subheader("Confusion Matrix SMOTE")
    cm_smote = confusion_matrix(y_test, y_pred_smote)
    fig, ax = plt.subplots()
    sns.heatmap(cm_smote, annot=True, fmt='d', cmap='Greens',
                xticklabels=['Tidak Churn', 'Churn'],
                yticklabels=['Tidak Churn', 'Churn'],
                ax=ax)
    st.pyplot(fig)

    st.subheader("Confusion Matrix NearMiss")
    cm_nm = confusion_matrix(y_test, y_pred_nm)
    fig, ax = plt.subplots()
    sns.heatmap(cm_nm, annot=True, fmt='d', cmap='Oranges',
                xticklabels=['Tidak Churn', 'Churn'],
                yticklabels=['Tidak Churn', 'Churn'],
                ax=ax)
    st.pyplot(fig)

    # =========================
    # KESIMPULAN OTOMATIS
    # =========================
    st.subheader("Kesimpulan")

    if acc_smote > acc_nm:
        st.success(
            f"SMOTE lebih direkomendasikan karena menghasilkan akurasi lebih tinggi "
            f"({acc_smote:.2%}) dibanding NearMiss ({acc_nm:.2%})."
        )
    else:
        st.success(
            f"NearMiss lebih direkomendasikan karena menghasilkan akurasi lebih tinggi "
            f"({acc_nm:.2%}) dibanding SMOTE ({acc_smote:.2%})."
        )

# =========================
# MENU 6: DECISION TREE
# =========================
elif menu == "Decision Tree":
    st.header("Model Decision Tree")

    X = data.drop(columns=['Status_Churn'])
    y = data['Status_Churn']

    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    dt = DecisionTreeClassifier(
        criterion="entropy",
        max_depth=4,
        random_state=42
    )
    dt.fit(X_train, y_train)
    y_pred = dt.predict(X_test)

    st.subheader("Evaluasi Model")
    st.write("Accuracy:", accuracy_score(y_test, y_pred))
    st.write("Precision:", precision_score(y_test, y_pred, average='weighted'))
    st.write("Recall:", recall_score(y_test, y_pred, average='weighted'))
    st.write("F1-Score:", f1_score(y_test, y_pred, average='weighted'))

    st.subheader("Visualisasi Decision Tree")
    dot_data = tree.export_graphviz(
        dt,
        out_file=None,
        filled=True,
        rounded=True,
        feature_names=X.columns,
        class_names=['Tidak_Churn', 'Status_Churn']
    )
    st.graphviz_chart(dot_data)

# =========================
# MENU 7: RANDOM FOREST
# =========================
elif menu == "Random Forest":
    st.header("Model Random Forest")

    X = data.drop(columns=['Status_Churn'])
    y = data['Status_Churn']

    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    rf = RandomForestClassifier(
        n_estimators=20,
        random_state=42
    )
    rf.fit(X_train, y_train)
    y_pred = rf.predict(X_test)

    st.subheader("Evaluasi Model")
    st.write("Accuracy:", accuracy_score(y_test, y_pred))
    st.write("Precision:", precision_score(y_test, y_pred, average='weighted'))
    st.write("Recall:", recall_score(y_test, y_pred, average='weighted'))
    st.write("F1-Score:", f1_score(y_test, y_pred, average='weighted'))

    st.subheader("Visualisasi Salah Satu Tree dari Random Forest")
    fig, ax = plt.subplots(figsize=(20, 10))
    tree.plot_tree(
        rf.estimators_[0],
        feature_names=X.columns,
        class_names=['Tidak_Churn', 'Status_Churn'],
        filled=True,
        rounded=True,
        fontsize=8
    )
    st.pyplot(fig)

# =========================
# MENU 8: TENTANG
# =========================
elif menu == "Tentang":
    st.header("Tentang Aplikasi")
    st.markdown("""
    <div style='font-size:1.1em;'>
    <b>Spotify Churn Prediction</b> adalah aplikasi berbasis machine learning untuk menganalisis perilaku pengguna Spotify dan memprediksi kemungkinan churn (berhenti berlangganan).<br><br>
    <b>Fitur:</b>
    <ul>
    <li>Analisis data pengguna Spotify</li>
    <li>Prediksi churn dengan Random Forest</li>
    <li>Visualisasi statistik dan distribusi fitur</li>
    </ul>
    <b>Dikembangkan oleh NABIEL SYAROF AZZAKY dan ACHMAD VARIS ABDUSSALAM, UNIVERESITAS ARY GINANJAR, 2025</b>
    </div>
    """, unsafe_allow_html=True)

# =========================
# FOOTER
# =========================
st.markdown("---")
st.markdown("<div style='text-align:center;color:#888;'> <b>Streamlit Machine Learning | Dataset Spotify Churn</b></div>", unsafe_allow_html=True)
