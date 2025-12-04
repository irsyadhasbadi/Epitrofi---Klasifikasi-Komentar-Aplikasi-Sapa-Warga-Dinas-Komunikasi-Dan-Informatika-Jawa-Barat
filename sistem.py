import streamlit as st
import pandas as pd
import re
import nltk
import numpy as np
import matplotlib.pyplot as plt
import altair as alt
import plotly.express as px
from nltk.corpus import stopwords as nltkstopwords
from numpy import genfromtxt
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from google_play_scraper import Sort, reviews_all
from googletrans import Translator
from streamlit_option_menu import option_menu
st.set_page_config(layout="wide")
# Custom CSS for sidebar and option menu
sidebar_style = """
    <style>

        /* Option menu button style */
        .css-1d391kg .nav-item {
            color: white !important;  /* Text color in option menu */
            padding: 10px;  /* Add padding for better spacing */
            border-radius: 5px;  /* Add border radius for rounded corners */

        /* Icon color for selected/unselected menu items */
        .nav-link-selected svg {
            fill: white !important;  /* Ensure the icon of the selected menu is white */
        }

        .sidebar .sidebar-content {
            width : 100px;
        }

        /* Hover effects for option menu */
        .nav-item:hover {
            background-color: #005c99 !important;  /* Slightly darker blue on hover */
            color: white !important;
        }

        /* Logo container styling */
        .logo-container {
            border-radius: 10px;
            text-align: center;
        }

        .logo-container img {
            max-width: 70%;  /* Resize logo to 70% of the sidebar width */
            height: auto;  /* Maintain aspect ratio */
        }
    </style>
"""
hide_link_style = """
    <style>
    a.external-link {
        display: none;
    }
    a:link, a:visited {
        text-decoration: none;
        pointer-events: none;
        cursor: default;
    }
    </style>
"""
st.markdown(hide_link_style, unsafe_allow_html=True)

# Apply the custom style to the sidebar
st.markdown(sidebar_style, unsafe_allow_html=True)


# Judul Aplikasi
st.title('Epitrofi')

# Load Data
data = pd.read_csv("D:\FILE KULIAH\sistem\sistem\Dataset\cleandf.csv")
data_dukungan = pd.read_csv("D:\FILE KULIAH\sistem\sistem\Dataset\dukungan.csv")
data_kritik = pd.read_csv("D:\FILE KULIAH\sistem\sistem\Dataset\kritik.csv")

with st.sidebar:
    st.markdown('<div class="logo-container">', unsafe_allow_html=True)
    logo_path = 'D:\FILE KULIAH\sistem\sistem\Gambar\logodiskominfo.png'
    st.image(logo_path, use_column_width=False, width=250)  # Adjust logo size
    st.markdown('</div>', unsafe_allow_html=True)

    selected = option_menu(
        menu_title=None,
        options=['Home', 'Saran'],
        icons=['house', 'lightbulb'],
        default_index=0,
        orientation='vertical',
        styles={
            "container": {"padding": "0!important"},
            "icon": {"color": "black"},
            "nav-item": {"margin-bottom": "5px"},
            "nav-link": {"font-size": "16px", "text-align": "left", "margin": "0px", "--hover-color": "#90EE90"},
            "nav-link-selected": {"background-color": "#66cc66", "color": "white"}
        }
    )

# Home Page
if selected == 'Home':
    # Menghitung total dukungan dan kritik
    total_dukungan = data[data['label'] == 'dukungan'].shape[0]
    total_kritik = data[data['label'] == 'kritik'].shape[0]

    st.markdown("""
    <div style="display: flex; justify-content: space-between; align-items: center;">
        <h2 style="margin: 0; font-size: 26px;">Jumlah Dukungan Dan Saran</h2>
        <div style="display: flex; justify-content: flex-end; align-items: center;">
            <div style="text-align: center; background-color: #66cc66; padding: 10px 55px; border-radius: 10px; margin-right: 20px;">
                <div style="font-size: 18px; color: #fff;">Saran</div>
                <div style="font-size: 19px; font-weight: bold; color: #fff;">{total_kritik:,}</div>
            </div>
            <div style="text-align: center; background-color: #1E90FF; padding: 10px 40px; border-radius: 10px;">
                <div style="font-size: 18px; color: #fff;">Dukungan</div>
                <div style="font-size: 19px; font-weight: bold; color: #fff;">{total_dukungan:,}</div>
            </div>
        </div>
    </div>
    """.format(total_dukungan=total_dukungan, total_kritik=total_kritik), unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Penjelasan tentang aplikasi
    st.markdown(hide_link_style+"""
    <div style='background-color: #F0F0F0; padding: 20px; border-radius: 10px; text-align: justify;'>
        <h3 style='color: #2C3E50;'>Tentang Aplikasi</h3>
        <p style='color: #34495E; font-size: 16px;'>
            Aplikasi ini dikembangkan sebagai bagian dari upaya meningkatkan transparansi 
            dan efektivitas aplikasi Sapa Warga. 
            Epitrofi dirancang untuk memudahkan pengelolaan saran dan dukungan dari pengguna Sapa Warga, 
            dengan fokus pada pemantauan dan peningkatan kualitas aplikasi tersebut. Hal ini dibuktikan 
            dengan jumlah angka saran yang lebih tinggi dari jumlah dukungan yang ada di kolom feedback aplikasi Sapa Warga 
            yang ada di Google Playstore.
        </p>
        <p style='color: #34495E; font-size: 16px;'>
            Aplikasi ini memungkinkan DISKOMINFO untuk secara proaktif menanggapi keluhan dan kebutuhan pengguna, 
            sehingga dapat terus melakukan perbaikan dan pengembangan yang berkelanjutan. Dengan Epitrofi, 
            kualitas dan kepuasan pengguna terhadap aplikasi Sapa Warga diharapkan dapat terus ditingkatkan.
        </p>
    </div>
    """, unsafe_allow_html=True)

if selected == 'Saran':
    
    # Mengganti nilai 'None" dengan "Tanpa Keterangan"
    data['Version'] = data['Version'].replace("None", "Tanpa Keterangan")

    # Menghitung jumlah label per versi
    label_per_version = data.groupby(['Version', 'label']).size().unstack(fill_value=0)

    # Menyesuaikan data untuk ditampilkan pada bar chart
    label_per_version = label_per_version.reset_index()

    # Menggabungkan data kritik dan dukungan untuk setiap versi
    label_per_version_melted = pd.melt(label_per_version, id_vars=['Version'], value_vars=['kritik', 'dukungan'],
                                    var_name='Label', value_name='Jumlah')

    # Menampilkan bar chart dengan dua bar per versi menggunakan Altair
    st.markdown("### Jumlah Saran dan Dukungan per Versi")

    chart = alt.Chart(label_per_version_melted).mark_bar().encode(
        x=alt.X('Version:N', title='Versi', axis=alt.Axis(labelAngle=0), sort=None),
        y=alt.Y('Jumlah:Q', title='Jumlah'),
        color='Label:N',  # Warna bar berdasarkan label
        xOffset='Label:N'  # Memisahkan bar kritik dan dukungan secara horizontal
    ).properties(
        width=alt.Step(40)  # Lebar setiap bar
    ).configure_axis(
        labelFontSize=12,
        titleFontSize=14
    )

    st.altair_chart(chart, use_container_width=True)
    
      # Add explanation below the table
    st.write("""
    <div style='background-color: #F0F0F0; padding: 10px; border-radius: 10px;'>
        <p style='color: #34495E; font-size: 16px;'>
          Dari grafik di atas, terlihat bahwa versi 4 mengalami peningkatan signifikan dalam jumlah kritik, yaitu sebanyak 204 kritik.
          Hal ini menunjukkan bahwa terdapat area perbaikan yang perlu diperhatikan dalam versi tersebut, terutama terkait aspek yang dikritik oleh pengguna. Di sisi lain, dukungan untuk versi 4 juga cukup tinggi, mengindikasikan bahwa meskipun terdapat kekurangan, versi ini masih mendapatkan apresiasi.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Jumlah Komentar dalam kurun waktu ###")

    # Pastikan 'Review Date' dikonversi ke tipe datetime
    data['Review Date'] = pd.to_datetime(data['Review Date'], errors='coerce')

    # Membuat dropdown untuk memilih tahun
    all_years = [2023,2024]
    selected_year = st.selectbox("Pilih Tahun", sorted(all_years, reverse=True))  # Dropdown untuk memilih tahun

    # Memfilter data berdasarkan tahun yang dipilih
    filtered_data = data[data['Review Date'].dt.year == selected_year]

    # Mengelompokkan data berdasarkan tanggal dan versi, kemudian menghitung jumlah komentar per tanggal per versi
    comment_counts = filtered_data.groupby([filtered_data['Review Date'].dt.date, 'App Version']).size().reset_index(name='counts')
    
    # Memfilter data yang memiliki lebih dari 5 komentar
    comment_counts_filtered = comment_counts[comment_counts['counts'] > 1]

    # Membuat line chart menggunakan Altair tanpa color encoding untuk App Version
    chart = alt.Chart(comment_counts_filtered).mark_line(point=True).encode(
        x='Review Date:T',
        y='counts:Q',
        tooltip=['Review Date:T', 'App Version:N', 'counts:Q']  # Menampilkan Version hanya di tooltip
    ).interactive()

    # Menampilkan chart di Streamlit
    st.altair_chart(chart, use_container_width=True)

    if selected_year == 2023 :
         st.write("""
    <div style='background-color: #F0F0F0; padding: 10px; border-radius: 10px;'>
        <p style='color: #34495E; font-size: 16px;'>
          Dari chart yang menunjukkan jumlah komentar di aplikasi Sapa Warga di Playstore pada tahun 2023, terlihat bahwa jumlah komentar di awal tahun, khususnya dari Februari hingga pertengahan Juli, sangat stabil dengan rata-rata 2 komentar per periode.
          Mulai pertengahan Juli, ada sedikit peningkatan, dengan fluktuasi jumlah komentar hingga mencapai puncaknya di September dengan jumlah sekitar 6 komentar. Setelah itu, terjadi penurunan tajam di bulan Oktober.
          Secara keseluruhan, jumlah komentar mulai meningkat dari pertengahan tahun dengan pola fluktuasi hingga September, sebelum akhirnya turun drastis di akhir periode yang ditampilkan.
        </p>
    </div>
    """, unsafe_allow_html=True)
    if selected_year == 2024 :
             st.write("""
    <div style='background-color: #F0F0F0; padding: 10px; border-radius: 10px;'>
        <p style='color: #34495E; font-size: 16px;'>
          Pada Line Chart di atas terlihat bahwa sebagian besar periode antara Januari hingga akhir Juli jumlah komentar relatif rendah dan stabil, di bawah 5 komentar per periode. 
          Namun, pada akhir Agustus terjadi lonjakan tajam, dengan jumlah komentar mencapai sekitar 25 pada puncaknya, yang kemudian diikuti oleh sedikit penurunan namun tetap berada di angka lebih tinggi dari sebelumnya.
          Lonjakan ini kemungkinan disebabkan oleh updet aplikasi.
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    with st.container():
        st.markdown("### Treemap Kata-kata Terpopuler dalam Ulasan Saran ###")

   # Fungsi untuk membuat treemap
    def create_treemap(df):
        fig = px.treemap(df, path=['word'], values='count',
                        color='count', color_continuous_scale='Viridis')
        fig.update_traces(root_color="lightgrey")
        return fig

    # Fungsi untuk menampilkan kalimat yang mengandung kata tertentu dari file CSV
    def display_sentences(word, csv_file):
        # Load data dari file CSV yang sesuai (dukungan atau kritik)
        df = pd.read_csv(csv_file)
        
        # Membuat pola regex untuk mencocokkan kalimat yang mengandung kata yang dicari
        pattern = fr'\b\w*{re.escape(word)}\w*\b'  # Mencocokkan kata yang mengandung 'layan', seperti 'pelayanan'
        
        # Memfilter data berdasarkan pola
        filtered_data = df[df['cleaned_text'].str.contains(pattern, case=False, na=False)]
        
        # Ambil kalimat penuh yang sesuai
        sentences = []
        for text in filtered_data['cleaned_text']:
            # Split text into sentences and find sentences containing the word
            split_sentences = re.split(r'(?<=[.!?]) +', text)  # Memisahkan kalimat
            for sentence in split_sentences:
                if re.search(pattern, sentence, re.IGNORECASE):  # Cek jika kalimat mengandung kata yang dicari
                    sentences.append(sentence.strip())

        # Buat DataFrame untuk kalimat yang ditemukan
        return pd.DataFrame(sentences, columns=["Komentar"])

    # Pilih jenis data: Kritik atau Dukungan untuk treemap
    data_type = st.selectbox("Pilih jenis data untuk Treemap:", ['Kritik', 'Dukungan'])

    # Menambahkan CSS untuk kursor setelah selectbox
    st.markdown("""
        <style>
        /* Menyembunyikan kursor berkedip di selectbox */
        .stSelectbox input {
            caret-color: transparent; /* Menyembunyikan kursor berkedip */
            cursor: pointer !important; /* Mengubah kursor menjadi panah */
        }
        .stSelectbox, .stSelectbox input, .stSelectbox div {
            cursor: pointer !important; /* Menetapkan kursor menjadi panah dengan !important */
        }
        </style>
        """, unsafe_allow_html=True)
    
    # Siapkan data untuk treemap berdasarkan pilihan
    if data_type == 'Kritik':
        df_treemap = data_kritik.head(10)  # Data Kritik untuk Treemap, ambil 10 teratas
        csv_file = 'D:\FILE KULIAH\sistem\sistem\Dataset\kritik_cleaned_text.csv'  # File CSV untuk kalimat terkait
    else:
        data_dukungan = data_dukungan[~data_dukungan['word'].isin(['sambara', 'pakai','data'])]
        df_treemap = data_dukungan.head(10)  # Data Dukungan untuk Treemap, ambil 10 teratas
        csv_file = 'D:\FILE KULIAH\sistem\sistem\Dataset\dukungan_cleaned_text.csv'  # File CSV untuk kalimat terkait

    # Membuat treemap
    fig = create_treemap(df_treemap)
    st.plotly_chart(fig, use_container_width=True)

    # Pilih kata dari dropdown yang ada dalam treemap
    selected_word = st.selectbox('Pilih Kata untuk Menampilkan Kalimat Terkait', df_treemap['word'].unique())

    # Menampilkan kalimat dari file CSV yang mengandung kata yang dipilih
    if selected_word:
        st.write(f"Kalimat yang mengandung kata: **{selected_word}**")
        result_df = display_sentences(selected_word, csv_file)  # Ambil data dari CSV yang sesuai (dukungan/kritik)
        
        # Set column name
        result_df.columns = ["Komentar"]
        
        # Reset index and start from 1
        result_df = result_df.reset_index(drop=True)
        result_df.index = result_df.index + 1  # Tambahkan 1 agar index mulai dari 1
        
        # Display the table using st.table
        st.table(result_df)
