import streamlit as st
import pandas as pd
from cbr import recommend

st.set_page_config(page_title='SPK Skincare CBR', layout='wide')

st.markdown("""
# SPK Rekomendasi Skincare — Case-Based Reasoning (CBR)
Aplikasi ini merekomendasikan produk skincare berdasarkan **tipe kulit**, **masalah kulit**, dan **budget**. Hasil ditunjukkan sebagai daftar produk paling mirip dengan skor similarity.
""", unsafe_allow_html=True)

# Load dataset
@st.cache_data
def load_data(path='skincare/dataset_cbr_skincare_final.csv'):
    return pd.read_csv(path)

df = load_data()

# Sidebar for inputs
with st.sidebar:
    st.header('Masukkan Preferensi Kamu')
    skin_type = st.selectbox('Tipe Kulit', options=['oily','dry','sensitive','combination','normal','all'], index=0)
    concern = st.selectbox('Masalah Kulit (Primary)', options=['acne','dull','redness','pores','hydration'], index=0)
    budget = st.slider('Budget (USD)', min_value=0.0, max_value=1000.0, value=50.0, step=0.5)
    cruelty = st.selectbox('Preferensi Cruelty-Free?', options=['No preference','Yes','No'], index=0)
    if cruelty == 'Yes':
        cruelty_pref = True
    elif cruelty == 'No':
        cruelty_pref = False
    else:
        cruelty_pref = None
    k = st.slider('Berapa rekomendasi yang diinginkan (k)?', min_value=1, max_value=10, value=5)
    st.markdown('---')
    if st.button('Cari Rekomendasi'):
        user = {'skin_type':skin_type, 'concern':concern, 'budget':budget, 'cruelty_free':cruelty_pref}
        recs = recommend(user, df, k=k, max_price=300.0)
        st.success(f"Ditemukan {len(recs)} rekomendasi teratas berdasarkan kemiripan.")
        # Show results in cards
        for i, row in recs.iterrows():
            with st.container():
                cols = st.columns([1,3,1])
                with cols[0]:
                    st.metric(label=f"Similarity", value=f"{row['similarity']:.2f}")
                with cols[1]:
                    st.subheader(f"{row['Product_Name']}")
                    st.write(f"**Brand:** {row.get('Brand','-')}  ")
                    st.write(f"**Category:** {row.get('Category','-')}  ")
                    st.write(f"**Skin Type:** {row.get('Skin_Type','-')}  ")
                    st.write(f"**Main Ingredient:** {row.get('Main_Ingredient','-')}  ")
                    st.write(f"**Price (USD):** ${row.get('Price_USD',0):.2f}  ")
                    st.write(f"**Cruelty Free:** {row.get('Cruelty_Free',False)}  ")
                with cols[2]:
                    st.write(' ')
                    st.write(' ')
                    if 'Country_of_Origin' in row:
                        st.write(f"Origin: {row.get('Country_of_Origin','-')}")
        st.markdown('---')

# Show dataset and info
with st.expander('Lihat dataset lengkap'):
    st.dataframe(df)

with st.expander('Tentang Metode (CBR)'):
    st.write('CBR (Case-Based Reasoning) bekerja dengan mencari kasus produk yang mirip berdasarkan atribut.')
    st.write('Kelebihan: tidak perlu retraining, mudah ditambahkan kasus baru, hasil berupa similarity yang explainable.')

