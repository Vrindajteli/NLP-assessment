import streamlit as st
import recommendation

st.set_page_config(
    page_title="NewsBot",
    layout="centered"
)

st.markdown(
'''
<style>
.title{
font-size:42px;
font-weight:bold;
text-align:center;
color:#2c3e50;
}

.subtitle{
text-align:center;
font-size:18px;
color:gray;
}

.result{
background:#eaf4ff;
padding:20px;
border-radius:10px;
font-size:22px;
font-weight:bold;
text-align:center;
}
</style>
''',
unsafe_allow_html=True
)

st.markdown('<p class="title">NewsBot</p>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">AI Headline Category Classifier</p>', unsafe_allow_html=True)

headline = st.text_input("Enter News Headline")

if st.button("Predict Category"):

    if headline:

        prediction = recommendation.predict_category(headline)

        st.markdown(
        f'<div class="result">Predicted Category: {prediction}</div>',
        unsafe_allow_html=True
        )