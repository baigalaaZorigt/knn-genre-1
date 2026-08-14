from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = Path(__file__).resolve().parent / "genre_knn.pkl"
FEATURES = ["tempo", "energy", "danceability", "acousticness"]

st.set_page_config(
    page_title="Music Genre Predictor",
    page_icon="🎵",
    layout="centered",
)

st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(135deg, #f5f7ff 0%, #eef9ff 100%);
    }
    [data-testid="stForm"] {
        background: rgba(255, 255, 255, 0.8);
        border: 1px solid rgba(49, 51, 63, 0.08);
        border-radius: 18px;
        padding: 1.2rem;
        box-shadow: 0 8px 24px rgba(15, 23, 42, 0.08);
    }
    div[data-testid="stMetricValue"] {
        font-size: 2rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH.name}")

    return joblib.load(MODEL_PATH)


try:
    model = load_model()
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()


st.title("🎵 Music Genre Prediction")
st.caption("Model file: genre_knn.pkl (scikit-learn pipeline saved in pickle/joblib format)")

st.markdown(
    """
    ### Inputs
    - Tempo (BPM): 50–200
    - Energy: 0–1
    - Danceability: 0–1
    - Acousticness: 0–1

    ### Output
    - Predicted music genre
    - Probability for each genre
    """
)

with st.form("genre_prediction_form"):
    col1, col2, col3, col4 = st.columns(4)

    tempo = col1.slider("Tempo (BPM)", min_value=50, max_value=200, value=120, step=1)
    energy = col2.slider("Energy", min_value=0.0, max_value=1.0, value=0.5, step=0.01)
    danceability = col3.slider("Danceability", min_value=0.0, max_value=1.0, value=0.5, step=0.01)
    acousticness = col4.slider("Acousticness", min_value=0.0, max_value=1.0, value=0.5, step=0.01)

    submitted = st.form_submit_button("Predict Genre", use_container_width=True)

if submitted:
    input_df = pd.DataFrame(
        [{
            "tempo": tempo,
            "energy": energy,
            "danceability": danceability,
            "acousticness": acousticness,
        }],
        columns=FEATURES,
    )

    prediction = model.predict(input_df)[0]

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(input_df)[0]
        labels = model.classes_
        probs_df = pd.DataFrame({
            "Genre": labels,
            "Probability": probabilities,
        }).sort_values("Probability", ascending=False).reset_index(drop=True)

        st.subheader("Prediction Result")
        st.success(f"Predicted Genre: {prediction}")

        st.subheader("Genre Probabilities")
        st.bar_chart(probs_df.set_index("Genre")["Probability"].astype(float))
        st.dataframe(
            probs_df.assign(Probability=lambda df: df["Probability"].map("{:.2%}".format)),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.subheader("Prediction Result")
        st.success(f"Predicted Genre: {prediction}")
        st.warning("This model does not provide class probabilities.")

st.markdown("---")
st.caption("Input ranges: tempo 50–200 BPM; energy, danceability, and acousticness are all in the 0–1 range.")
