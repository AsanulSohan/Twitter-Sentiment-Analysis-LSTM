import streamlit as st
import tensorflow as tf
import pickle

from tensorflow.keras.preprocessing.sequence import pad_sequences


# ===============================
# Page Configuration
# ===============================

st.set_page_config(
    page_title="Twitter Sentiment Analysis",
    page_icon="😊",
    layout="centered"
)


# ===============================
# Load Model
# ===============================

@st.cache_resource
def load_model():

    model = tf.keras.models.load_model(
        "model/sentiment_lstm.h5"
    )

    return model



@st.cache_resource
def load_tokenizer():

    with open(
        "model/tokenizer.pkl",
        "rb"
    ) as f:

        tokenizer = pickle.load(f)

    return tokenizer



model = load_model()

tokenizer = load_tokenizer()



# ===============================
# Session History
# ===============================

if "history" not in st.session_state:

    st.session_state.history = []



# ===============================
# UI
# ===============================

st.title(
    "🐦 Twitter Sentiment Analysis using LSTM"
)


st.write(
    "Enter a tweet and let the AI model predict sentiment."
)


text = st.text_area(
    "Write your tweet here:",
    height=120
)



# ===============================
# Prediction
# ===============================


if st.button("🔍 Predict Sentiment"):


    if text.strip() == "":

        st.warning(
            "Please enter some text first."
        )


    else:


        sequence = tokenizer.texts_to_sequences(
            [text]
        )


        padded = pad_sequences(
            sequence,
            maxlen=100
        )


        prediction = model.predict(
            padded
        )


        score = float(
            prediction[0][0]
        )



        # Positive

        if score >= 0.5:


            sentiment = "Positive 😊"

            confidence = score * 100


            st.success(
                sentiment
            )



        # Negative

        else:


            sentiment = "Negative 😞"

            confidence = (1-score) * 100


            st.error(
                sentiment
            )



        # Confidence

        st.subheader(
            "Confidence Score"
        )


        st.write(
            f"{confidence:.2f}%"
        )


        st.progress(
            int(confidence)
        )



        # Probability

        st.subheader(
            "Probability"
        )


        col1, col2 = st.columns(2)


        with col1:

            st.metric(
                "Positive Probability",
                f"{score*100:.2f}%"
            )


        with col2:

            st.metric(
                "Negative Probability",
                f"{(1-score)*100:.2f}%"
            )



        # Save history

        st.session_state.history.append(
            {
                "Tweet": text,
                "Prediction": sentiment,
                "Confidence": f"{confidence:.2f}%"
            }
        )



# ===============================
# History
# ===============================


if st.session_state.history:


    st.divider()


    st.subheader(
        "📌 Prediction History"
    )


    for item in reversed(
        st.session_state.history
    ):

        st.write(
            item
        )