import tensorflow as tf
import pickle

from tensorflow.keras.preprocessing.sequence import pad_sequences


model=tf.keras.models.load_model(
    "model/sentiment_lstm.h5"
)


with open(
    "model/tokenizer.pkl",
    "rb"
) as f:
    tokenizer=pickle.load(f)



while True:

    text=input("\nEnter tweet: ")

    seq=tokenizer.texts_to_sequences(
        [text]
    )

    pad=pad_sequences(
        seq,
        maxlen=100
    )


    result=model.predict(
        pad
    )


    if result[0][0] >=0.5:
        print("Positive 😊")

    else:
        print("Negative 😞")