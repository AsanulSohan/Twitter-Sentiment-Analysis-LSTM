import pandas as pd
import numpy as np
import re

from sklearn.model_selection import train_test_split

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Embedding,
    LSTM,
    Dense,
    Dropout
)

from tensorflow.keras.callbacks import EarlyStopping

import pickle


# ============================
# Load Dataset
# ============================

columns = [
    "sentiment",
    "id",
    "date",
    "query",
    "user",
    "text"
]


data = pd.read_csv(
    "dataset/training.1600000.processed.noemoticon.csv",
    encoding="latin-1",
    names=columns
)


print(data.head())


# eta amra delete korbo
#data = data.sample(100000, random_state=42)


# ============================
# Cleaning
# ============================

def clean_text(text):

    text = re.sub(
        r"http\S+",
        "",
        text
    )

    text = re.sub(
        r"@\w+",
        "",
        text
    )

    text = re.sub(
        r"[^A-Za-z\s]",
        "",
        text
    )

    text = text.lower()

    return text



data["text"] = data["text"].apply(clean_text)



# ============================
# Label
# ============================

data["sentiment"] = data["sentiment"].replace(
    {
        0:0,
        4:1
    }
)


X = data["text"]
y = data["sentiment"]



# ============================
# Train Test Split
# ============================


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)



# ============================
# Tokenization
# ============================


VOCAB_SIZE = 50000
MAX_LENGTH = 100


tokenizer = Tokenizer(
    num_words=VOCAB_SIZE,
    oov_token="<OOV>"
)


tokenizer.fit_on_texts(
    X_train
)


X_train = pad_sequences(
    tokenizer.texts_to_sequences(X_train),
    maxlen=MAX_LENGTH
)


X_test = pad_sequences(
    tokenizer.texts_to_sequences(X_test),
    maxlen=MAX_LENGTH
)



with open(
    "model/tokenizer.pkl",
    "wb"
) as f:
    pickle.dump(
        tokenizer,
        f
    )


# ============================
# LSTM Model
# ============================


model = Sequential()


model.add(
    Embedding(
        VOCAB_SIZE,
        128,
        input_length=MAX_LENGTH
    )
)


model.add(
    LSTM(
        128
    )
)


model.add(
    Dropout(
        0.5
    )
)


model.add(
    Dense(
        64,
        activation="relu"
    )
)


model.add(
    Dense(
        1,
        activation="sigmoid"
    )
)



model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)


model.summary()



# ============================
# Training
# ============================


history=model.fit(
    X_train,
    y_train,
    epochs=5,
    batch_size=512,
    validation_data=(
        X_test,
        y_test
    ),
    callbacks=[
        EarlyStopping(
            patience=2
        )
    ]
)



# ============================
# Save Model
# ============================


model.save(
    "model/sentiment_lstm.h5"
)


print(
    "Training Complete"
)