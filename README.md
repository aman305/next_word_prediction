# Next Word Prediction (LSTM + Streamlit)

An interactive Streamlit web app for next-word prediction and text continuation using a trained LSTM language model.

## Project Files

- `app.py` — Streamlit UI for next-word suggestions and multi-word generation
- `lstm_model.h5` — Trained Keras LSTM model
- `tokenizer.pkl` — Fitted Keras `Tokenizer`
- `max_len.pkl` — Maximum input sequence length (`100`)
- `qoute_dataset.csv` — Quotes dataset used for the model

## Setup & Run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

