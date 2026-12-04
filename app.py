import pickle
from pathlib import Path

import numpy as np
import streamlit as st

try:
    from tensorflow.keras.models import load_model
    from tensorflow.keras.preprocessing.sequence import pad_sequences
except ImportError:
    from keras.models import load_model
    from keras.utils import pad_sequences


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "lstm_model.h5"
TOKENIZER_PATH = BASE_DIR / "tokenizer.pkl"
MAX_LEN_PATH = BASE_DIR / "max_len.pkl"

SAMPLE_PROMPTS = [
    "The world as we",
    "It is our choices",
    "There are only two",
    "Try not to become",
]


@st.cache_resource(show_spinner="Loading LSTM model and tokenizer...")
def load_artifacts():
    with open(TOKENIZER_PATH, "rb") as f:
        tokenizer = pickle.load(f)

    with open(MAX_LEN_PATH, "rb") as f:
        max_len = int(pickle.load(f))

    model = load_model(MODEL_PATH, compile=False)
    index_to_word = {idx: word for word, idx in tokenizer.word_index.items()}
    return model, tokenizer, max_len, index_to_word


def predict_next_word_probs(model, tokenizer, max_len, text):
    """Return raw softmax probabilities and token count for the given seed text."""
    token_list = tokenizer.texts_to_sequences([text])[0]
    if not token_list:
        return None, 0

    padded = pad_sequences(
        [token_list],
        maxlen=max_len,
        padding="pre",
        truncating="pre",
    )
    preds = model.predict(padded, verbose=0)[0].astype(np.float64)
    # Ignore index 0 (padding token)
    if preds.shape[0] > 0:
        preds[0] = 0.0
    return preds, len(token_list)


def get_top_k_predictions(preds, index_to_word, top_k=5):
    """Return top-k (word, probability) pairs sorted by probability descending."""
    sorted_indices = np.argsort(preds)[::-1]
    results = []
    for idx in sorted_indices:
        word = index_to_word.get(int(idx))
        if word:
            results.append((word, float(preds[idx])))
        if len(results) >= top_k:
            break
    return results


def sample_next_index(preds, temperature=1.0):
    """Sample a token index from probabilities using temperature scaling."""
    probs = np.maximum(preds, 1e-12)
    log_probs = np.log(probs) / max(temperature, 1e-5)
    exp_probs = np.exp(log_probs - np.max(log_probs))
    probs = exp_probs / np.sum(exp_probs)
    return int(np.random.choice(len(probs), p=probs))


def generate_sequence(
    model,
    tokenizer,
    max_len,
    index_to_word,
    seed_text,
    num_words=5,
    greedy=True,
    temperature=1.0,
):
    """Autoregressively generate `num_words` words starting from `seed_text`."""
    current_text = seed_text.strip()
    generated_words = []

    for _ in range(num_words):
        preds, token_count = predict_next_word_probs(
            model, tokenizer, max_len, current_text
        )
        if preds is None or token_count == 0:
            break

        if greedy:
            sorted_indices = np.argsort(preds)[::-1]
            next_word = None
            for idx in sorted_indices:
                candidate = index_to_word.get(int(idx))
                if candidate:
                    next_word = candidate
                    break
        else:
            next_idx = sample_next_index(preds, temperature=temperature)
            next_word = index_to_word.get(next_idx)

        if not next_word:
            break

        generated_words.append(next_word)
        current_text = f"{current_text} {next_word}"

    return generated_words


def set_seed_text(text):
    st.session_state["seed_text"] = text


def append_word_to_seed(word):
    current = st.session_state.get("seed_text", "").rstrip()
    st.session_state["seed_text"] = f"{current} {word}" if current else word


def main():
    st.set_page_config(
        page_title="Next Word Prediction (LSTM)",
        page_icon="✨",
        layout="centered",
    )

    st.title("Next Word Prediction")
    st.caption(
        "LSTM language model using `lstm_model.h5`, `tokenizer.pkl`, and `max_len.pkl`."
    )

    missing_files = [
        p.name for p in (MODEL_PATH, TOKENIZER_PATH, MAX_LEN_PATH) if not p.exists()
    ]
    if missing_files:
        st.error(f"Missing required files: {', '.join(missing_files)}")
        st.stop()

    try:
        model, tokenizer, max_len, index_to_word = load_artifacts()
    except Exception as exc:
        st.error(f"Failed to load model artifacts: {exc}")
        st.stop()

    with st.sidebar:
        st.header("Settings")
        top_k = st.slider("Top-K suggestions", min_value=1, max_value=10, value=5)

        st.divider()
        st.subheader("Multi-word generation")
        num_gen_words = st.slider(
            "Words to generate", min_value=1, max_value=20, value=5
        )
        decoding_mode = st.radio(
            "Decoding strategy",
            options=["Greedy (argmax)", "Sampling (temperature)"],
            index=0,
        )
        temperature = 1.0
        if decoding_mode == "Sampling (temperature)":
            temperature = st.slider(
                "Temperature", min_value=0.2, max_value=2.0, value=0.8, step=0.1
            )

        st.divider()
        st.subheader("Model info")
        vocab_limit = getattr(tokenizer, "num_words", None) or len(tokenizer.word_index)
        st.markdown(
            f"- **Sequence length (`max_len`):** `{max_len}`\n"
            f"- **Vocabulary limit:** `{vocab_limit}`\n"
            f"- **Total indexed tokens:** `{len(tokenizer.word_index)}`\n"
            f"- **Input shape:** `{model.input_shape}`"
        )

    if "seed_text" not in st.session_state:
        st.session_state["seed_text"] = SAMPLE_PROMPTS[0]

    st.markdown("**Try an example prompt:**")
    prompt_cols = st.columns(len(SAMPLE_PROMPTS))
    for idx, (col, sample) in enumerate(zip(prompt_cols, SAMPLE_PROMPTS)):
        col.button(
            sample,
            key=f"sample_prompt_{idx}",
            use_container_width=True,
            on_click=set_seed_text,
            args=(sample,),
        )

    seed_text = st.text_area(
        "Enter your seed text:",
        key="seed_text",
        height=100,
        placeholder="Type a few words to predict the next word...",
    )

    cleaned_text = seed_text.strip()
    if not cleaned_text:
        st.info("Enter at least one word above to see next-word predictions.")
        return

    preds, known_token_count = predict_next_word_probs(
        model, tokenizer, max_len, cleaned_text
    )

    if preds is None or known_token_count == 0:
        st.warning(
            "None of the entered words matched the tokenizer vocabulary. "
            "Try simpler common words or one of the example prompts."
        )
        return

    if known_token_count > max_len:
        st.caption(
            f"Input has {known_token_count} known tokens; using the last {max_len} tokens."
        )

    top_predictions = get_top_k_predictions(preds, index_to_word, top_k=top_k)

    st.subheader("Top Next-Word Suggestions")
    st.caption("Click any suggested word to append it to your text.")

    btn_cols = st.columns(min(len(top_predictions), 5))
    for idx, (word, prob) in enumerate(top_predictions):
        with btn_cols[idx % len(btn_cols)]:
            st.button(
                f"+ {word} ({prob * 100:.1f}%)",
                key=f"suggest_{idx}_{word}",
                use_container_width=True,
                on_click=append_word_to_seed,
                args=(word,),
            )

    for word, prob in top_predictions:
        label_col, bar_col = st.columns([2, 5])
        with label_col:
            st.markdown(f"**`{word}`** — `{prob * 100:.2f}%`")
        with bar_col:
            st.progress(min(max(prob, 0.0), 1.0))

    st.divider()
    st.subheader("Generate Continuation")
    if st.button("Generate next words", type="primary"):
        with st.spinner("Generating..."):
            generated_words = generate_sequence(
                model=model,
                tokenizer=tokenizer,
                max_len=max_len,
                index_to_word=index_to_word,
                seed_text=cleaned_text,
                num_words=num_gen_words,
                greedy=(decoding_mode == "Greedy (argmax)"),
                temperature=temperature,
            )

        if generated_words:
            continuation = " ".join(generated_words)
            st.success(f"{cleaned_text} **{continuation}**")
        else:
            st.warning("Could not generate additional words from the current input.")


if __name__ == "__main__":
    main()
