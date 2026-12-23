import os
import re
import time
import zipfile
from collections import Counter
from datetime import datetime
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from threading import Lock

os.environ["STREAMLIT_SERVER_FILE_WATCHER_TYPE"] = "none"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "90")
os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "30")
cache_dir = Path(__file__).resolve().parent / ".cache"
os.environ.setdefault("HF_HOME", str(cache_dir / "huggingface"))
os.environ.setdefault("MPLCONFIGDIR", str(cache_dir / "matplotlib"))
os.environ.setdefault("MPLBACKEND", "Agg")

import pandas as pd
import streamlit as st

from home_ui import render_about, render_home, render_upload


SENTIMENT_MODEL = "pascalrai/hinglish-twitter-roberta-base-sentiment"
EMOTION_MODEL = "cardiffnlp/twitter-roberta-base-emotion"
SENTIMENT_LABELS = ("negative", "neutral", "positive")
# Keep the TweetEval label order from the Cardiff model card. Its config
# lists a different order for anger, joy and optimism.
EMOTION_LABELS = ("anger", "joy", "optimism", "sadness")
MIN_MONTHLY_DIALOGUES = 20
TOKENIZATION_BATCH_SIZE = 512
MAX_INFERENCE_BATCH_SIZE = 64
MAX_BATCH_TOKENS = 2048

emoji_sentiment = {
    "😂": 1, "😄": 1, "😍": 1, "😊": 1,
    "😭": -1, "🥺": -1, "😢": -1, "😞": -1,
    "😐": 0, "🙃": 0, "😶": 0,
}

# Android and iOS exports, including 12/24-hour clocks and optional seconds.
CHAT_HEADER = re.compile(
    r"^\[?(?P<date>\d{1,4}[./-]\d{1,2}[./-]\d{1,4}),?\s+"
    r"(?P<time>\d{1,2}:\d{2}(?::\d{2})?(?:\s*[ap]\.?m\.?)?)"
    r"(?:\]\s*|\s+-\s+)(?P<body>.*)$",
    re.IGNORECASE,
)
MEDIA_PLACEHOLDER = re.compile(
    r"(?:<?(?:media|image|video|audio|sticker|gif|document|contact) omitted>?|"
    r"<attached:.*>)",
    re.IGNORECASE,
)
INVISIBLE_MARKS = "\ufeff\u200e\u200f\u202a\u202b\u202c\u2066\u2067\u2068\u2069"


@st.cache_resource
def load_models():
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.set_num_threads(min(4, torch.get_num_threads()))
    sentiment_tokenizer = AutoTokenizer.from_pretrained(SENTIMENT_MODEL)
    sentiment_model = AutoModelForSequenceClassification.from_pretrained(SENTIMENT_MODEL).eval()
    emotion_tokenizer = AutoTokenizer.from_pretrained(EMOTION_MODEL)
    # This original Cardiff checkpoint is published as pytorch_model.bin.
    emotion_model = AutoModelForSequenceClassification.from_pretrained(
        EMOTION_MODEL, use_safetensors=False
    ).eval()
    return sentiment_model, sentiment_tokenizer, emotion_model, emotion_tokenizer


@st.cache_resource
def inference_lock():
    # Protect shared tokenizers and bound CPU and memory usage across sessions.
    return Lock()


def get_emoji_score(text):
    return sum(emoji_sentiment.get(char, 0) for char in text)


def predict_labels(texts, model, tokenizer, labels, progress=None):
    import torch

    # Classify repeated text once, and batch similarly sized token windows
    # to reduce model calls and unnecessary padding on the CPU.
    unique_texts = list(dict.fromkeys(texts))
    predictions = {}
    completed = 0
    max_length = min(tokenizer.model_max_length, 512)
    special_tokens = tokenizer.num_special_tokens_to_add()
    device = next(model.parameters()).device

    with torch.inference_mode():
        for group_start in range(0, len(unique_texts), TOKENIZATION_BATCH_SIZE):
            group = unique_texts[group_start:group_start + TOKENIZATION_BATCH_SIZE]
            # Overflow windows allow long dialogue blocks to retain all text.
            encoded = tokenizer(
                group,
                truncation=True,
                max_length=max_length,
                return_overflowing_tokens=True,
                return_attention_mask=False,
                padding=False,
            )
            windows = encoded["input_ids"]
            owners = encoded["overflow_to_sample_mapping"]
            remaining_windows = Counter(owners)
            order = sorted(range(len(windows)), key=lambda index: len(windows[index]))
            scores = torch.zeros((len(group), len(labels)), device=device)

            start = 0
            while start < len(order):
                candidates = order[start:start + MAX_INFERENCE_BATCH_SIZE]
                longest = len(windows[candidates[-1]])
                batch_size = max(1, MAX_BATCH_TOKENS // longest)
                indices = candidates[:batch_size]
                input_ids = [windows[index] for index in indices]
                batch = tokenizer.pad(
                    {"input_ids": input_ids},
                    padding=True,
                    return_attention_mask=True,
                    return_tensors="pt",
                ).to(device)
                probabilities = model(**batch).logits.softmax(dim=1)
                weights = (batch["attention_mask"].sum(dim=1) - special_tokens).clamp(min=1)
                sample_indices = [owners[index] for index in indices]
                scores.index_add_(
                    0, torch.tensor(sample_indices, device=device),
                    probabilities * weights.unsqueeze(1),
                )

                for index in sample_indices:
                    remaining_windows[index] -= 1
                    if remaining_windows[index] == 0:
                        completed += 1
                start += len(indices)
                if progress is not None:
                    progress(completed, len(unique_texts))

            for text, label_index in zip(group, scores.argmax(dim=1).tolist()):
                predictions[text] = labels[label_index]

    return [predictions[text] for text in texts]


def predict_label(text, model, tokenizer, labels):
    return predict_labels([text], model, tokenizer, labels)[0]


def predict_emotion(text, model, tokenizer):
    return predict_label(text, model, tokenizer, EMOTION_LABELS)


def read_chat_text(uploaded_file):
    data = uploaded_file.getvalue()
    if uploaded_file.name.lower().endswith(".zip"):
        with zipfile.ZipFile(BytesIO(data)) as archive:
            text_files = [
                entry for entry in archive.infolist()
                if not entry.is_dir()
                and entry.filename.lower().endswith(".txt")
                and "__MACOSX" not in entry.filename.split("/")
            ]
            preferred = [
                entry for entry in text_files
                if Path(entry.filename).name.lower() == "_chat.txt"
                or Path(entry.filename).name.lower().startswith("whatsapp chat")
            ]
            candidates = preferred or text_files
            if len(candidates) != 1:
                raise ValueError("The ZIP must contain one identifiable WhatsApp chat text file.")
            data = archive.read(candidates[0])

    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16")
    return data.decode("utf-8-sig")


def infer_date_order(headers):
    day_first = False
    month_first = False
    for header in headers:
        first, second, _ = re.split(r"[./-]", header.group("date"))
        if len(first) == 4:
            continue
        if int(first) > 12:
            day_first = True
        elif int(second) > 12:
            month_first = True
    return "month-first" if month_first and not day_first else "day-first"


def parse_timestamp(date, time, date_order):
    first, second, third = re.split(r"[./-]", date)
    if len(first) == 4:
        date_format = "%Y/%m/%d"
    else:
        year_format = "%Y" if len(third) == 4 else "%y"
        date_format = ("%m/%d/" if date_order == "month-first" else "%d/%m/") + year_format

    time = time.upper().replace(".", "")
    time = re.sub(r"\s+", " ", time).strip()
    has_meridiem = time.endswith(("AM", "PM"))
    if has_meridiem:
        time = time[:-2].strip() + " " + time[-2:]
    time_format = "%I:%M" if has_meridiem else "%H:%M"
    if time.count(":") == 2:
        time_format += ":%S"
    if has_meridiem:
        time_format += " %p"
    return datetime.strptime(f"{first}/{second}/{third} {time}", f"{date_format} {time_format}")


def load_chat(uploaded_file, date_order="auto"):
    lines = read_chat_text(uploaded_file).splitlines()
    headers = [CHAT_HEADER.match(line.lstrip(INVISIBLE_MARKS)) for line in lines]
    if date_order == "auto":
        date_order = infer_date_order(header for header in headers if header)

    messages = []
    current = None
    for line, header in zip(lines, headers):
        if header:
            current = None
            sender, separator, message = header.group("body").partition(": ")
            sender = sender.strip(INVISIBLE_MARKS + " ")
            if not separator or not sender:
                continue
            try:
                timestamp = parse_timestamp(header.group("date"), header.group("time"), date_order)
            except ValueError:
                continue
            current = [timestamp, sender, message]
            messages.append(current)
        elif current is not None:
            current[2] += "\n" + line

    chat_df = pd.DataFrame(messages, columns=["timestamp", "sender", "message"])
    chat_df["timestamp"] = pd.to_datetime(chat_df["timestamp"])
    return chat_df.sort_values("timestamp", kind="stable").reset_index(drop=True)


def build_dialogues(chat_df):
    messages = chat_df["message"].str.strip(INVISIBLE_MARKS + " \n\r\t")
    chat_df = chat_df.loc[messages.ne("") & ~messages.str.fullmatch(MEDIA_PLACEHOLDER, na=False)].copy()
    months = chat_df["timestamp"].dt.to_period("M")
    chat_df["dialogue_block"] = (
        chat_df["sender"].ne(chat_df["sender"].shift()) | months.ne(months.shift())
    ).cumsum()
    dialogues = chat_df.groupby("dialogue_block").agg(
        timestamp=("timestamp", "first"),
        end_timestamp=("timestamp", "last"),
        sender=("sender", "first"),
        message=("message", " ".join),
    ).reset_index(drop=True)
    dialogues["month_year"] = dialogues["timestamp"].dt.to_period("M").astype(str)
    dialogues["reply_time"] = (
        dialogues["timestamp"] - dialogues["end_timestamp"].shift()
    ).dt.total_seconds().div(60)
    dialogues.loc[dialogues["sender"].eq(dialogues["sender"].shift()), "reply_time"] = float("nan")
    return dialogues


def analyze_dialogues(dialogue_df, models, progress=None):
    sentiment_model, sentiment_tokenizer, emotion_model, emotion_tokenizer = models
    dialogue_df = dialogue_df.copy()
    dialogue_df["clean_message"] = dialogue_df["message"]
    dialogue_df["emoji_sentiment"] = dialogue_df["clean_message"].map(get_emoji_score)
    sentiment_values = {"positive": 1, "neutral": 0, "negative": -1}
    texts = dialogue_df["clean_message"].tolist()
    sentiment_labels = predict_labels(
        texts, sentiment_model, sentiment_tokenizer, SENTIMENT_LABELS,
        progress=(lambda done, total: progress("Sentiment", done, total)) if progress else None,
    )
    dialogue_df["roberta_sentiment"] = [sentiment_values[label] for label in sentiment_labels]
    dialogue_df["final_sentiment"] = (
        dialogue_df["emoji_sentiment"] + dialogue_df["roberta_sentiment"]
    ) / 2
    dialogue_df["emotion"] = predict_labels(
        texts, emotion_model, emotion_tokenizer, EMOTION_LABELS,
        progress=(lambda done, total: progress("Emotion", done, total)) if progress else None,
    )
    return dialogue_df


def filter_months(dialogue_df):
    dialogue_counts = dialogue_df.groupby("month_year").size()
    valid_months = dialogue_counts[dialogue_counts >= MIN_MONTHLY_DIALOGUES].index
    return dialogue_df[dialogue_df["month_year"].isin(valid_months)].copy()


def generate_full_summary(dialogue_df):
    if dialogue_df.empty:
        return "No dialogues are available to summarize."

    summaries = []
    for sender, sender_df in dialogue_df.groupby("sender", sort=False):
        emotion_counts = sender_df.groupby(["month_year", "emotion"]).size()
        peak_month, peak_emotion = emotion_counts.idxmax()
        monthly_sentiment = sender_df.groupby("month_year")["final_sentiment"].mean()
        high_month = monthly_sentiment.idxmax()
        low_month = monthly_sentiment.idxmin()
        peak_hour = sender_df["timestamp"].dt.hour.value_counts().idxmax()
        avg_reply = sender_df["reply_time"].mean()
        avg_reply_text = f"{avg_reply:.1f} mins" if pd.notna(avg_reply) else "N/A"

        summaries.append(
            f"{sender}'s emotion peaked in {peak_emotion} during {peak_month}. "
            f"Highest sentiment was in {high_month} (score: {monthly_sentiment[high_month]:.2f}). "
            f"Lowest sentiment was in {low_month} (score: {monthly_sentiment[low_month]:.2f}). "
            f"Avg reply time: {avg_reply_text}, most active around {peak_hour}:00."
        )

    overall_sentiment = dialogue_df.groupby("month_year")["final_sentiment"].mean()
    if len(overall_sentiment) == 1:
        overall_sentence = f"Only {overall_sentiment.index[0]} is available for sentiment analysis."
        relationship_insight = "A monthly sentiment trend requires at least two months of data."
    else:
        change = overall_sentiment.iloc[-1] - overall_sentiment.iloc[0]
        if change > 0:
            trend = "positive"
            relationship_insight = "Relationship is improving and becoming closer."
        elif change < 0:
            trend = "negative"
            relationship_insight = "Relationship might need attention to restore positivity."
        else:
            trend = "stable"
            relationship_insight = "Average sentiment remained stable across the period."
        overall_sentence = (
            f"Overall sentiment trend ({overall_sentiment.index[0]} to "
            f"{overall_sentiment.index[-1]}): {trend}."
        )
    return "\n\n".join(summaries + [overall_sentence, relationship_insight])


def render_analysis(uploaded_file, date_order):
    st.header("Your conversation insights")
    try:
        chat_df = load_chat(uploaded_file, date_order)
    except (ValueError, OSError, RuntimeError, zipfile.BadZipFile) as exc:
        st.error(f"Could not read the chat. {exc}")
        return

    if chat_df.empty:
        st.warning("No WhatsApp messages were found. Check the export and date format.")
        return
    st.success("Chat loaded successfully!")

    dialogue_df = build_dialogues(chat_df)
    if dialogue_df.empty:
        st.warning("No text messages are available after removing media placeholders.")
        return

    messages, participants, dialogues, months = st.columns(4)
    messages.metric("Messages", f"{len(chat_df):,}")
    participants.metric("Participants", chat_df["sender"].nunique())
    dialogues.metric("Dialogue blocks", f"{len(dialogue_df):,}")
    months.metric("Months", dialogue_df["month_year"].nunique())

    # Only qualifying months contribute to the displayed results, so avoid
    # running expensive inference for dialogues that will be filtered out.
    filtered_df = filter_months(dialogue_df)
    if filtered_df.empty:
        st.info("No month contains 20 dialogues, so all available dialogues are shown.")
        filtered_df = dialogue_df
        trend_suffix = "(all dialogues)"
    else:
        trend_suffix = "(≥20 dialogues/month)"
        excluded_senders = dialogue_df.loc[
            ~dialogue_df["sender"].isin(filtered_df["sender"]), "sender"
        ].unique()
        if len(excluded_senders):
            st.info("No qualifying monthly dialogues for " + ", ".join(excluded_senders) + ".")

    analysis_key = (sha256(uploaded_file.getvalue()).hexdigest(), date_order)
    cached_analysis = st.session_state.get("last_chat_analysis")
    if cached_analysis is not None and cached_analysis[0] == analysis_key:
        filtered_df = cached_analysis[1]
        st.caption("Using the completed analysis from this session.")
    else:
        started = time.monotonic()
        progress_bar = st.progress(0.0, text="Waiting for AI analysis...")

        def update_progress(stage, completed, total):
            fraction = (completed / total + (1 if stage == "Emotion" else 0)) / 2
            elapsed = time.monotonic() - started
            remaining_text = ""
            if fraction >= 0.05 and elapsed >= 5 and fraction < 1:
                remaining = round(elapsed * (1 - fraction) / fraction)
                minutes, seconds = divmod(remaining, 60)
                remaining_text = f" · about {minutes}m {seconds:02d}s remaining"
            progress_bar.progress(
                fraction,
                text=f"{stage} analysis · {completed:,} / {total:,} unique text blocks"
                     f" · {fraction:.0%} complete{remaining_text}",
            )

        try:
            with inference_lock():
                started = time.monotonic()
                progress_bar.progress(0.0, text="Loading AI models...")
                filtered_df = analyze_dialogues(filtered_df, load_models(), update_progress)
        except (OSError, RuntimeError, ValueError) as exc:
            st.error(f"Could not analyze the chat. {exc}")
            return
        finally:
            progress_bar.empty()

        st.session_state["last_chat_analysis"] = (analysis_key, filtered_df)
        elapsed = time.monotonic() - started
        minutes, seconds = divmod(round(elapsed), 60)
        st.caption(f"AI analysis completed in {minutes}m {seconds:02d}s.")

    with st.container(key="summary_panel"):
        st.subheader("Emotional & Behavioral Summary")
        st.write(generate_full_summary(filtered_df))

    import matplotlib.pyplot as plt
    import seaborn as sns

    with st.container(key="sentiment_panel"):
        st.subheader(f"Sentiment Trend {trend_suffix}")
        sentiment_trend = filtered_df.groupby(["month_year", "sender"])["final_sentiment"].mean().reset_index()
        fig, ax = plt.subplots(figsize=(12, 4.5), layout="constrained")
        sns.lineplot(
            data=sentiment_trend, x="month_year", y="final_sentiment",
            hue="sender", marker="o", ax=ax, palette="deep",
        )
        ax.set(xlabel="Month", ylabel="Average sentiment")
        ax.tick_params(axis="x", rotation=45)
        ax.grid(axis="y", color="#dce5db", alpha=0.8)
        sns.despine(ax=ax)
        st.pyplot(fig, width=1100)
        plt.close(fig)

    with st.container(key="emotion_panel"):
        st.subheader(f"Emotion Trends {trend_suffix}")
        emotion_trend = filtered_df.groupby(["month_year", "emotion"]).size().reset_index(name="count")
        fig2, ax2 = plt.subplots(figsize=(12, 4.5), layout="constrained")
        sns.lineplot(
            data=emotion_trend, x="month_year", y="count", hue="emotion",
            marker="o", ax=ax2,
            palette={"anger": "#bf6a58", "joy": "#d0a14b", "optimism": "#328266", "sadness": "#6580ac"},
        )
        ax2.set(xlabel="Month", ylabel="Dialogue count")
        ax2.tick_params(axis="x", rotation=45)
        ax2.grid(axis="y", color="#dce5db", alpha=0.8)
        sns.despine(ax=ax2)
        st.pyplot(fig2, width=1100)
        plt.close(fig2)


def main():
    st.set_page_config(
        page_title="WhatsApp Relationship Analyzer",
        page_icon="💬",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    render_home()
    uploaded_file, date_order = render_upload()
    if uploaded_file is not None:
        with st.container(key="analysis_results"):
            render_analysis(uploaded_file, date_order)
    render_about()


if __name__ == "__main__":
    main()

