# Social Media Sentiment Analyzer

A Streamlit application that turns exported WhatsApp conversations into insights about sentiment, emotions, and communication habits. It supports individual and group chats, including conversations written in English and Hinglish.

## Live demo

[Open the Social Media Sentiment Analyzer](https://social-media-sentiment-analyzer-aditya.streamlit.app/)

## Features

- Upload WhatsApp chat exports in `.txt` or `.zip` format from Android or iOS.
- Analyze positive, negative, and neutral sentiment and four emotion categories.
- Explore monthly sentiment and emotion trends, participant summaries, reply times, and active hours.
- Process long conversations using batched inference, with progress updates and session-based result caching.
- Use a responsive, streamlined interface.

## AI models

| Task | Hugging Face model |
| --- | --- |
| Sentiment analysis | [pascalrai/hinglish-twitter-roberta-base-sentiment](https://huggingface.co/pascalrai/hinglish-twitter-roberta-base-sentiment) |
| Emotion recognition | [cardiffnlp/twitter-roberta-base-emotion](https://huggingface.co/cardiffnlp/twitter-roberta-base-emotion) |

The app uses the original pre-trained models with CPU PyTorch. Long dialogue blocks are split into token windows and their predictions are combined.

## Run locally

Python 3.12 is recommended.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

Open [http://localhost:8501](http://localhost:8501). Export a WhatsApp chat without media, upload the file, and explore the results.

The first analysis downloads approximately 1 GB of model weights. Processing time depends on the size of the conversation and available CPU resources.

## Project structure

```text
social-media-sentiment-analyzer/
├── streamlit_app.py       # Chat parsing, inference, summaries, and charts
├── home_ui.py             # Landing page and upload interface
├── assets/
│   └── home.css          # Responsive styling
├── .streamlit/
│   └── config.toml       # Streamlit theme and server settings
├── requirements.txt
└── README.md
```

## Privacy and limitations

Chat uploads and completed analyses are held in session memory on the server hosting the application. The app performs model inference on that server without sending chat text to external inference APIs. When running locally, the server is your own computer. AI predictions are estimates of the tone expressed in messages and benefit from personal context.
