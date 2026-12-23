from pathlib import Path

import streamlit as st


ASSETS = Path(__file__).resolve().parent / "assets"


def render_home():
    st.html(ASSETS / "home.css")
    st.html("""
        <div class="home-nav">
            <div class="brand">
                <span class="brand-mark" aria-hidden="true"><span></span></span>
                <span>WhatsApp <strong>Relationship Analyzer</strong></span>
            </div>
            <nav aria-label="Page navigation">
                <a href="#discover">What you'll discover</a>
                <a href="#how-it-works">How it works</a>
            </nav>
        </div>
        <section class="home-hero" aria-labelledby="hero-title">
            <div class="hero-copy">
                <h1 id="hero-title">Every chat tells<br>a <em>story.</em></h1>
                <p>Understand the emotions, sentiment, and communication patterns in your
                   WhatsApp conversations, with AI-powered insights that help you reflect on
                   your connections over time.</p>
                <a class="hero-action" href="#upload">Analyze your chat <span aria-hidden="true">↗</span></a>
                <div class="hero-note"><span class="status-dot" aria-hidden="true"></span>
                    Session-based AI analysis</div>
            </div>
            <div class="hero-visual" aria-label="Example chat and AI insights">
                <div class="preview-header">
                    <span>Conversation insights</span>
                    <span class="example-tag">Example</span>
                </div>
                <div class="preview-chat">
                    <div class="preview-avatar" aria-hidden="true">A</div>
                    <div class="preview-message">I really enjoyed our time today.</div>
                </div>
                <div class="preview-chat outgoing">
                    <div class="preview-message">Me too! Let's do it again. 😊</div>
                    <div class="preview-avatar second-avatar" aria-hidden="true">B</div>
                </div>
                <div class="preview-insights">
                    <div class="preview-result">
                        <span>Sentiment</span>
                        <strong>Positive <span aria-hidden="true">↗</span></strong>
                    </div>
                    <div class="preview-result">
                        <span>Emotion</span>
                        <strong>Joy <span aria-hidden="true">♡</span></strong>
                    </div>
                </div>
                <div class="preview-trend">
                    <div>
                        <span>Conversation tone</span>
                        <strong>Over time</strong>
                    </div>
                    <div class="preview-bars" aria-hidden="true">
                        <i></i><i></i><i></i><i></i><i></i><i></i><i></i><i></i>
                    </div>
                </div>
            </div>
        </section>
    """)


def render_upload():
    date_options = {
        "Auto (day-first if ambiguous)": "auto",
        "Day/month/year": "day-first",
        "Month/day/year": "month-first",
    }
    date_order = "auto"
    with st.container(key="upload_panel"):
        left, right = st.columns([1, 1.15], gap="large", vertical_alignment="center")
        with left:
            st.html("""
                <div id="upload" class="upload-copy">
                    <h2>Ready to explore your chats?</h2>
                    <p>Upload a WhatsApp chat export from Android or iPhone. The app analyzes
                       your conversation using two AI models.</p>
                    <a href="#how-it-works">How to export your chat <span aria-hidden="true">↓</span></a>
                </div>
            """)
        with right:
            uploaded_file = st.file_uploader(
                "Upload WhatsApp Chat (.zip/.txt)",
                type=["zip", "txt"],
                key="chat_upload",
                label_visibility="collapsed",
            )
            if uploaded_file is not None:
                date_choice = st.selectbox("Chat date format", list(date_options))
                date_order = date_options[date_choice]
    return uploaded_file, date_order


def render_about():
    st.html("""
        <section id="discover" class="home-section" aria-labelledby="discover-title">
            <div class="section-heading">
                <h2 id="discover-title">See your conversations in a new light.</h2>
                <p>Explore three different perspectives on your connection.</p>
            </div>
            <div class="feature-grid">
                <article class="feature-card">
                    <span class="feature-icon sentiment-icon" aria-hidden="true">↗</span>
                    <h3>Sentiment trends</h3>
                    <p>Explore changes in positive, negative, and neutral tone over time,
                       with monthly charts for each participant.</p>
                </article>
                <article class="feature-card">
                    <span class="feature-icon emotion-icon" aria-hidden="true">♡</span>
                    <h3>Emotional patterns</h3>
                    <p>Discover how joy, sadness, optimism, and anger appear throughout
                       your conversations.</p>
                </article>
                <article class="feature-card">
                    <span class="feature-icon habits-icon" aria-hidden="true">◷</span>
                    <h3>Communication habits</h3>
                    <p>Understand reply times, active hours, and meaningful shifts in how
                       you communicate.</p>
                </article>
            </div>
        </section>
        <section id="how-it-works" class="home-section steps-section" aria-labelledby="steps-title">
            <div class="section-heading">
                <h2 id="steps-title">From messages to insights.</h2>
                <p>Get started in three simple steps.</p>
            </div>
            <div class="steps-grid">
                <article class="step">
                    <span class="step-number">1</span>
                    <div><h3>Export a chat</h3>
                        <p>Open a conversation in WhatsApp and choose Export chat from the chat menu or info screen.</p>
                    </div>
                </article>
                <article class="step">
                    <span class="step-number">2</span>
                    <div><h3>Upload your file</h3>
                        <p>Choose the exported .txt or .zip file above. An export without media works best.</p>
                    </div>
                </article>
                <article class="step">
                    <span class="step-number">3</span>
                    <div><h3>Discover your insights</h3>
                        <p>Read your personalized summary and explore sentiment and emotion charts.</p>
                    </div>
                </article>
            </div>
            <a class="text-action" href="#upload">Start analyzing a conversation <span aria-hidden="true">↑</span></a>
        </section>
        <div class="privacy-note">
            <span class="privacy-icon" aria-hidden="true"><i></i></span>
            <div>
                <strong>Your conversations are personal.</strong>
                <p>Chats are processed on the server running this app and kept in your session
                   memory. Message text is analyzed by the app's models without external inference
                   APIs. Insights are estimates of expressed tone, and personal context matters.</p>
            </div>
        </div>
        <footer class="home-footer">
            <span>WhatsApp Relationship Analyzer</span>
        </footer>
    """)
