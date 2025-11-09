import streamlit as st


PAGE_TITLE = "GenAI Studio – Week 3 Toolkit"
PAGE_ICON = "🧰"
LAYOUT = "wide"


def configure_page() -> None:
    st.set_page_config(page_title=PAGE_TITLE, page_icon=PAGE_ICON, layout=LAYOUT)


def render_header() -> None:
    st.title("🧰 GenAI Studio – Week 3 Toolkit")
    st.caption("News insights, video understanding, and voice-first knowledge interactions in one workspace.")

    st.markdown(
        """
        Welcome to the Week 3 multi-tool playground. Pick a tool from the sidebar navigation to get started:

        - **News Summarizer** distills long-form articles in seconds.
        - **YouTube Summarizer** downloads, transcribes, and analyzes any public video.
        - **Voice Assistant** builds a private knowledge base and answers through natural speech.
        """
    )


def render_feature_cards() -> None:
    st.subheader("Explore the Toolkit")
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("### 📰 News Summarizer")
        st.markdown(
            """
            - Hybrid OpenAI / Ollama LLM support  
            - Detailed or concise summaries  
            - Automatic article metadata extraction
            """
        )
        st.page_link(
            page="pages/News_Summarizer.py", label="Open Page", icon="📰"
        )

    with col2:
        st.markdown("### 🎥 YouTube Summarizer")
        st.markdown(
            """
            - Downloads audio with `yt-dlp`  
            - Whisper-powered transcription  
            - Vector search and conversational Q&A
            """
        )
        st.page_link(
            page="pages/YouTube_Summarizer.py", label="Open Page", icon="🎥"
        )

    with col3:
        st.markdown("### 🎙️ Voice Assistant")
        st.markdown(
            """
            - Upload PDFs, Markdown, or text files  
            - Conversational retrieval with memory  
            - ElevenLabs text-to-speech responses
            """
        )
        st.page_link(
            page="pages/Voice_Assistant.py", label="Open Page", icon="🎙️"
        )


def render_getting_started() -> None:
    st.subheader("Getting Started")
    st.info(
        "Use the sidebar to navigate between pages. Each tool provides its own model selectors and "
        "API key overrides—environment variables remain the fallback."
    )
    st.markdown(
        """
        **Recommended setup**
        1. Ensure local Ollama models are available if you plan to use them.
        2. Keep your OpenAI and ElevenLabs keys handy for quick overrides.
        3. Start with the News Summarizer to validate your API configuration before exploring the other tools.
        """
    )


def main() -> None:
    configure_page()
    render_header()
    st.markdown("---")
    render_feature_cards()
    st.markdown("---")
    render_getting_started()


if __name__ == "__main__":
    main()

