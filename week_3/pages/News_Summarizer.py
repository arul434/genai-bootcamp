import os
from urllib.parse import urlparse

import streamlit as st

from news_summarizer import NewsArticleSummarizer
from utils.ollama import list_local_models


OPENAI_MODELS = ["gpt-4o-mini", "gpt-4o", "gpt-4o-extended", "gpt-4-turbo"]
DEFAULT_OLLAMA_MODELS = [
    "llama3.2:latest"
]


def get_api_key(input_value: str | None) -> str | None:
    """Return API key from UI override or environment variable."""
    return input_value or os.getenv("OPENAI_API_KEY")


def validate_url(url: str) -> bool:
    """Basic validation to ensure URL contains scheme and netloc."""
    if not url:
        return False
    parsed = urlparse(url)
    return all([parsed.scheme in {"http", "https"}, parsed.netloc])


@st.cache_resource(show_spinner=False)
def load_summarizer(provider: str, model_name: str, api_key: str | None) -> NewsArticleSummarizer:
    model_type = "openai" if provider == "OpenAI" else "ollama"
    kwargs = {"model_type": model_type, "model_name": model_name}
    if model_type == "openai":
        kwargs["api_key"] = api_key
    return NewsArticleSummarizer(**kwargs)


@st.cache_data(show_spinner=False)
def get_local_ollama_models() -> list[str]:
    return list_local_models()


def render_sidebar() -> dict:
    with st.sidebar:
        st.header("Configuration")

        provider = st.radio("Model Provider", ["OpenAI", "Ollama"], index=0)

        openai_key_input = st.text_input(
            "OpenAI API Key",
            type="password",
            placeholder="sk-...",
            help="Overrides the OPENAI_API_KEY environment variable when provided.",
            disabled=provider != "OpenAI",
        )

        resolved_key = get_api_key(openai_key_input)
        if provider == "OpenAI":
            if resolved_key:
                st.caption("✅ OpenAI key ready")
            else:
                st.caption("⚠️ Provide an OpenAI API key to use OpenAI models.")
        else:
            st.caption("ℹ️ Ollama requires the local service to be running (`ollama serve`).")

        if provider == "Ollama":
            ollama_models = get_local_ollama_models()
            if ollama_models:
                st.caption(f"✅ Detected {len(ollama_models)} local Ollama model(s).")
            else:
                st.caption("⚠️ No local Ollama models detected. Showing common defaults.")
            model_options = ollama_models or DEFAULT_OLLAMA_MODELS
        else:
            model_options = OPENAI_MODELS

        model_name = st.selectbox("Model", model_options)

        summary_type = st.radio(
            "Summary Style",
            ["detailed", "concise"],
            index=0,
            help="Choose between a detailed or concise output.",
        )

        if st.button("Clear Results", use_container_width=True):
            st.session_state.pop("news_summary", None)
            st.session_state.pop("news_metadata", None)
            st.session_state.pop("news_error", None)

    return {
        "provider": provider,
        "openai_key": resolved_key,
        "model_name": model_name,
        "summary_type": summary_type,
    }


def summarize_article(url: str, provider: str, model_name: str, summary_type: str, api_key: str | None) -> None:
    try:
        if provider == "OpenAI" and not api_key:
            raise ValueError("OpenAI API key is required for the selected provider.")

        summarizer = load_summarizer(provider, model_name, api_key)
        result = summarizer.summarize(url, summary_type=summary_type)

        if "error" in result:
            raise RuntimeError(result["error"])

        summary_field = result.get("summary")
        if isinstance(summary_field, dict):
            summary_text = summary_field.get("output_text", "")
        else:
            summary_text = summary_field or ""

        st.session_state.news_summary = summary_text.strip()
        st.session_state.news_metadata = {
            "title": result.get("title"),
            "authors": result.get("authors"),
            "publish_date": result.get("publish_date"),
            "model_info": result.get("model_info"),
            "url": result.get("url"),
        }
        st.session_state.pop("news_error", None)
    except Exception as exc:
        st.session_state.news_error = str(exc)
        st.session_state.pop("news_summary", None)
        st.session_state.pop("news_metadata", None)


def render_results() -> None:
    if error := st.session_state.get("news_error"):
        st.error(error)
        return

    summary = st.session_state.get("news_summary")
    metadata = st.session_state.get("news_metadata") or {}

    if not summary:
        st.info("Summaries will appear here once generated.")
        return

    title = metadata.get("title") or "Untitled Article"
    st.subheader(title)

    meta_cols = st.columns(3)

    with meta_cols[0]:
        authors = metadata.get("authors") or []
        st.caption(f"👤 Authors: {', '.join(authors) if authors else 'Unknown'}")

    with meta_cols[1]:
        publish_date = metadata.get("publish_date")
        display_date = publish_date.strftime("%Y-%m-%d") if hasattr(publish_date, "strftime") else "Unknown"
        st.caption(f"📅 Published: {display_date}")

    with meta_cols[2]:
        model_info = metadata.get("model_info") or {}
        model_desc = f"{model_info.get('type', '').title()} · {model_info.get('name', 'n/a')}"
        st.caption(f"🤖 Model: {model_desc}")

    st.markdown("---")
    st.markdown(summary)
    st.markdown("---")
    st.caption(f"Source: {metadata.get('url')}")


def main() -> None:
    st.title("📰 News Summarizer")
    st.write("Generate detailed or concise article summaries using OpenAI or locally hosted Ollama models.")

    config = render_sidebar()

    url = st.text_input(
        "Article URL",
        placeholder="https://example.com/news/story",
    )

    col1, col2 = st.columns([1, 1])
    with col1:
        if st.button("Summarize Article", type="primary", use_container_width=True):
            if not validate_url(url):
                st.error("Please provide a valid article URL (include http/https).")
            else:
                with st.spinner("Summarizing article..."):
                    summarize_article(
                        url=url,
                        provider=config["provider"],
                        model_name=config["model_name"],
                        summary_type=config["summary_type"],
                        api_key=config["openai_key"],
                    )
    with col2:
        st.empty()

    st.markdown("---")
    render_results()


if __name__ == "__main__":
    main()

