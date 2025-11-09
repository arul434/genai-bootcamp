import os
from urllib.parse import urlparse

import streamlit as st

from yt_vid_summarizer import YoutubeVideoSummarizer
from utils.ollama import list_local_models


OPENAI_LLM_MODELS = ["gpt-4o-mini", "gpt-4o", "gpt-4"]
DEFAULT_OLLAMA_LLM_MODELS = ["llama3.2:latest"]
EMBEDDING_OPTIONS = ["openai", "chroma", "nomic"]


def get_openai_key(input_value: str | None) -> str | None:
    """Return OpenAI key from UI override or environment variable."""
    return input_value or os.getenv("OPENAI_API_KEY")


def ensure_openai_key_available(api_key: str | None, required: bool) -> str | None:
    """Validate and export OpenAI key to environment when required."""
    if required and not api_key:
        raise ValueError("OpenAI API key is required for the selected configuration.")
    if api_key:
        os.environ["OPENAI_API_KEY"] = api_key
    return api_key


def validate_url(url: str) -> bool:
    parsed = urlparse(url)
    return all([parsed.scheme in {"http", "https"}, parsed.netloc])


@st.cache_resource(show_spinner=False)
def load_summarizer(llm_type: str, llm_model_name: str, embedding_type: str) -> YoutubeVideoSummarizer:
    return YoutubeVideoSummarizer(
        llm_type=llm_type,
        llm_model_name=llm_model_name,
        embedding_type=embedding_type,
    )


@st.cache_data(show_spinner=False)
def get_local_ollama_models() -> list[str]:
    return list_local_models()


def render_sidebar() -> dict:
    with st.sidebar:
        st.header("Configuration")

        openai_input = st.text_input(
            "OpenAI API Key",
            type="password",
            placeholder="sk-...",
            help="Required for OpenAI models and embeddings. Overrides environment configuration.",
        )
        resolved_openai_key = get_openai_key(openai_input)
        if resolved_openai_key:
            st.caption("✅ OpenAI key ready")
        else:
            st.caption("ℹ️ Provide an OpenAI key to use OpenAI-based options.")

        provider = st.radio("LLM Provider", ["OpenAI", "Ollama"], index=0)
        if provider == "Ollama":
            ollama_models = get_local_ollama_models()
            if ollama_models:
                st.caption(f"✅ Detected {len(ollama_models)} local Ollama model(s).")
            else:
                st.caption("⚠️ No local Ollama models detected. Showing common defaults.")
            llm_models = ollama_models or DEFAULT_OLLAMA_LLM_MODELS
        else:
            llm_models = OPENAI_LLM_MODELS
        llm_model = st.selectbox("LLM Model", llm_models)

        embedding_type = st.selectbox(
            "Embedding Type",
            EMBEDDING_OPTIONS,
            format_func=lambda opt: opt.capitalize(),
            help="Embeddings power the vector database for question answering.",
        )

        if st.button("Clear Session", use_container_width=True):
            st.session_state.pop("yt_result", None)
            st.session_state.pop("yt_qa_chain", None)
            st.session_state.pop("yt_qa_history", None)
            st.session_state.pop("yt_error", None)

    return {
        "provider": provider,
        "llm_model": llm_model,
        "embedding_type": embedding_type,
        "openai_key": resolved_openai_key,
    }


def process_video(url: str, provider: str, llm_model: str, embedding_type: str, openai_key: str | None) -> None:
    try:
        requires_openai_key = provider == "OpenAI" or embedding_type == "openai"
        ensure_openai_key_available(openai_key, requires_openai_key)

        llm_type = "openai" if provider == "OpenAI" else "ollama"
        summarizer = load_summarizer(llm_type, llm_model, embedding_type)
        result = summarizer.process_video(url)

        if not result:
            raise RuntimeError("Processing failed. Check logs for more details.")

        summary_field = result.get("summary")
        summary_text = summary_field.get("output_text") if isinstance(summary_field, dict) else summary_field

        st.session_state.yt_result = {
            "title": result.get("title"),
            "summary": (summary_text or "").strip(),
            "transcript": result.get("full_transcript", "").strip(),
            "llm": {
                "provider": provider,
                "model": llm_model,
            },
            "embedding": embedding_type,
        }
        st.session_state.yt_qa_chain = result.get("qa_chain")
        st.session_state.yt_qa_history = []
        st.session_state.pop("yt_error", None)
    except Exception as exc:
        st.session_state.yt_error = str(exc)
        st.session_state.pop("yt_result", None)
        st.session_state.pop("yt_qa_chain", None)
        st.session_state.pop("yt_qa_history", None)


def render_summary_tab(payload: dict) -> None:
    st.subheader(payload.get("title") or "Video Summary")
    model_info = payload.get("llm", {})
    st.caption(
        f"🤖 Model: {model_info.get('provider')} · {model_info.get('model')} | 📚 Embeddings: {payload.get('embedding').capitalize()}"
    )
    st.markdown("---")
    st.markdown(payload.get("summary") or "No summary available.")


def render_qa_tab() -> None:
    qa_chain = st.session_state.get("yt_qa_chain")
    if qa_chain is None:
        st.warning("Process a video to enable question answering.")
        return

    prompt = st.text_input("Ask a question about the video content")
    if st.button("Submit Question", use_container_width=True):
        if not prompt.strip():
            st.error("Please enter a question.")
        else:
            with st.spinner("Searching the transcript..."):
                response = qa_chain.invoke({"question": prompt})
            answer = response.get("answer", "No answer available.")
            st.session_state.yt_qa_history.append((prompt, answer))

    if history := st.session_state.get("yt_qa_history"):
        st.markdown("#### Conversation History")
        for question, answer in reversed(history):
            st.write(f"**Q:** {question}")
            st.write(f"**A:** {answer}")
            st.write("---")


def render_transcript_tab(payload: dict) -> None:
    transcript = payload.get("transcript")
    if not transcript:
        st.info("Transcript will be available after processing a video.")
        return

    with st.expander("Full Transcript", expanded=False):
        st.text_area("Transcript", transcript, height=400)


def render_results() -> None:
    if error := st.session_state.get("yt_error"):
        st.error(error)
        return

    payload = st.session_state.get("yt_result")
    if not payload:
        st.info("Processed summaries and tools will appear here once ready.")
        return

    summary_tab, qa_tab, transcript_tab = st.tabs(["Summary", "Ask Questions", "Transcript"])

    with summary_tab:
        render_summary_tab(payload)
    with qa_tab:
        render_qa_tab()
    with transcript_tab:
        render_transcript_tab(payload)


def main() -> None:
    st.title("🎥 YouTube Summarizer")
    st.write("Download, transcribe, summarize, and query YouTube videos with hybrid LLM support.")

    config = render_sidebar()

    url = st.text_input(
        "YouTube URL",
        placeholder="https://www.youtube.com/watch?v=...",
        help="Processing may take several minutes for longer videos.",
    )

    if st.button("Process Video", type="primary", use_container_width=True):
        if not validate_url(url):
            st.error("Please provide a valid YouTube URL.")
        else:
            with st.spinner("Processing video — this may take a few minutes..."):
                process_video(
                    url=url,
                    provider=config["provider"],
                    llm_model=config["llm_model"],
                    embedding_type=config["embedding_type"],
                    openai_key=config["openai_key"],
                )

    st.markdown("---")
    render_results()


if __name__ == "__main__":
    main()

