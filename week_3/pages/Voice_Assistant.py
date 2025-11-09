import os
import tempfile
from pathlib import Path

import streamlit as st

from voice_assis import DocumentProcessor, VoiceAssistantRAG


VOICE_MODELS = ["gpt-4o-mini", "gpt-4o"]

PERSIST_DIRECTORY = Path("voice_knowledge_base")


def resolve_openai_key(input_value: str | None) -> str | None:
    return input_value or os.getenv("OPENAI_API_KEY")


def resolve_elevenlabs_key(input_value: str | None) -> str | None:
    return input_value or os.getenv("ELEVEN_LABS_API_KEY")


def ensure_openai_key(key: str | None) -> None:
    if not key:
        raise ValueError("OpenAI API key is required for embeddings, transcription, and LLM responses.")
    os.environ["OPENAI_API_KEY"] = key


def ensure_elevenlabs_key(key: str | None) -> None:
    if not key:
        raise ValueError("ElevenLabs API key is required for voice generation.")

def load_available_voices(elevenlabs_key: str | None) -> list[str]:
    """Load available voices from ElevenLabs API and cache them in session state."""
    if not elevenlabs_key:
        return []
    
    # Check if voices are already loaded for this key
    cached_key = st.session_state.get("voices_api_key")
    if cached_key == elevenlabs_key and "available_voices" in st.session_state:
        return st.session_state.available_voices
    
    # Load voices from ElevenLabs
    try:
        from voice_assis import VoiceGenerator
        voice_gen = VoiceGenerator(elevenlabs_key)
        voice_gen.load_voices()
        print(voice_gen.voices)
        # Get voice names (values) instead of IDs (keys)
        voices = list(voice_gen.voices.values())
        
        # Cache the voices and the key used to fetch them
        st.session_state.available_voices = voices
        st.session_state.voices_api_key = elevenlabs_key
        return voices
    except Exception as e:
        st.sidebar.warning(f"Could not load voices: {str(e)}")
        return []


def render_sidebar() -> dict:
    with st.sidebar:
        st.header("Configuration")

        openai_input = st.text_input(
            "OpenAI API Key",
            type="password",
            placeholder="sk-...",
            help="Required for embeddings, transcription, and LLM responses.",
        )
        openai_key = resolve_openai_key(openai_input)
        st.caption("✅ OpenAI key ready" if openai_key else "⚠️ Add an OpenAI key to enable processing.")

        elevenlabs_input = st.text_input(
            "ElevenLabs API Key",
            type="password",
            placeholder="elevenlabs_...",
            help="Required for generating spoken responses.",
        )
        elevenlabs_key = resolve_elevenlabs_key(elevenlabs_input)
        st.caption("✅ ElevenLabs key ready" if elevenlabs_key else "⚠️ Add an ElevenLabs key for audio playback.")

        model_choice = st.selectbox("LLM Model", VOICE_MODELS, help="Fine-tune response depth and latency.")
        
        # Load available voices when we have an ElevenLabs key
        available_voices = load_available_voices(elevenlabs_key)
        if available_voices:
            voice_choice = st.selectbox("Voice", available_voices, index=0)
        else:
            st.info("Voice selection will be available after ElevenLabs key is provided.")
            voice_choice = None
        
        duration = st.slider("Recording Duration (seconds)", min_value=1, max_value=10, value=5)

        if st.button("Clear Knowledge Base", use_container_width=True):
            for key in (
                "voice_vector_store",
                "voice_chunk_count",
                "voice_history",
                "voice_audio",
                "voice_assistant",
                "voice_assistant_key",
                "available_voices",
                "voices_api_key",
            ):
                st.session_state.pop(key, None)
            st.success("Cleared stored knowledge base and history.")
            st.rerun()

    return {
        "openai_key": openai_key,
        "elevenlabs_key": elevenlabs_key,
        "model_choice": model_choice,
        "voice_choice": voice_choice,
        "duration": duration,
    }


def process_documents(files, openai_key: str | None) -> None:
    try:
        ensure_openai_key(openai_key)
    except ValueError as exc:
        st.error(str(exc))
        return

    with st.spinner("Processing documents..."):
        processor = DocumentProcessor()

        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            for file in files:
                destination = temp_path / file.name
                destination.write_bytes(file.getbuffer())

            documents = processor.load_documents(temp_dir)
            if not documents:
                st.error("No supported documents found. Please upload PDF, TXT, or Markdown files.")
                return

            processed_docs = processor.process_documents(documents)
            vector_store = processor.create_vector_store(
                processed_docs,
                persist_directory=str(PERSIST_DIRECTORY),
            )

        st.session_state.voice_vector_store = vector_store
        st.session_state.voice_chunk_count = len(processed_docs)
        st.session_state.voice_history = []
        st.success(f"Knowledge base ready with {len(processed_docs)} content chunks.")


def build_voice_assistant(elevenlabs_key: str | None, openai_key: str | None, model_choice: str) -> VoiceAssistantRAG:
    ensure_openai_key(openai_key)
    ensure_elevenlabs_key(elevenlabs_key)

    assistant = VoiceAssistantRAG(elevenlabs_key)
    assistant.voice_generator.load_voices()

    if model_choice != "gpt-4o-mini":
        from langchain_openai import ChatOpenAI

        assistant.llm = ChatOpenAI(model_name=model_choice, temperature=0)
    return assistant


def get_voice_assistant(config: dict) -> VoiceAssistantRAG | None:
    cache_key = (config["elevenlabs_key"], config["model_choice"])
    assistant = st.session_state.get("voice_assistant")
    assistant_key = st.session_state.get("voice_assistant_key")

    if assistant and assistant_key == cache_key:
        return assistant

    try:
        assistant = build_voice_assistant(
            config["elevenlabs_key"],
            config["openai_key"],
            config["model_choice"],
        )
    except Exception as exc:
        st.error(str(exc))
        return None

    st.session_state.voice_assistant = assistant
    st.session_state.voice_assistant_key = cache_key
    return assistant


def handle_recording(assistant: VoiceAssistantRAG, duration: int) -> None:
    with st.spinner(f"Recording for {duration} seconds..."):
        audio_array = assistant.record_audio(duration)
    st.session_state.voice_audio = audio_array
    st.success("Recording captured.")


def handle_processing(assistant: VoiceAssistantRAG, voice_choice: str) -> None:
    if "voice_audio" not in st.session_state:
        st.error("Please record audio before processing.")
        return

    assistant.setup_vector_store(st.session_state.voice_vector_store)

    with st.spinner("Transcribing audio..."):
        transcript = assistant.transcribe_audio(st.session_state.voice_audio)

    with st.spinner("Generating response..."):
        response = assistant.generate_response(transcript)

    st.session_state.voice_history = st.session_state.get("voice_history", [])
    st.session_state.voice_history.append((transcript, response))

    with st.spinner("Converting to speech..."):
        audio_file = assistant.text_to_speech(response, voice_choice)

    st.write("**You said:**")
    st.info(transcript)
    st.write("**Assistant:**")
    st.success(response)

    if audio_file:
        st.audio(audio_file)
        Path(audio_file).unlink(missing_ok=True)
    else:
        st.warning("Voice response unavailable. Check ElevenLabs credentials.")


def render_voice_history() -> None:
    history = st.session_state.get("voice_history") or []
    if not history:
        return

    st.subheader("Conversation History")
    for query, answer in reversed(history):
        st.markdown(f"**You:** {query}")
        st.markdown(f"**Assistant:** {answer}")
        st.markdown("---")


def main() -> None:
    st.title("🎙️ Voice Assistant RAG")
    st.write("Upload reference materials, then converse using your voice with spoken responses powered by ElevenLabs.")

    config = render_sidebar()

    st.markdown("### 1. Knowledge Base Setup")
    st.write("Upload documents to ground the assistant in your custom knowledge base.")

    uploaded_files = st.file_uploader(
        "Upload files",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True,
        help="Supported types: PDF, plain text, Markdown.",
    )

    if st.button("Process Documents", key="process_documents", use_container_width=True):
        if not uploaded_files:
            st.error("Add at least one document to create a knowledge base.")
        else:
            process_documents(uploaded_files, config["openai_key"])

    if st.session_state.get("voice_vector_store"):
        chunk_count = st.session_state.get("voice_chunk_count", 0)
        st.success(f"Knowledge base ready with {chunk_count} chunks.")
    else:
        st.info("Knowledge base not ready yet. Upload and process documents to continue.")

    st.markdown("---")
    st.markdown("### 2. Voice Interaction")

    if not st.session_state.get("voice_vector_store"):
        st.warning("Complete the knowledge base setup before using the voice assistant.")
        return

    assistant = get_voice_assistant(config)
    if not assistant:
        return

    col1, col2 = st.columns(2)

    with col1:
        if st.button("Start Recording", use_container_width=True):
            handle_recording(assistant, config["duration"])

    with col2:
        if st.button("Process Recording", type="primary", use_container_width=True):
            handle_processing(assistant, config["voice_choice"])

    render_voice_history()


if __name__ == "__main__":
    main()

