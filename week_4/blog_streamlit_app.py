"""
AI Blog Generator - Streamlit Application
Multi-language blog generation powered by Groq LLM
"""
import os
import requests
import streamlit as st
from dotenv import load_dotenv
from langchain_groq import ChatGroq

from src.constants.languages import SupportedLanguages
from src.graphs.graph_builder import GraphBuilder

# Load environment variables
load_dotenv()


def fetch_groq_models(api_key: str) -> list[str]:
    """
    Fetch available models from Groq API.
    
    Args:
        api_key: Groq API key
        
    Returns:
        List of available model IDs, or empty list on error
    """
    try:
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        }
        response = requests.get(
            "https://api.groq.com/openai/v1/models",
            headers=headers,
            timeout=10
        )
        response.raise_for_status()
        
        models_data = response.json()
        # Extract model IDs and sort them
        model_ids = [model["id"] for model in models_data.get("data", [])]
        return sorted(model_ids)
    except Exception as e:
        st.error(f"Error fetching models: {str(e)}")
        return []


# Page configuration
st.set_page_config(
    page_title="AI Blog Generator",
    page_icon="✍️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for clean, professional styling
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 10px;
        margin-bottom: 2rem;
        box-shadow: 0 8px 16px rgba(102, 126, 234, 0.2);
    }
    
    .main-header h1 {
        color: white;
        margin: 0;
        font-size: 2.5rem;
        font-weight: 600;
    }
    
    .main-header p {
        color: rgba(255,255,255,0.95);
        margin: 0.5rem 0 0 0;
        font-size: 1.05rem;
    }
    
    .stButton>button {
        border-radius: 8px;
        font-weight: 500;
        transition: all 0.2s ease;
    }
    
    hr {
        margin: 2rem 0;
        border: none;
        height: 1px;
        background: linear-gradient(to right, transparent, #667eea, transparent);
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if "generated_blog" not in st.session_state:
    st.session_state.generated_blog = None
if "english_source" not in st.session_state:
    st.session_state.english_source = None
if "selected_language" not in st.session_state:
    st.session_state.selected_language = "English"
if "groq_api_key" not in st.session_state:
    st.session_state.groq_api_key = os.getenv("GROQ_API_KEY", "")
if "api_key_from_env" not in st.session_state:
    st.session_state.api_key_from_env = bool(os.getenv("GROQ_API_KEY"))
if "user_entered_key" not in st.session_state:
    st.session_state.user_entered_key = ""
if "available_models" not in st.session_state:
    st.session_state.available_models = []
if "models_fetched" not in st.session_state:
    st.session_state.models_fetched = False

# Main header
st.markdown("""
<div class="main-header">
    <h1>AI Blog Generator</h1>
    <p>Create professional blog content in multiple languages using advanced AI models</p>
</div>
""", unsafe_allow_html=True)

# Sidebar Configuration
with st.sidebar:
    st.markdown("### Configuration")
    st.markdown("---")
    
    # API Key Section
    st.markdown("#### API Settings")
    
    # Show info if API key is loaded from environment
    if st.session_state.api_key_from_env and not st.session_state.user_entered_key:
        st.success("✓ API Key loaded from environment")
        st.caption("Enter a new key below to override")
    
    # Text input for API key
    # Only show value if user has entered a key (not from environment)
    display_value = st.session_state.user_entered_key if st.session_state.user_entered_key else ""
    
    groq_api_key_input = st.text_input(
        "Groq API Key",
        value=display_value,
        type="password",
        placeholder="Enter your Groq API key or leave empty to use environment key",
        help="Enter your Groq API key. Get one at https://console.groq.com/",
        key="groq_key"
    )
    
    # Update API key logic
    if groq_api_key_input:
        # User has entered a key
        st.session_state.user_entered_key = groq_api_key_input
        st.session_state.groq_api_key = groq_api_key_input
        # Reset models to fetch with new key
        if groq_api_key_input != st.session_state.groq_api_key or st.session_state.models_fetched:
            st.session_state.models_fetched = False
        st.success("API Key updated successfully")
    elif st.session_state.api_key_from_env:
        # No user input, but we have env key
        st.session_state.groq_api_key = os.getenv("GROQ_API_KEY", "")
    else:
        # No key at all
        st.warning("API Key is required to generate blogs")
        st.session_state.groq_api_key = ""
    
    st.markdown("---")
    
    # Model Selection
    st.markdown("#### Model Selection")
    
    # Lazy load models when API key is available
    if st.session_state.groq_api_key and not st.session_state.models_fetched:
        with st.spinner("Fetching available models..."):
            models = fetch_groq_models(st.session_state.groq_api_key)
            if models:
                st.session_state.available_models = models
                st.session_state.models_fetched = True
            else:
                # Fallback to a minimal default list if API fails
                st.session_state.available_models = ["llama-3.3-70b-versatile"]
                st.warning("Could not fetch models from API. Using default model.")
    
    # Display model selector if models are available
    if st.session_state.available_models:
        selected_model = st.selectbox(
            "Choose a model",
            st.session_state.available_models,
            index=0,
            help="Different models offer varying levels of quality and speed"
        )
        
        # Show number of available models
        st.caption(f"{len(st.session_state.available_models)} models available")
    else:
        st.info("Enter your API key above to load available models")
        selected_model = None
    
    # Refresh models button (only show when API key is present)
    if st.session_state.groq_api_key and st.session_state.models_fetched:
        if st.button("Refresh Models", use_container_width=True, help="Fetch latest models from Groq API"):
            st.session_state.models_fetched = False
            st.rerun()
    
    st.markdown("---")
    
    # Language Selection
    st.markdown("#### Output Language")
    
    selected_language = st.selectbox(
        "Select language",
        SupportedLanguages,
        index=SupportedLanguages.index(st.session_state.selected_language),
        help="Choose the language for your blog output"
    )
    
    st.session_state.selected_language = selected_language
    
    # Language indicators
    language_flags = {
        "English": "🇬🇧",
        "French": "🇫🇷",
        "Spanish": "🇪🇸",
        "German": "🇩🇪",
        "Italian": "🇮🇹",
        "Chinese": "🇨🇳",
        "Hindi": "🇮🇳",
    }
    
    st.caption(f"{language_flags.get(selected_language, '')} {selected_language}")
    
    # Show English source toggle (only for non-English languages)
    if selected_language != "English":
        show_english = st.toggle(
            "Show English source",
            value=False,
            help="Display the original English version alongside the translation"
        )
    else:
        show_english = False
    
    st.markdown("---")
    
    # Advanced Settings
    with st.expander("Advanced Settings"):
        temperature = st.slider(
            "Temperature",
            min_value=0.0,
            max_value=2.0,
            value=0.7,
            step=0.1,
            help="Higher values make output more creative, lower values make it more focused"
        )
        
        max_tokens = st.slider(
            "Max Tokens",
            min_value=512,
            max_value=8192,
            value=4096,
            step=512,
            help="Maximum length of the generated content"
        )
    
    st.markdown("---")
    
    # Clear button
    if st.button("Clear All", use_container_width=True, type="secondary"):
        st.session_state.generated_blog = None
        st.session_state.english_source = None
        st.rerun()
    
    # Session info
    st.markdown("---")
    st.markdown("##### Session Info")
    st.caption(f"Model: {selected_model if selected_model else 'Not selected'}")
    st.caption(f"Language: {selected_language}")
    if st.session_state.generated_blog:
        st.caption("Status: Blog generated")
    else:
        st.caption("Status: Ready")

# Main content area
col1, col2 = st.columns([2, 1])

with col1:
    st.markdown("### Blog Topic")
    
with col2:
    st.markdown("### Actions")

# Topic input
topic = st.text_input(
    "Enter your blog topic",
    placeholder="e.g., The Future of Artificial Intelligence in Healthcare",
    label_visibility="collapsed",
    key="topic_input"
)

# Generate button
generate_col1, generate_col2, generate_col3 = st.columns([1, 1, 2])

with generate_col1:
    generate_button = st.button("Generate Blog", use_container_width=True, type="primary")

with generate_col2:
    if st.session_state.generated_blog:
        st.button("Copy Text", use_container_width=True, disabled=True, help="Coming soon")

# Generation logic
if generate_button:
    if not st.session_state.groq_api_key:
        st.error("Please enter your Groq API key in the sidebar to continue")
    elif not selected_model:
        st.error("Please wait for models to load or refresh your API key")
    elif not topic:
        st.warning("Please enter a blog topic to generate content")
    else:
        with st.spinner(f"Generating your blog in {selected_language}..."):
            try:
                # Initialize LLM with custom API key and model
                llm = ChatGroq(
                    api_key=st.session_state.groq_api_key,
                    model=selected_model,
                    temperature=temperature,
                    max_tokens=max_tokens
                )
                
                # Build graph and generate blog (same logic as API)
                graph_builder = GraphBuilder(llm)
                payload = {"topic": topic}
                
                if selected_language != "English":
                    # For non-English, use language graph
                    payload["current_language"] = selected_language
                    graph = graph_builder.setup_graph("language")
                else:
                    # For English, use topic graph
                    graph = graph_builder.setup_graph("topic")
                
                # Generate the blog
                state = graph.invoke(payload)
                st.session_state.generated_blog = state["blog"]
                
                # Store English source if available (for non-English translations)
                st.session_state.english_source = state.get("source", None)
                
                st.success(f"Blog generated successfully in {selected_language}")
                
            except Exception as e:
                st.error(f"Error generating blog: {str(e)}")
                st.info("Make sure your API key is valid and has sufficient credits")

st.markdown("---")

# Display generated blog
if st.session_state.generated_blog:
    st.markdown("### Generated Blog")
    
    # If we should show English source alongside translation
    if show_english and st.session_state.english_source and selected_language != "English":
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown(f"#### Original (English)")
            st.markdown("---")
            with st.container():
                st.markdown(f"## {st.session_state.english_source['title']}")
                st.markdown(st.session_state.english_source['content'])
        
        with col2:
            st.markdown(f"#### Translation ({selected_language})")
            st.markdown("---")
            with st.container():
                st.markdown(f"## {st.session_state.generated_blog['title']}")
                st.markdown(st.session_state.generated_blog['content'])
    else:
        # Show only the generated blog
        with st.container():
            st.markdown(f"## {st.session_state.generated_blog['title']}")
            st.markdown("---")
            st.markdown(st.session_state.generated_blog['content'])
    
    # Download buttons
    st.markdown("---")
    download_col1, download_col2, download_col3 = st.columns(3)
    
    with download_col1:
        # Prepare content for download
        blog_content = f"# {st.session_state.generated_blog['title']}\n\n{st.session_state.generated_blog['content']}"
        st.download_button(
            label="Download Markdown",
            data=blog_content,
            file_name=f"blog_{selected_language.lower()}.md",
            mime="text/markdown",
            use_container_width=True
        )
    
    with download_col2:
        st.download_button(
            label="Download Text",
            data=blog_content,
            file_name=f"blog_{selected_language.lower()}.txt",
            mime="text/plain",
            use_container_width=True
        )
    
    # If English source is available, offer to download it too
    if st.session_state.english_source and selected_language != "English":
        with download_col3:
            english_content = f"# {st.session_state.english_source['title']}\n\n{st.session_state.english_source['content']}"
            st.download_button(
                label="Download English",
                data=english_content,
                file_name="blog_english_source.md",
                mime="text/markdown",
                use_container_width=True
            )

else:
    # Show empty state
    st.info("Enter a topic above and click 'Generate Blog' to get started")
    
    st.markdown("### Tips for Best Results")
    
    tips_col1, tips_col2 = st.columns(2)
    
    with tips_col1:
        st.markdown("""
        **Topic Ideas:**
        - Be specific with your topic
        - Include target audience if relevant
        - Mention key aspects you want covered
        
        **Example:**
        "How machine learning is revolutionizing healthcare diagnostics"
        """)
    
    with tips_col2:
        st.markdown("""
        **Language Options:**
        - Generate in any of the 7 supported languages
        - Use the toggle to view English source alongside translations
        - Compare both versions side-by-side
        
        **Supported Languages:**
        English, French, Spanish, German, Italian, Chinese, Hindi
        """)

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666; padding: 2rem 0;'>
    <p>Built with Streamlit and Groq AI | Powered by LangChain and LangGraph</p>
    <p style='font-size: 0.9rem;'>Created for content creators worldwide</p>
</div>
""", unsafe_allow_html=True)

