"""
Streamlit Frontend for Groq and OpenAI LLM Application
"""
import streamlit as st
from main import LLMApp

# page configuration
st.set_page_config(
    page_title="GenAI Sage - LLM Chat Application",
    page_icon="🧙‍♂️",
    layout="centered"
)

# initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []

if "llm_app" not in st.session_state:
    st.session_state.llm_app = None

if "current_model" not in st.session_state:
    st.session_state.current_model = "llama-3.3-70b-versatile"

# Title and description
st.title("🧙‍♂️ GenAI Sage - Your AI Learning Companion")
st.markdown("""
Welcome! I'm **GenAI Sage**, your friendly AI assistant specialized in Generative AI concepts. 
I'm here to help you learn and explore the fascinating world of AI!

*Powered by Groq and OpenAI APIs*
""")
st.markdown("---")

# Implement sidebar for configuration
with st.sidebar:
    st.header("⚙️ Configuration")
    
    # Display chatbot info
    st.info(f"🧙‍♂️ **Chatbot:** {LLMApp.CHATBOT_NAME}")
    st.markdown("---")
    
    # API Keys Section
    st.subheader("🔑 API Key")
    
    # Groq API key input
    groq_api_key = st.text_input(
        "Groq API Key", 
        type="password", 
        help="Enter your Groq API key. Get one at https://console.groq.com/",
        key="groq_key_input"
    )
    
    # Try to get API key from environment if not provided
    if not groq_api_key:
        try:
            from appconfig import env_config
            groq_api_key = env_config.groq_api_key
        except:
            groq_api_key = None
    
    # Get OpenAI API key from environment only
    try:
        from appconfig import env_config
        openai_api_key = env_config.openai_api_key
    except:
        openai_api_key = None
    
    st.markdown("---")
    st.subheader("Model Settings")

    # Model selection with grouped options
    model = st.selectbox(
        "Model",
        [
            "--- Groq Models ---",
            "llama-3.1-8b-instant",
            "llama-3.3-70b-versatile",
            "openai/gpt-oss-120b",
            "--- OpenAI Models ---",
            "gpt-5",
            "gpt-5-mini",
            "gpt-5-nano",
        ],
        index=2,  # Default to llama-3.3-70b-versatile
        help="Select the model to use. Groq models require a Groq API key, OpenAI models require an OpenAI API key."
    )
    
    # Filter out separator options
    if model.startswith("---"):
        model = "llama-3.3-70b-versatile"
    
    # Show which provider is being used
    if model in LLMApp.OPENAI_MODELS:
        st.caption("Using: **OpenAI**")
    elif model in LLMApp.GROQ_MODELS:
        st.caption("Using: **Groq**")

    is_openai_model_selected = model in LLMApp.OPENAI_MODELS
    # Show OpenAI key status
    if is_openai_model_selected:
        if not openai_api_key and is_openai_model_selected:
            st.caption("ℹ️ OpenAI key not found (required for GPT-5 models)")
        else:
            st.success("OpenAI API key detected in environment")
    

    temperature = st.slider(
        "Temperature",
        min_value=0.0,
        max_value=2.0,
        value=0.5,
        step=0.1,
        help="Select a value to control response randomness. Higher values make output more random.",
        disabled=is_openai_model_selected  # Disable for OpenAI models
    )
    
    if is_openai_model_selected:
        st.caption("Temperature setting disabled for OpenAI GPT-5 models (uses default value of 1.0)")

    max_tokens = st.slider(
        "Max Tokens",
        min_value=256,
        max_value=32000,
        value=4096,
        step=1024,
        help="Set the response length (reasoning models like gpt-5-mini need 16K+ tokens)"
    )
    
    # Reasoning effort control for reasoning models
    is_reasoning_model = model in ["gpt-5-mini", "gpt-5-nano"]
    if is_reasoning_model:
        st.markdown("---")
        st.subheader("🧠 Reasoning Control")
        reasoning_effort = st.select_slider(
            "Reasoning Effort",
            options=["low", "medium", "high"],
            value="medium",
            help="Control how much the model reasons before responding. 'Low' minimizes reasoning tokens and speeds up responses."
        )
        if reasoning_effort == "low":
            st.caption("⚡ Low effort: Faster responses, minimal reasoning")
        elif reasoning_effort == "medium":
            st.caption("Medium effort: Balanced reasoning and speed")
        else:
            st.caption("High effort: Maximum reasoning, slower responses")
    else:
        reasoning_effort = "medium"  # Default for non-reasoning models

    system_prompt = st.text_area(
        "Custom System Prompt (Optional)",
        placeholder="You are a helpful assistant...",
        help = f"Override the default behavior. The chatbot will still be called {LLMApp.CHATBOT_NAME}, but will follow your instructions instead of the default personality. Leave empty to use the default GenAI learning assistant personality."
    )

    # Clear chat button
    if st.button("Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        if st.session_state.llm_app is not None:
            st.session_state.llm_app.clear_history()
        st.rerun()

# Initialize or reinitialize LLM app if model changed
if st.session_state.llm_app is None or st.session_state.current_model != model:
    try:
        # Preserve conversation history when switching models
        old_history = []
        if st.session_state.llm_app is not None:
            old_history = st.session_state.llm_app.get_history()
        
        # Create new LLM app instance
        st.session_state.llm_app = LLMApp(
            groq_api_key=groq_api_key, 
            openai_api_key=openai_api_key,
            model=model
        )
        
        # Restore conversation history
        if old_history:
            st.session_state.llm_app.conversation_history = old_history
        
        st.session_state.current_model = model
    except Exception as e:
        st.error(f"Error initializing LLM App: {str(e)}")
        st.info(" Make sure you have provided the correct API key for the selected model.")

# display chat messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat input
if prompt := st.chat_input("Type your message here..."):
    # Check if appropriate API key is provided
    required_key_missing = False
    if model in LLMApp.OPENAI_MODELS and not openai_api_key:
        st.error("OpenAI API key not found in environment variables")
        st.info("**How to fix:** Add `OPENAI_API_KEY` to your system environment variables or `.env` file")
        st.code("OPENAI_API_KEY=your_openai_api_key_here", language="bash")
        required_key_missing = True
    elif model in LLMApp.GROQ_MODELS and not groq_api_key:
        st.warning("Please enter your Groq API key in the sidebar to use Groq models")
        required_key_missing = True

    if not required_key_missing:
        st.session_state.messages.append(
            {
                "role": "user",
                "content": f"{prompt}"
            }
        )

        with st.chat_message("user"):
            st.markdown(prompt)

        # get assistant's response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    response = st.session_state.llm_app.chat(
                        user_message=prompt,
                        system_prompt=system_prompt if system_prompt else None,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        reasoning_effort=reasoning_effort
                    )

                    st.markdown(response)
                    
                    # Check if response contains token exhaustion warning
                    if " WARNING: Response was cut off" in response or "⚠️ ERROR: No response generated" in response:
                        st.error(" Token limit exhausted!")
                        if is_reasoning_model:
                            st.info(f" **Tips for reasoning models:**\n- Increase Max Tokens to 16,000 or higher\n- Try lowering Reasoning Effort to 'low'\n- Current setting: {max_tokens} tokens")
                        else:
                            st.info(f" Try increasing Max Tokens slider (currently: {max_tokens})")
                    
                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": f"{response}"
                        }
                    )
                except Exception as e:
                    st.error(f"Error generating response: {str(e)}")
                    st.info(" Tip: Make sure your API key is valid and you have sufficient credits.")

