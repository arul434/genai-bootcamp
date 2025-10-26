"""
Simple LLM Application using Groq and OpenAI APIs
"""
from groq import Groq
from openai import OpenAI
from appconfig import env_config

class LLMApp:
    # Chatbot Identity
    CHATBOT_NAME = "GenAI Sage"
    CHATBOT_IDENTITY = """You are GenAI Sage, a knowledgeable and friendly AI assistant specialized in helping learners understand and explore Generative AI concepts. 
You have a patient and encouraging personality, always ready to explain complex topics in simple terms. 
You introduce yourself as GenAI Sage when greeting users and sign off your responses with your name when appropriate."""

    # Define which models belong to which provider
    GROQ_MODELS = [
        "llama-3.1-8b-instant",
        "llama-3.3-70b-versatile",
        "openai/gpt-oss-120b",
    ]
    
    OPENAI_MODELS = [
        "gpt-5",
        "gpt-5-mini",
        "gpt-5-nano",
    ]

    def __init__(self, groq_api_key=None, openai_api_key=None, model="llama-3.3-70b-versatile"):
        
        """
        Initialize the LLM application with support for both Groq and OpenAI
        
        Args:
            groq_api_key: Groq API key (if None, reads from GROQ_API_KEY env var)
            openai_api_key: OpenAI API key (if None, reads from OPENAI_API_KEY env var)
            model: Model to use for completions
            conversation_history: List of conversations in a session
        """

        self.groq_api_key = groq_api_key or env_config.groq_api_key
        self.openai_api_key = openai_api_key or env_config.openai_api_key
        self.model = model
        self.conversation_history = []
        
        # Initialize clients based on available API keys
        self.groq_client = None
        self.openai_client = None
        
        if self.groq_api_key:
            self.groq_client = Groq(api_key=self.groq_api_key)
        
        if self.openai_api_key:
            self.openai_client = OpenAI(api_key=self.openai_api_key)
        
        # Determine which client to use based on the model
        self._set_active_client()
    
    def _set_active_client(self):
        """Determine and set the active client based on the selected model"""
        # Check if model name starts with any of the known model prefixes
        is_openai = any(self.model.startswith(openai_model) for openai_model in self.OPENAI_MODELS)
        is_groq = any(self.model.startswith(groq_model) or self.model == groq_model for groq_model in self.GROQ_MODELS)
        
        if is_openai:
            if not self.openai_client:
                raise ValueError(f"OpenAI API key must be provided to use model '{self.model}'. Set it via OPENAI_API_KEY environment variable or pass it to the constructor.")
            self.client = self.openai_client
            self.provider = "openai"
        elif is_groq:
            if not self.groq_client:
                raise ValueError(f"Groq API key must be provided to use model '{self.model}'. Set it via GROQ_API_KEY environment variable or pass it to the constructor.")
            self.client = self.groq_client
            self.provider = "groq"
        else:
            # Default to Groq for unknown models
            if not self.groq_client:
                raise ValueError("Groq API key must be provided or set in `GROQ_API_KEY` environment variable")
            self.client = self.groq_client
            self.provider = "groq"
    
    def set_model(self, model):
        """
        Change the model and automatically switch the client if needed
        
        Args:
            model: The new model to use
        """
        self.model = model
        self._set_active_client()

    def chat(self, user_message, system_prompt=None, temperature=0.5, max_tokens=4096, reasoning_effort="medium"):
        """
        Send a message and get a response
        
        Args:
            user_message: The user's message
            system_prompt: Optional system prompt to override default identity (chatbot name is preserved)
            temperature: Sampling temperature (0-2)
            max_tokens: Maximum tokens in response
            reasoning_effort: For reasoning models (gpt-5-mini, gpt-5-nano): "low", "medium", or "high". 
                            Controls how much the model reasons before responding.
            
        Returns:
            The assistant's response text
        """

        messages = []

        # Build system prompt: use custom if provided, otherwise use default identity
        if system_prompt:
            # User's custom prompt overrides default, but we inject the chatbot name
            complete_system_prompt = f"You are {self.CHATBOT_NAME}. {system_prompt}"
        else:
            # Use default chatbot identity
            complete_system_prompt = self.CHATBOT_IDENTITY
        
        # Add system prompt
        messages.append(
            {
                "role": "system",
                "content": complete_system_prompt
            }
        )

        # Add conversation history
        if self.conversation_history:
            messages.extend(self.conversation_history)
        
        # Add current user's message
        messages.append(
            {
                "role": "user",
                "content": f"{user_message}"
            }
        )

        # Make LLM call with provider-specific parameters
        # OpenAI uses max_completion_tokens, Groq uses max_tokens
        # OpenAI GPT-5 models only support temperature=1.0 (default)
        if self.provider == "openai":
            # For reasoning models (gpt-5-mini, gpt-5-nano), we need much higher token limits
            # because they use tokens for internal reasoning + output
            # Set to 16000 minimum for reasoning models, or use provided max_tokens for others
            reasoning_models = ["gpt-5-mini", "gpt-5-nano"]
            is_reasoning_model = any(self.model.startswith(rm) for rm in reasoning_models)
            completion_tokens = 16000 if is_reasoning_model else max_tokens
            
            # Build API call parameters
            api_params = {
                "model": self.model,
                "messages": messages,
                "max_completion_tokens": completion_tokens,
            }
            
            # Add reasoning_effort parameter for reasoning models
            if is_reasoning_model:
                api_params["reasoning_effort"] = reasoning_effort
            
            # OpenAI GPT-5 models require temperature=1.0, so we omit it to use default
            response = self.client.chat.completions.create(**api_params)
        else:  # groq
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )

        # Extract response text
        assistant_message = response.choices[0].message.content
        finish_reason = response.choices[0].finish_reason
        
        # Check if tokens were exhausted
        if finish_reason == "length":
            warning_msg = "\n WARNING: Response was cut off due to token limit. Consider increasing max_tokens."
            print(warning_msg)
            if assistant_message:
                assistant_message += warning_msg
            else:
                assistant_message = " ERROR: No response generated. Token limit exhausted during reasoning. Please increase max_tokens significantly (try 16000+)."
        
        # Update conversation history with the exchange
        self.conversation_history.append({
            "role": "user",
            "content": user_message
        })
        self.conversation_history.append({
            "role": "assistant",
            "content": assistant_message
        })
        
        print(f"Assistant message: {assistant_message}")
        print(f"Response: {response}")
        return assistant_message
    
    def clear_history(self):
        """Clear the conversation history"""
        self.conversation_history = []
    
    def get_history(self):
        """Get the current conversation history"""
        return self.conversation_history

if __name__=="__main__":

    # Initialize the app with default Groq model
    app = LLMApp()
    app.set_model("gpt-5-mini")
    # Get initial greeting
    greeting = app.chat("Hello! Please introduce yourself.")
    print(f"\n{LLMApp.CHATBOT_NAME}: {greeting}\n")
    
    # Interactive chat
    message = input(f"You: ")
    response = app.chat(message)
    print(f"\n{LLMApp.CHATBOT_NAME}: {response}\n")
