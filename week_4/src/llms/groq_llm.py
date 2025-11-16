import os
from langchain_groq import ChatGroq
from dotenv import load_dotenv
class GroqLLM:
    def __init__(self):
        load_dotenv()
    def get_llm(self):
        try:
            os.environ["GROQ_API_KEY"] = self.groq_api_key = os.getenv("GROQ_API_KEY")
            model_name = os.getenv("GROQ_MODEL", "llama3-8b-8192")
            llm = ChatGroq(api_key=self.groq_api_key, model=model_name)
            return llm
        except Exception as e:
            raise ValueError(f"Error occured with exception: {e}")