from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_groq import ChatGroq
from src.prompt_template import get_anime_prompt


def format_docs(docs):
    """Format retrieved documents into a single string."""
    return "\n\n".join(doc.page_content for doc in docs)


class AnimeRecommender:
    def __init__(self, retriever, api_key: str, model_name: str):
        """
        Initialize the Anime Recommender with LCEL (LangChain Expression Language).
        
        Args:
            retriever: Vector store retriever for finding relevant anime
            api_key: Groq API key
            model_name: Name of the Groq model to use
        """
        self.llm = ChatGroq(api_key=api_key, model=model_name, temperature=0)
        self.prompt = get_anime_prompt()
        self.retriever = retriever
        
        # Build the chain using LCEL (modern LangChain pattern)
        # This chain: retrieves docs -> formats them -> passes to prompt -> LLM -> parses output
        self.qa_chain = (
            {
                "context": self.retriever | format_docs,
                "input": RunnablePassthrough()
            }
            | self.prompt
            | self.llm
            | StrOutputParser()
        )

    def get_recommendation(self, query: str):
        """
        Get anime recommendations based on user query.
        
        Args:
            query: User's question or preference for anime recommendations
            
        Returns:
            str: The recommendation response from the LLM
        """
        result = self.qa_chain.invoke(query)
        return result