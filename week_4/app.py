from typing import Optional
import os

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI
from pydantic import BaseModel, Field

from src.constants.languages import SupportedLanguage
from src.graphs.graph_builder import GraphBuilder
from src.llms.groq_llm import GroqLLM

load_dotenv()
app = FastAPI()
os.environ["LANGSMITH_API_KEY"] = os.getenv("LANGSMITH_API_KEY")


class BlogRequest(BaseModel):
    topic: str = Field(..., min_length=1, description="The topic for the blog")
    language: Optional[SupportedLanguage] = Field(
        None,
        description="The optional language for the blog (must be one of the supported languages)",
    )


groq_llm = GroqLLM()


@app.post("/blogs")
async def create_blogs(request: BlogRequest):
    graph_builder = GraphBuilder(groq_llm.get_llm())
    payload = {"topic": request.topic}
    if request.language:
        payload["current_language"] = request.language
        graph = graph_builder.setup_graph("language")
    else:
        graph = graph_builder.setup_graph("topic")
    state = graph.invoke(payload)
    return {"data": state}


if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=8000)