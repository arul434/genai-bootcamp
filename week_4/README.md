# Week 4 - AI Blog Generator API

A multi-interface application that generates blog content using LangChain, LangGraph, and Groq LLM. Includes both a FastAPI REST API and an interactive Streamlit web interface with multi-language blog generation support.

## Features

- 🚀 **FastAPI REST API** - Programmatic blog generation
- 🎨 **Streamlit Web UI** - Beautiful, interactive interface
- 🌍 **Multi-language support** - 7 languages (English, French, Spanish, German, Italian, Chinese, Hindi)
- 📊 **State graph management** with LangGraph
- ⚡ **Powered by Groq LLM** - Fast, high-quality generation
- 🔄 **Model selection** - Choose from multiple Groq models
- 📥 **Download options** - Export as Markdown or Text

## Prerequisites

- Python 3.13+
- Groq API Key
- LangSmith API Key (optional, for tracing)

## Setup

1. **Install dependencies using uv (recommended):**
   ```bash
   uv sync
   ```

   Or using pip:
   ```bash
   pip install -r requirements.txt
   ```

2. **Copy .env.example to  `.env` file in the project root:** and fill the values
   ```env
   GROQ_API_KEY=your_groq_api_key_here
   LANGSMITH_API_KEY=your_langsmith_api_key_here
   ```

3. **Run the application:**
   ```bash
   python app.py
   ```

   Or with uvicorn:
   ```bash
   uvicorn app:app --host 0.0.0.0 --port 8000 --reload
   ```

## Usage

### API Endpoint

**POST** `/blogs`

**Request Body:**
```json
{
  "topic": "Artificial Intelligence",
  "language": "english"  // optional
}
```

**Example with curl:**
```bash
curl -X POST "http://localhost:8000/blogs" \
  -H "Content-Type: application/json" \
  -d '{"topic": "Machine Learning Basics"}'
```

The API will return the generated blog content in the response.

## Project Structure

```
week_4/
├── app.py              # FastAPI application
├── src/
│   ├── constants/      # Language constants
│   ├── graphs/         # LangGraph workflow
│   └── llms/           # LLM integrations
├── pyproject.toml      # Project dependencies
└── README.md
```

