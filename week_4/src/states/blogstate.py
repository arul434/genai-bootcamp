from typing import Optional, TypedDict

from pydantic import BaseModel, Field

from src.constants.languages import SupportedLanguage, SupportedLanguages


class Blog(BaseModel):
    title: str = Field(description="The title of the blog")
    content: str = Field(description="The content of the blog")


class BlogState(TypedDict, total=False):
    topic: str
    blog: Blog
    source: Blog  # English source before translation (only set for non-English languages)
    current_language: SupportedLanguage


def validate_language(language: Optional[str]) -> Optional[SupportedLanguage]:
    """
    Ensure the requested language is supported.
    """
    if language is None:
        return None
    if language not in SupportedLanguages:
        raise ValueError(f"unsupported language: {language}")
    return language
   