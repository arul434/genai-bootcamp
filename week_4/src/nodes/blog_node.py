from langchain_core.messages import HumanMessage
from langchain_groq import ChatGroq
from src.constants.languages import SupportedLanguages
from src.states.blogstate import Blog, BlogState, validate_language

RouteDecisionDict = {
    language: f"{language}_translation" for language in SupportedLanguages
}
DEFAULT_LANGUAGE = SupportedLanguages[0]
class BlogNode:
    def __init__(self, llm: ChatGroq):
        self.llm = llm

    def title_creation(self, state: BlogState):
        """
        Generate the title of the blog based on the topic
        """
        if "topic" in state and state["topic"]:
            prompt = """
            You are an expert blog content writer. Use markdown formatting.
            Generate a blog title for the topic: {topic}. This should be creative and SEO friendly.
            """
            system_message = prompt.format(topic=state["topic"])
            response = self.llm.invoke(system_message)
            return {
                "blog": {
                    "title": response.content #[0].text
                }
            }
    
    def content_generation(self, state: BlogState):
        """
        Generate the content of the blog based on the title
        """
        if "topic" in state and state["topic"]:
            prompt = """
            You are an expert blog content writer. Use markdown formatting.
            Generate a detailed blog content with the detailed breakdown for the {topic}.
            """
            system_message = prompt.format(topic=state["topic"])
            response = self.llm.invoke(system_message)
            return {    
                "blog": {
                    "title": state["blog"]["title"],
                    "content": response.content #[0].text
                }
            }
        else:
            raise ValueError("Title is required")

    def translation(self, state: BlogState):
        """
        Translate the blog content to the given language
        """
        try:
            if "blog" in state and state["blog"]:
                # Store the English source before translation
                english_source = state["blog"]
                
                translation_prompt = """
                Translate the following blog post (both title and content) to {current_language}.
                - Maintain the original tone, style and formatting.
                - Adapt cultural references and idioms to be appropriate for {current_language}.
                - Return the translated title and content in the specified format.

                ORIGINAL TITLE:
                {title}

                ORIGINAL CONTENT:
                {content}

                Provide the translation with the title and content fields properly filled.
                """
                blog_title = state["blog"]["title"]
                blog_content = state["blog"]["content"]
                current_language = validate_language(state.get("current_language")) or DEFAULT_LANGUAGE
                messages = [
                    HumanMessage(
                        translation_prompt.format(
                            current_language=current_language,
                            title=blog_title,
                            content=blog_content
                        )
                    )
                ]
                response = self.llm.with_structured_output(Blog).invoke(messages)
                return {
                    "blog": {
                        "title": response.title,
                        "content": response.content
                    },
                    "source": english_source  # Keep the English source
                }
            else:
                raise ValueError("Blog content is required")
        except Exception as e:
            print(f"Error in translation: {e}")
            return {
                "blog": {
                    "title": state["blog"]["title"],
                    "content": state["blog"]["content"]
                },
                "source": None
            }

    def route(self, state: BlogState):
        current_language = validate_language(state.get("current_language")) or DEFAULT_LANGUAGE
        return {
            "current_language": current_language
        }
    
    def route_decision(self, state: BlogState):
        current_language = validate_language(state.get("current_language")) or DEFAULT_LANGUAGE
        print(f"Routing to language: {current_language}")
        print("------------------------------------------------")
        return current_language