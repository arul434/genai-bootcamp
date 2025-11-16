from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, START, END
from src.llms.groq_llm import GroqLLM
from src.states.blogstate import BlogState
from src.nodes.blog_node import BlogNode, SupportedLanguages

RouteDecisionDict = {
        language: f"{language}_translation" for language in SupportedLanguages
}
class GraphBuilder:
    def __init__(self, llm: ChatGroq):
        self.llm = llm
        self.graph = StateGraph(BlogState)

    def build_topic_graph(self):
        """
        Build the graph to generate blogs based on the topic 
        """
        self.blog_node = BlogNode(self.llm)
        ## Nodes
        self.graph.add_node("title_creation", self.blog_node.title_creation)
        self.graph.add_node("content_generation", self.blog_node.content_generation)

        ## Edges
        self.graph.add_edge(START, "title_creation")
        self.graph.add_edge("title_creation", "content_generation")
        self.graph.add_edge("content_generation", END)

        return self.graph

    def build_language_graph(self):
        """
        Build a graph to generate blogs in a specific language with given topic and language
        """
        self.blog_node = BlogNode(self.llm)

        ## Nodes
        self.graph.add_node("title_creation", self.blog_node.title_creation)
        self.graph.add_node("content_generation", self.blog_node.content_generation)
        for language in SupportedLanguages:
            # Fix closure issue by using default parameter to capture current value
            self.graph.add_node(f"{language}_translation", lambda state, lang=language: self.blog_node.translation({**state, "current_language":lang}))
            

        self.graph.add_node("route", self.blog_node.route)

        ## Edges
        self.graph.add_edge(START, "title_creation")
        self.graph.add_edge("title_creation", "content_generation")
        self.graph.add_edge("content_generation", "route")
        self.graph.add_conditional_edges("route",
            self.blog_node.route_decision,
            RouteDecisionDict
            
        )
        for language in SupportedLanguages:
            self.graph.add_edge(f"{language}_translation", END)

        return self.graph
    
    
    def setup_graph(self, usecase: str):
        if usecase == "topic":
            self.build_topic_graph()
            # Compile with a unique name for LangSmith tracking
            return self.graph.compile(checkpointer=None, debug=False, name="blog_topic_graph")
        elif usecase == "language":
            self.build_language_graph()
            # Compile with a unique name for LangSmith tracking
            return self.graph.compile(checkpointer=None, debug=False, name="blog_language_translation_graph")
        else:
            raise ValueError("Invalid usecase")
        return self.graph.compile()


### CODE FOR LANGGRAPH
llm=GroqLLM().get_llm()

## get the graph - default to language graph for LangGraph Studio
graph_builder=GraphBuilder(llm)
# Both graphs are available via setup_graph method
# graph=graph_builder.setup_graph("topic")  # For topic-only graph
graph=graph_builder.setup_graph("language")  # For language translation graph