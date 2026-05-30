from typing import Annotated
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from dotenv import load_dotenv
from langgraph.prebuilt import ToolNode
from langchain_groq import ChatGroq
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field
from sidekick_tools import playwright_tools, other_tools
import uuid
import asyncio
import os
from datetime import datetime
from langsmith import traceable

load_dotenv(override=True)

os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_API_KEY"] = os.getenv("langsmith_api_key")
os.environ["LANGCHAIN_PROJECT"] = "sidekick_agent"


class State(TypedDict):
    messages: Annotated[List[Any], add_messages]
    success_criteria: str
    feedback_on_work: Optional[str]
    success_criteria_met: bool
    user_input_needed: bool

class EvaluatorOutput(BaseModel):
    """Structured output for the evaluator tool."""
    feedback: str = Field(description="Feedback on the assistant's response")
    success_criteria_met: bool = Field(description="Whether the success criteria has been met")
    user_input_needed: bool = Field(description="True if more input is needed from the user, or clarifications, or " \
    "the assistant is stuck")

class Sidekick:
    def __init__(self):
        self.worker_llm_with_tools = None
        self.evaluator_llm_with_output = None
        self.tools = None
        self.llm_with_tools = None
        self.graph = None
        self.sidekick_id = str(uuid.uuid4())
        self.memory = MemorySaver()
        self.browser = None
        self.playwright = None
        self.gemini_key = os.getenv("gemini_api_key")
        self.groq_key = os.getenv("groq_api_key")

    async def setup(self):
        self.tools, self.browser, self.playwright = await playwright_tools()
        self.tools += await other_tools()
        worker_llm = ChatGoogleGenerativeAI(api_key=self.gemini_key, model="gemini-3.1-flash-lite")
        self.worker_llm_with_tools = worker_llm.bind_tools(self.tools)
        evaluator_llm = ChatGroq(groq_api_key=self.groq_key, model = "llama-3.3-70b-versatile")
        self.evaluator_llm_with_output = evaluator_llm.with_structured_output(EvaluatorOutput)
        await self.build_graph()

    def worker(self, state:State) -> Dict[str,Any]:
        system_message = f"""
        You are a helpful assistant the can use tools to complete tasks.You keep working on the task until either you have a question ot clarification for the user, or the success criteria is met. You have access to many tools to help you, including tools to browse the internet, navigating and retrieving web pages.
        You have a tool to run python code, but note that you would need to include a print() statement if you wanted to receive output. The current date and time is {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}. 

        This is the success criteria :- 
        {state['success_criteria']}

        You should reply either with a question for the user about this assignment, or your final response.
        If you have a question for the user, you need to reply by clearly stating your question. An example might be:
        
        Question: Please clarify if you want a summary or a detailed answer
        If you've finished, reply with the final answer, and don't ask a question; simply reply with the answer. 
        """

        if state.get("feedback_on_work"):
            system_message += f"""
            Previously you thought you completed the assignment, but your reply was rejected because the success criteria was not met.
            Here is the feedback from the previous attempt:
            {state['feedback_on_work']}
            With this feedback, please continue the assignment, ensuring that you meet the success criteria or have question for the user.
            """
        found_system_message = False
        messages = state['messages']
        for message in messages:
            if isinstance(message, SystemMessage):
                message.content = system_message
                found_system_message = True

        if not found_system_message:
            messages = [SystemMessage(content=system_message)] + messages

        response = self.worker_llm_with_tools.invoke(messages)

        return {"messages": [response]}
    
    def worker_router(self, state:State) -> str:
        last_message = state['messages'][-1]

        if hasattr(last_message, "tool_calls") and last_message.tool_calls:
            return "tools"
        else:
            return "evaluator"
        
    def format_conversation(self,messages: List[Any]) -> str:
        conversation = "Conversation history:\n\n"
        for message in messages:
            if isinstance(message, HumanMessage):
                conversation += f"Human: {message.content}\n"
            elif isinstance(message, AIMessage):
                text = message.content or "[Tools use]"
                conversation += f"\nAssistant: {text}\n"
        return conversation
    
    def evaluator(self, state: State) -> State:
        last_response = state['messages'][-1].content
        system_message = """You are an evaluator that determines if a task has been completed successfully by an Assistant. Assess the Assistant's last response based on the given criteria. Respond with your feedback, and with your decision on whether the success criteria has been met, and whether more input is needed to from the user."""

        user_message = f"""
        You are evaluating a conversation between the User and Assistant. You decide what action to take based on the last response from the Assistant. The entire conversation with the assistant, with the user's original request and all replies, is:
        {self.format_conversation(state['messages'])}

        The success criteria for this assignment is : 
        {state['success_criteria']}

        And the final response from the Assistant that you are evaluating is:
        {last_response}

        Respond with your feedback, and decide if the success criteria is met by this response. Also, decide if more user input is required, either because assistant has quesion, needs clarification, or seems to be stuck and unable to answer without help.

        The Assistant has access to a tool to write files. If the assistant says they have written a file, then you can assume they have done so. Overall you should give the Assistant the benefit of doubt if they say they have done something. But you should reject if you think more work should go into this.
    """
        if state['feedback_on_work']:
            user_message += f"Also, note that in a prior attempt from the Assistant, you provided the feedback : {state['feedback_on_work']}\n"
            user_message += f"If you are seeing the Assistant repeating the same mistakes, then consider repsponding that user input is required."
        evaluator_messages = [SystemMessage(content=system_message), HumanMessage(content=user_message)]
        eval_result = self.evaluator_llm_with_output.invoke(evaluator_messages)
        new_state = {
        "messages": [{"role":"assistant", "content":f"Evaluator Feedback on this answer: {eval_result.feedback}"}],
        "feedback_on_work": eval_result.feedback,
        "success_criteria_met": eval_result.success_criteria_met,
        "user_input_needed": eval_result.user_input_needed
        }
        return new_state

    def route_based_on_evaluation(self, state:State) -> str:
        if state['success_criteria_met'] or state['user_input_needed']:
            return "END"
        else:
            return "worker"

    async def build_graph(self):
        graph_builder = StateGraph(State)

        # Add nodes
        graph_builder.add_node("worker", self.worker)
        graph_builder.add_node("tools", ToolNode(tools=self.tools))
        graph_builder.add_node("evaluator", self.evaluator)

        # Adding edges
        graph_builder.add_conditional_edges("worker", self.worker_router, {"tools":"tools", "evaluator": "evaluator"})
        graph_builder.add_edge("tools", "worker")
        graph_builder.add_conditional_edges("evaluator", self.route_based_on_evaluation, {"worker":"worker", "END": END})
        graph_builder.add_edge(START, "worker")

        # compile the graph
        self.graph = graph_builder.compile(checkpointer=self.memory)

    
    async def run_superstep(self, message, success_criteria, history):
        config = {"configurable":{"thread_id":self.sidekick_id}}

        state = {
        "messages": message,
        "success_criteria": success_criteria or "The answer should be clear and accurate",
        "feedback_on_work": None,
        "success_criteria_met": False,
        "user_input_required": False
        }

        result = await self.graph.ainvoke(state, config=config)
        
        user = {"role":"user", "content": message}
        reply = {"role": "assistant", "content": result['messages'][-2].content}
        feedback = {"role": "assistant", "content": result["messages"][-1].content}
        return history + [user, reply, feedback]

    def cleanup(self):
        if self.browser:
            try:
                loop = asyncio.get_running_loop()
                loop.create_task(self.browser.close())
                if self.playwright:
                    loop.create_task(self.playwright.stop())
            except RuntimeError:
                asyncio.run(self.browser.close())
                if self.playwright:
                    asyncio.run(self.playwright.stop())