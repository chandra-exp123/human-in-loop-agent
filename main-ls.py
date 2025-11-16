# gmail_agent.py
from dotenv import load_dotenv
load_dotenv()

from langchain.agents import create_agent
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langgraph.types import Command
from langgraph.checkpoint.memory import InMemorySaver
from langchain_google_community import GmailToolkit


# ---------------- 1) LLM ----------------
llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0.3,
    max_tokens=None,
    timeout=None,
    max_retries=2,
)

# Get the original Gmail tool
toolkit = GmailToolkit()
tools = toolkit.get_tools()
original_send_tool = None
for tool in tools:
    if "send" in tool.name.lower():
        original_send_tool = tool
        break
if not original_send_tool:
    raise ValueError("GmailSendMessage tool not found in toolkit")


system_prompt = """
You are an email-sending assistant for person named Rohit. When the user asks you to send an email you MUST call the `GmailSendMessage` email tool.
Do NOT write the email body in the chat. Never send emails directly from the assistant output.
If any information is missing, the assistant should still call the tool and fill reasonable defaults.
"""
# ---------------- 4) Create agent with HITL ----------------
agent = create_agent(
    model=llm,
    tools=[original_send_tool],
    system_prompt=system_prompt,
    # middleware=[
    #     HumanInTheLoopMiddleware(
    #         interrupt_on={original_send_tool.name: True},  # require human review for send_email
    #         description_prefix="need approval for sending mail",
    #     )
    # ],
)

# ---------------- 5) Build a thread_id and user payload ----------------
config = {"configurable": {"thread_id": "123"}}
email_inst="""
Please send an email to cchhandu1@gmail.com wishing Chandra a happy birthday.
Keep it brief.
"""
user_payload = {
    "messages": [
        {
            "role": "user",
            "content": "Please send an email to cchhandu1@gmail.com wishing Chandra a happy birthday. Keep it brief"
        }
    ]
}


