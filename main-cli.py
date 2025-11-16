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

import json
import textwrap

def pretty_print_draft(action_request):
    """Display a human-friendly drafted email from an action_request dict."""
    args = action_request.get("args", {})
    to = args.get("to", "<missing to>")
    subject = args.get("subject", "<missing subject>")
    message = args.get("message", "<missing message>")
    divider = "-" * 60
    print("\n" + divider)
    print("📧 DRAFTED EMAIL (from agent):\n")
    print(f"To     : {to}")
    print(f"Subject: {subject}\n")
    print("Message:")
    print(textwrap.indent(message, "  "))
    print(divider + "\n")

def prompt_user_decision():
    """Prompt user to type approve / reject / edit (case insensitive)."""
    while True:
        resp = input("Decision? (approve / reject / edit) >> ").strip().lower()
        if resp in {"approve", "reject", "edit"}:
            return resp
        print("Please type exactly: approve, reject, or edit.")

def prompt_edit_fields(orig_args):
    """
    Ask the user for new values for to/subject/message.
    Leave blank to keep original.
    Returns a dict of args to use for edited_action (only keys required by tool).
    """
    print("\nEnter edited values. Leave blank to keep the original value shown in brackets.")
    orig_to = orig_args.get("to", "")
    orig_subject = orig_args.get("subject", "")
    orig_message = orig_args.get("message", "")

    new_to = input(f"To [{orig_to}] >> ").strip()
    new_subject = input(f"Subject [{orig_subject}] >> ").strip()
    new_message = input(f"Message [{orig_message}] >> ").strip()

    # fall back to original if left blank
    final_to = new_to if new_to != "" else orig_to
    final_subject = new_subject if new_subject != "" else orig_subject
    final_message = new_message if new_message != "" else orig_message

    return {"to": final_to, "subject": final_subject, "message": final_message}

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
print(f"Original Gmail Send tool: {original_send_tool.name}")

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
    middleware=[
        HumanInTheLoopMiddleware(
            interrupt_on={original_send_tool.name: True},  # require human review for send_email
            description_prefix="need approval for sending mail",
        )
    ],
    checkpointer=InMemorySaver(),  # required for HITL to work; swap for persistent in prod
)

# ---------------- 5) Build a thread_id and user payload ----------------
config = {"configurable": {"thread_id": "123"}}
email_inst="""
Please send an email to cchhandu1@gmail.com wishing Chandra a happy birthday.
Keep it brief.
"""
user_payload = {
    "messages": [HumanMessage(content=email_inst)]
}

# ---------------- 6) Invoke agent and debug output ----------------
print("=== INVOKING AGENT  ===")
result = agent.invoke(user_payload, config=config)
interrupt = result.get("__interrupt__", None)

# If there's an interrupt, handle approve/reject only
if interrupt:
    interrupt_value = interrupt[0].value

    action_requests = interrupt_value.get("action_requests", [])
    review_configs = interrupt_value.get("review_configs", [])

    if not action_requests:
        print("Interrupt present but no action_requests found.")
    else:
        ar = action_requests[0]  # handle first action_request (common case)
        action_name = ar.get("name")
        print(f"\nAction awaiting review: {action_name}")

        # Display drafted email:
        pretty_print_draft(ar)

        # Show allowed decisions if provided (informational)
        allowed = None
        if review_configs:
            for rc in review_configs:
                if rc.get("action_name") == action_name:
                    allowed = rc.get("allowed_decisions", None)
                    break
        if allowed:
            print("Allowed decisions by review config:", allowed)

        decision = prompt_user_decision()

        if decision == "approve":
            resume_payload = {"decisions": [{"type": "approve"}]}
            resume_cmd = Command(resume=resume_payload)
            resumed_res = agent.invoke(resume_cmd, config=config)
            print("\n--- RESUMED (APPROVE) RESULT ---")
            for m in resumed_res["messages"]:
                m.pretty_print()

        elif decision == "reject":
            resume_payload = {"decisions": [{"type": "reject"}]}
            resume_cmd = Command(resume=resume_payload)
            resumed_res = agent.invoke(resume_cmd, config=config)
            print("\n--- RESUMED (REJECT) RESULT ---")
            for m in resumed_res["messages"]:
                m.pretty_print()

        elif decision == "edit":
            # Prompt user for edited fields (leave blank to keep original)
            orig_args = ar.get("args", {})
            edited_args = prompt_edit_fields(orig_args)

            # Build edited_action matching the tool's expected argument names
            edited_action = {
                "name": action_name,
                "args": edited_args
            }

            resume_payload = {"decisions": [{"type": "edit", "edited_action": edited_action}]}
            resume_cmd = Command(resume=resume_payload)
            resumed_res = agent.invoke(resume_cmd, config=config)
            print("\n--- RESUMED (EDIT) RESULT ---")
            for m in resumed_res["messages"]:
                m.pretty_print()

else:
    print("No interrupt: agent completed without HITL step.")