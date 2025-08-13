import sys
from pathlib import Path
import gradio as gr
import os
project_folder = Path(__file__).resolve().parents[2]
if str(project_folder) not in sys.path:
    sys.path.append(str(project_folder))

from src.agents.router.agents_router import dispatch_to_agent

CRISIS_KEYWORDS = [
    "suicide", "kill myself", "end my life", "want to die",
    "harm myself", "hopeless", "vanish from this world",
    "abortion", "take poison"
]

def detect_crisis(text: str) -> bool:
    t = (text or "").lower()
    return any(k in t for k in CRISIS_KEYWORDS)

def chat_handler(user_input, chat_history):
    if detect_crisis(user_input):
        yield "crisis_agent", "Keyword matched crisis phrase", (
            "I’m really sorry you’re feeling this way. "
            "I can also suggest exercises or schedule an appointment."
        )
        return   
    agent_name, reason, reply = dispatch_to_agent(user_input, chat_history)
    header = f"\n\n"
    if hasattr(reply, '__iter__') and not isinstance(reply, str):
        partial = header
        for token_chunk in reply:
            if hasattr(token_chunk, 'content'):
                partial += token_chunk.content
            else:
                partial += str(token_chunk) 
            yield partial
    else:
        for i in range(len(reply)):
            yield header + reply[:i+1]


def interface():
    ui = gr.ChatInterface(
        fn=chat_handler,
        type="messages",
        chatbot=gr.Chatbot(label="Chat with Theona", type="messages"),
        textbox=gr.Textbox(submit_btn="Submit", placeholder="hello friend, how are you feeling?"),
        title="THERAPY — Theona Therapist",
        description="Peer-support assistant (not a replacement for professional care)."
    )
    ui.launch(server_port =3000)

if __name__ == "__main__":
    interface()
