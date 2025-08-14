import json
import re
from src.model.model import client
from src.tamplate.prompt import ROUTER_PROMPT
from langchain_core.prompts import PromptTemplate
from langchain.schema import RunnableSequence

DESTINATIONS = {
    "TherapyAgent": "Empathetic support, multilingual, problem-solving; can use tools (mood tracker, resources, scheduling, audio).",
    "GamesAgent": "Suggests simple coping games/exercises; playful tone.",
    "BreathingAgent": "Guides short breathing/grounding practices, step-by-step.",
    "MoodTrackerAgent": "Logs mood entries and reflects on patterns.",
    "ResourcesAgent": "Finds curated resources or helplines for a topic."
}

prompt = PromptTemplate(
    input_variables=["destinations", "user_input", "agent_scratchpad"],
    template=ROUTER_PROMPT
)

router_chain = RunnableSequence(prompt | client)

def _parse_json(raw: str):
    raw = raw.strip()
    try:
        return json.loads(raw)
    except Exception:
        m = re.search(r"\{.*\}", raw, re.DOTALL)
        if m:
            try:
                return json.loads(m.group(0))
            except Exception:
                pass
    return None

def route_user_query(user_input: str):
    result = router_chain.invoke(destinations=json.dumps(DESTINATIONS), user_input=user_input, agent_scratchpad="")
    parsed = _parse_json(result)
    if parsed and "agent" in parsed:
        agent = parsed["agent"]
        reason = parsed.get("reason", "")
        if agent not in DESTINATIONS:
            return "TherapyAgent", f"Invalid agent '{agent}' — defaulting to TherapyAgent."
        return agent, reason
    return "TherapyAgent", "Router parse failed — defaulting to TherapyAgent."
