from langchain.agents import initialize_agent, Tool
from langchain.memory import ConversationBufferMemory
from langchain.chains import LLMChain
from src.model.model import client
from src.agents.tools.tools import (
    appointment_scheduling, exercise_tool, mood_tracker,
    resource_finder, relaxation_audio_suggester
)
from src.data.load_data import load_csv_to_vectorstore
from src.agents.router.llm_router import route_user_query
from src.tamplate.prompt import THERAPY_AGENT_PREFIX, THERAPY_AGENT_SUFFIX,mood_prompt, mood_games_prefix,mood_games_suffix
import json
retriever, vectordb = load_csv_to_vectorstore()


therapy_memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)
games_memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)
breathing_memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)
mood_memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)
resources_memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)
mood_extractor_chain = LLMChain(prompt=mood_prompt,llm=client)


therapy_tools = [
    Tool.from_function(func=appointment_scheduling, name="appointment_scheduling", description="Schedule an appointment with a therapist."),
    Tool.from_function(func=exercise_tool, name="exercise_suggestion", description="Suggest coping exercises or games."),
    Tool.from_function(func=mood_tracker, name="mood_tracker", description="Log a mood entry."),
    Tool.from_function(func=resource_finder, name="resource_finder", description="Find helpful resources or helplines."),
    Tool.from_function(func=relaxation_audio_suggester, name="audio_suggester", description="Suggest relaxation audios.")
]
therapy_agent = initialize_agent(
    tools=therapy_tools, 
    llm=client,
    agent="conversational-react-description",
    memory=therapy_memory, 
    verbose=False,
    agent_kwargs={
        "prefix": mood_games_prefix,
        "suffix": mood_games_suffix
    }
) 

games_agent = initialize_agent(
    tools=[Tool.from_function(func=exercise_tool, name="exercise_suggestion", description="Suggest coping games/exercises.")],
    llm=client, agent="conversational-react-description",
    memory=games_memory, verbose=False
)

breathing_agent = initialize_agent(
    tools=[Tool.from_function(func=exercise_tool, name="exercise_suggestion", description="Provide breathing/grounding scripts.")],
    llm=client, agent="conversational-react-description",
    memory=breathing_memory, verbose=False
)

mood_agent = initialize_agent(
    tools=[Tool.from_function(func=mood_tracker, name="mood_tracker", description="Save or reflect on mood logs.")],
    llm=client, agent="conversational-react-description",
    memory=mood_memory, verbose=False,
    agent_kwargs={
        "prefix": THERAPY_AGENT_PREFIX,
        "suffix": THERAPY_AGENT_SUFFIX
    }
)

resources_agent = initialize_agent(
    tools=[Tool.from_function(func=resource_finder, name="resource_finder", description="Find mental health resources/helplines.")],
    llm=client, agent="conversational-react-description",
    memory=resources_memory, verbose=False
)

AGENTS_MAP = {
    "TherapyAgent": therapy_agent,
    "GamesAgent": games_agent,
    "BreathingAgent": breathing_agent,
    "MoodTrackerAgent": mood_agent,
    "ResourcesAgent": resources_agent
}
def dispatch_to_agent(user_input: str, chat_history: list[dict]):
    agent_name, reason = route_user_query(user_input)
    agent_exec = AGENTS_MAP.get(agent_name, therapy_agent)

    try:
        if agent_name == "MoodTrackerAgent":
            mood_data = extract_mood(user_input)
            mood_context = (
                f"{mood_games_prefix}\n"
                f"mood: {mood_data.get('mood')}\n"
                f"intensity: {mood_data.get('intensity')}\n"
                f"notes: {mood_data.get('notes')}\n"
                f"{mood_games_suffix}"
            )
            response = agent_exec.run(input=mood_context)
        else:
            response = agent_exec.run(input=user_input)

    except Exception as e:
        response = f"Sorry — something went wrong while running {agent_name}: {e}"

    return agent_name, reason, response
def extract_mood(user_input: str):
    result = mood_extractor_chain.run(user_input=user_input)
    try:
        return json.loads(result)
    except Exception as e:
        return {"mood": "unspecified", "intensity": None, "notes": user_input}