from typing import Optional
from pydantic import BaseModel, Field
from langchain.tools import tool
import json
import os
from datetime import datetime
import logging

logger = logging.getLogger(__name__)

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data_store")
os.makedirs(DATA_DIR, exist_ok=True)
APPT_FILE = os.path.join(DATA_DIR, "appointments.json")
MOOD_FILE = os.path.join(DATA_DIR, "mood_logs.json")

def _append_json(path, obj):
    try:
        data = []
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        data.append(obj)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
    except Exception:
        with open(path, "w", encoding="utf-8") as f:
            json.dump([obj], f, indent=2, ensure_ascii=False)

class schedule_schema(BaseModel):
    date: str
    time: str
    description: Optional[str] = None
    contact: Optional[str] = None

class exercise_schema(BaseModel):
    gender: str = Field(..., description="gender of the person")
    summary_of_person_situation: str = Field(..., description="short summary of current situation")

class mood_schema(BaseModel):
    mood: str = Field(..., description="one-word label or short phrase")
    intensity: Optional[int] = Field(None, description="1-10")
    notes: Optional[str] = None

class resource_schema(BaseModel):
    topic: str = Field(..., description="e.g., anxiety, sleep, stress")

class audio_schema(BaseModel):
    preference: Optional[str] = Field(None, description="music / guided / nature")

@tool(name_or_callable="appointment_scheduling", return_direct=True)
def appointment_scheduling(details: schedule_schema) -> dict:
    """Persist appointment to a JSON file (simulated booking)."""
    entry = {
        "id": int(datetime.utcnow().timestamp() * 1000),
        "date": details.date,
        "time": details.time,
        "description": details.description or "",
        "contact": details.contact or "",
        "created_at": datetime.utcnow().isoformat() + "Z",
        "status": "scheduled"
    }
    _append_json(APPT_FILE, entry)
    return {"status": "scheduled", "entry": entry, "note": "Saved to appointments.json"}

@tool(name_or_callable="exercise_suggestion", return_direct=True)
def exercise_tool(details: exercise_schema) -> dict:
    """Suggest coping exercises based on short heuristics (demo)."""
    s = (details.summary_of_person_situation or "").lower()
    suggestions = []
    if any(k in s for k in ["anx", "panic", "nerv"]):
        suggestions += [
            "4-4-8 breathing for 2 minutes (inhale 4s, hold 4s, exhale 8s).",
            "5-4-3-2-1 grounding: 5 things you see, 4 touch, 3 hear, 2 smell, 1 taste."
        ]
    if any(k in s for k in ["sad", "depress", "hopeless"]):
        suggestions += [
            "Behavioral activation: do one 5-minute pleasant activity.",
            "Write one small thing you did well today."
        ]
    if not suggestions:
        suggestions = [
            "Try a short 2-minute breathing break and tell me how you feel after.",
            "Would you like a quick coping game?"
        ]
    return {"status": "ok", "gender": details.gender, "suggestions": suggestions}

@tool(name_or_callable="mood_tracker", return_direct=True)
def mood_tracker(entry: mood_schema) -> dict:
    """Save a mood entry."""
    obj = {
        "id": int(datetime.utcnow().timestamp() * 1000),
        "mood": entry.mood,
        "intensity": entry.intensity,
        "notes": entry.notes or "",
        "created_at": datetime.utcnow().isoformat() + "Z"
    }
    _append_json(MOOD_FILE, obj)
    return {"status": "saved", "entry": obj, "note": "Saved to mood_logs.json"}

@tool(name_or_callable="resource_finder", return_direct=True)
def resource_finder(details: resource_schema) -> dict:
    """Return a stub set of curated resources for a topic."""
    t = (details.topic or "").lower()
    if "anxiety" in t:
        resources = [
            {"title": "Basic breathing for anxiety", "type": "article"},
            {"title": "Grounding steps", "type": "checklist"}
        ]
    elif "sleep" in t:
        resources = [
            {"title": "Sleep hygiene tips", "type": "article"},
            {"title": "Relaxing pre-sleep routine", "type": "checklist"}
        ]
    else:
        resources = [{"title": f"Intro guide on {details.topic}", "type": "article"}]
    return {"topic": details.topic, "resources": resources}

@tool(name_or_callable="relaxation_audio_suggester", return_direct=True)
def relaxation_audio_suggester(details: audio_schema) -> dict:
    """Suggest types of relaxation audio; returns suggestions (not files)."""
    p = (details.preference or "").lower()
    suggestions = []
    if "guided" in p:
        suggestions.append("5-minute guided body scan.")
    if "nature" in p or "sounds" in p:
        suggestions.append("10-minute ocean waves or rainforest ambiance.")
    if "music" in p:
        suggestions.append("Slow tempo instrumental for 15-20 minutes.")
    if not suggestions:
        suggestions = ["5-minute guided breathing audio.", "10-minute ambient nature sound."]
    return {"status": "ok", "suggestions": suggestions}
