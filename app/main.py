"""
GreenWave FastAPI Server — OpenEnv-compliant REST API
"""

from __future__ import annotations
import os
import uuid
from typing import Dict, Optional, Any
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from app.models import Action, Observation, Reward, TaskResult
from app.environment import IntersectionEnv

app = FastAPI(
    title="GreenWave — Emergency Intersection Priority",
    description="OpenEnv environment for training AI agents to prioritize emergency vehicles at 4-way intersections.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Session store ────────────────────────────────────────────────────────────

_sessions: Dict[str, IntersectionEnv] = {}
_DEFAULT_TASK = "task_1"
_VALID_TASKS = ["task_1", "task_2", "task_3"]


def _get_env(session_id: str) -> IntersectionEnv:
    if session_id not in _sessions:
        raise HTTPException(404, f"Session '{session_id}' not found. Call /reset first.")
    return _sessions[session_id]


# ── Request/Response wrappers ────────────────────────────────────────────────

class ResetRequest(BaseModel):
    task_id: Optional[str] = "task_1"
    seed: Optional[int] = None
    session_id: Optional[str] = None


class ResetResponse(BaseModel):
    session_id: str
    observation: Observation
    task_id: str
    task_description: str


class StepRequest(BaseModel):
    session_id: str
    action: Action


class StepResponse(BaseModel):
    observation: Observation
    reward: Reward
    done: bool
    info: Dict[str, Any]


class GradeResponse(BaseModel):
    session_id: str
    result: TaskResult


# ── OpenEnv core endpoints ───────────────────────────────────────────────────

@app.post("/reset", response_model=ResetResponse)
def reset(req: ResetRequest):
    """Reset the environment and start a new episode."""
    task_id = req.task_id or _DEFAULT_TASK
    if task_id not in _VALID_TASKS:
        raise HTTPException(400, f"Invalid task_id. Choose from: {_VALID_TASKS}")

    session_id = req.session_id or str(uuid.uuid4())
    env = IntersectionEnv(task_id=task_id, seed=req.seed)
    obs = env.reset()
    _sessions[session_id] = env

    return ResetResponse(
        session_id=session_id,
        observation=obs,
        task_id=task_id,
        task_description=env._task_config["description"],
    )


@app.post("/step", response_model=StepResponse)
def step(req: StepRequest):
    """Take an action in the environment."""
    env = _get_env(req.session_id)
    if env._done:
        raise HTTPException(400, "Episode is done. Call /reset to start a new episode.")
    try:
        obs, reward, done, info = env.step(req.action)
    except Exception as e:
        raise HTTPException(422, str(e))
    return StepResponse(observation=obs, reward=reward, done=done, info=info)


@app.get("/state/{session_id}")
def state(session_id: str):
    """Return the current raw state of the environment."""
    env = _get_env(session_id)
    return env.state()


@app.post("/grade/{session_id}", response_model=GradeResponse)
def grade(session_id: str):
    """Grade the completed episode and return a score 0.0–1.0."""
    env = _get_env(session_id)
    result = env.grade()
    return GradeResponse(session_id=session_id, result=result)


@app.get("/tasks")
def list_tasks():
    """List available tasks with descriptions."""
    return {
        "tasks": [
            {
                "task_id": "task_1",
                "difficulty": "easy",
                "description": "Single ambulance approaching from NORTH. Keep wait times low.",
                "max_steps": 60,
                "ev_count": 1,
                "passing_score": 0.5,
            },
            {
                "task_id": "task_2",
                "difficulty": "medium",
                "description": "Two EVs from opposite directions with heavy traffic.",
                "max_steps": 100,
                "ev_count": 2,
                "passing_score": 0.5,
            },
            {
                "task_id": "task_3",
                "difficulty": "hard",
                "description": "Rush hour — 3 EVs, all directions, cascading arrivals. Do not gridlock.",
                "max_steps": 120,
                "ev_count": 3,
                "passing_score": 0.5,
            },
        ]
    }


@app.get("/action_space")
def action_space():
    return {
        "action_types": [
            {
                "name": "switch_signal",
                "description": "Switch the green signal to a specific lane.",
                "parameters": {
                    "lane_id": {
                        "type": "string",
                        "enum": ["NORTH", "SOUTH", "EAST", "WEST"],
                        "required": True,
                    }
                },
            },
            {
                "name": "hold_green",
                "description": "Hold the current green signal for a specified duration.",
                "parameters": {
                    "duration": {
                        "type": "integer",
                        "min": 1,
                        "max": 60,
                        "description": "Seconds to hold green",
                        "required": True,
                    }
                },
            },
        ]
    }


@app.get("/observation_space")
def observation_space():
    return {
        "type": "object",
        "fields": {
            "lanes": {
                "type": "dict[LaneId, LaneState]",
                "description": "State of each of the 4 lanes (NORTH/SOUTH/EAST/WEST)",
                "lane_fields": {
                    "signal": "RED | GREEN | YELLOW",
                    "queue_length": "int ≥ 0",
                    "ev_detected": "bool — EV within 200m",
                    "ev_distance_m": "float | null — EV distance",
                    "ev_type": "AMBULANCE | FIRE_TRUCK | null",
                    "avg_wait_time_s": "float — average standard vehicle wait",
                    "ev_wait_time_s": "float — total EV stopped time",
                },
            },
            "current_green_lane": "string | null",
            "time_step": "int",
            "episode_time_s": "float — simulated seconds elapsed",
            "total_ev_crossings": "int",
            "total_ev_stops": "int",
            "active_ev_count": "int",
            "global_avg_wait_s": "float",
        },
    }


@app.get("/health")
def health():
    return {"status": "ok", "service": "GreenWave", "version": "1.0.0"}


@app.get("/", response_class=HTMLResponse)
def root():
    return FileResponse("static/index.html")


# Mount static files
if os.path.exists("static"):
    app.mount("/static", StaticFiles(directory="static"), name="static")
