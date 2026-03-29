---
title: GreenWave Emergency Intersection Priority
emoji: 🚑
colorFrom: red
colorTo: green
sdk: docker
pinned: false
license: mit
tags:
  - openenv
  - reinforcement-learning
  - traffic
  - emergency-vehicles
---

# 🚦 GreenWave — Emergency Vehicle Priority Intersection

An **OpenEnv-compliant** environment where AI agents learn to manage a 4-way signalized intersection, dynamically preempting traffic signals to clear the path for ambulances and fire trucks — without causing gridlock for regular commuters.

## 🌍 Motivation

Every year, delayed emergency vehicles cost lives. Signal preemption systems (like Opticom) exist, but they rely on fixed rules. This environment lets agents learn *adaptive* policies: when to preempt, how long to hold the green, and how to recover normal traffic flow after an emergency — across wildly varying traffic conditions.

## 🧠 Environment Overview

| Parameter | Value |
|---|---|
| Simulation step | 5 simulated seconds |
| Intersection | 4-way (NORTH / SOUTH / EAST / WEST) |
| EV detection range | 200 metres |
| EV speed | 14 m/s (~50 km/h) |
| Max episode length | 60–120 steps |

## 📡 Observation Space

```json
{
  "lanes": {
    "NORTH": {
      "signal": "GREEN | RED | YELLOW",
      "queue_length": 3,
      "ev_detected": true,
      "ev_distance_m": 142.5,
      "ev_type": "AMBULANCE",
      "avg_wait_time_s": 22.0,
      "ev_wait_time_s": 0.0
    },
    ...
  },
  "current_green_lane": "NORTH",
  "time_step": 12,
  "episode_time_s": 60.0,
  "total_ev_crossings": 1,
  "total_ev_stops": 0,
  "active_ev_count": 1,
  "global_avg_wait_s": 18.3
}
```

## 🎮 Action Space

| Action | Parameters | Description |
|---|---|---|
| `switch_signal` | `lane_id: NORTH\|SOUTH\|EAST\|WEST` | Switch green to specified lane (via yellow transition) |
| `hold_green` | `duration: int [1–60]` | Lock current green signal for N seconds |

## 🏆 Reward Function

| Event | Reward |
|---|---|
| EV moving (per second) | **+10** |
| EV forced to stop | **−50** |
| Standard car waiting (per 10s) | **−0.1** |
| EV successfully crosses | **+100** |
| Full gridlock detected | **−200** |

## 📋 Tasks

### Task 1 — Easy 🟢
**Single ambulance from NORTH.** Light traffic. Learn basic signal preemption.
- 1 EV, spawn at step 5
- 30% standard vehicle spawn rate
- Max 60 steps

### Task 2 — Medium 🟡
**Two EVs from opposing directions under heavy traffic.**
- 2 EVs (NORTH + EAST), staggered spawns
- 55% spawn rate, busier queues
- Max 100 steps

### Task 3 — Hard 🔴
**Rush hour — 3 EVs cascading from all directions.**
- 3 EVs (NORTH, WEST, SOUTH), tight windows
- 75% spawn rate, gridlock risk
- Max 120 steps

## 🚀 Quick Start

### Docker

```bash
docker build -t greenwave .
docker run -p 7860:7860 greenwave
```

### Local Python

```bash
pip install -r requirements.txt
uvicorn app.main:app --port 7860 --reload
```

### Run Baseline Inference

```bash
export API_BASE_URL="https://api-inference.huggingface.co/v1"
export MODEL_NAME="Qwen/Qwen2.5-72B-Instruct"
export HF_TOKEN="hf_..."
export ENV_HOST="http://localhost:7860"

python inference.py
```

## 🔌 API Reference

| Endpoint | Method | Description |
|---|---|---|
| `/reset` | POST | Start new episode |
| `/step` | POST | Take action |
| `/state/{session_id}` | GET | Raw environment state |
| `/grade/{session_id}` | POST | Score completed episode (0.0–1.0) |
| `/tasks` | GET | List tasks |
| `/action_space` | GET | Action space schema |
| `/observation_space` | GET | Observation space schema |
| `/health` | GET | Health check |

### Example: Full Episode Loop

```python
import requests

BASE = "http://localhost:7860"

# Reset
r = requests.post(f"{BASE}/reset", json={"task_id": "task_1", "seed": 42})
session_id = r.json()["session_id"]

done = False
while not done:
    # Your agent logic here
    action = {"action_type": "switch_signal", "lane_id": "NORTH"}
    r = requests.post(f"{BASE}/step", json={"session_id": session_id, "action": action})
    data = r.json()
    done = data["done"]

# Grade
score = requests.post(f"{BASE}/grade/{session_id}").json()
print(f"Score: {score['result']['score']}")
```

## 📊 Baseline Scores

Heuristic (EV-aware) agent — deterministic, seed=42:

| Task | Score | EV Crossings | EV Stops | Passed |
|---|---|---|---|---|
| task_1 (easy) | 0.800 | 1/1 | 0 | ✅ |
| task_2 (medium) | 0.782 | 2/2 | 0 | ✅ |
| task_3 (hard) | 0.782 | 3/3 | 0 | ✅ |
| **Average** | **0.788** | | | **3/3** |

Naive agent (hold green only):

| Task | Score | EV Crossings | Passed |
|---|---|---|---|
| task_1 | 1.000 | 1/1 | ✅ |
| task_2 | 0.482 | 1/2 | ❌ |
| task_3 | 0.415 | 1/3 | ❌ |

*Smart EV-aware policy clearly outperforms naive on multi-EV tasks.*

## 📁 Project Structure

```
greenwave/
├── app/
│   ├── main.py          # FastAPI server
│   ├── environment.py   # Simulation engine
│   └── models.py        # Pydantic typed models
├── static/
│   └── index.html       # Dashboard UI
├── inference.py         # Baseline inference script
├── openenv.yaml         # OpenEnv metadata
├── Dockerfile
├── requirements.txt
└── README.md
```

## License

MIT
