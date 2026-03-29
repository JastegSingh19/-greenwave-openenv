#!/usr/bin/env python3
"""
GreenWave — Baseline Inference Script
Runs an LLM agent against all 3 tasks using the OpenAI client.

Required environment variables:
  API_BASE_URL   - LLM API base URL (e.g. https://api-inference.huggingface.co/v1)
  MODEL_NAME     - Model identifier  (e.g. Qwen/Qwen2.5-72B-Instruct)
  HF_TOKEN       - Hugging Face / API token (also accepts OPENAI_API_KEY)
  ENV_HOST       - GreenWave server URL (default: http://localhost:7860)

Usage:
  python inference.py
  python inference.py --task task_1
  python inference.py --host http://your-hf-space.hf.space
"""

import os
import sys
import json
import time
import argparse
import requests
from typing import Dict, Any, Optional

from openai import OpenAI

# ── Config ────────────────────────────────────────────────────────────────────

API_BASE_URL = os.environ.get("API_BASE_URL", "https://api-inference.huggingface.co/v1")
MODEL_NAME   = os.environ.get("MODEL_NAME",   "Qwen/Qwen2.5-72B-Instruct")
# Accept both HF_TOKEN (primary) and OPENAI_API_KEY (OpenAI-compatible fallback)
HF_TOKEN     = (os.environ.get("HF_TOKEN") or
                os.environ.get("OPENAI_API_KEY") or "")

ENV_HOST     = os.environ.get("ENV_HOST",     "http://localhost:7860")

# Hard wall: abort after 18 min to stay within the 20-min infra limit
GLOBAL_TIMEOUT_S = 18 * 60
_SCRIPT_START    = time.time()

TASKS        = ["task_1", "task_2", "task_3"]
MAX_STEPS    = 120   # safety ceiling
SEED         = 42


def build_client() -> OpenAI:
    if not HF_TOKEN:
        print("[WARN] HF_TOKEN not set — unauthenticated requests may fail.")
    return OpenAI(base_url=API_BASE_URL, api_key=HF_TOKEN or "dummy")


def build_system_prompt() -> str:
    return """You are an expert traffic signal controller managing a 4-way intersection.
Your goal is to prioritize Emergency Vehicles (ambulances, fire trucks) while preventing gridlock for regular commuters.

ENVIRONMENT:
- 4 lanes: NORTH, SOUTH, EAST, WEST
- Each lane has a traffic signal: RED, GREEN, or YELLOW
- Only ONE lane can be GREEN at a time
- Emergency Vehicles (EVs) approach from a distance of ~200m
- Simulation advances 5 seconds per step

ACTIONS (respond with valid JSON only):
  {"action_type": "switch_signal", "lane_id": "<NORTH|SOUTH|EAST|WEST>"}
  {"action_type": "hold_green", "duration": <seconds 1-60>}

REWARD STRUCTURE:
  +10 per second EV is moving
  -50 if EV is forced to stop
  -1 per 10 seconds standard cars wait
  +100 when EV successfully crosses
  -200 if full gridlock detected

STRATEGY TIPS:
1. If an EV is detected (ev_detected=true), immediately switch signal to that lane.
2. Use hold_green to lock the signal for EVs approaching fast.
3. After EV clears, return to serving the most congested lane.
4. Watch global_avg_wait_s — if it exceeds ~90s, standard cars need attention.

Respond ONLY with a single JSON action object. No explanation, no markdown.
"""


def build_user_prompt(obs: Dict, step: int) -> str:
    lanes_summary = []
    ev_alerts = []
    for lane_id, lane in obs["lanes"].items():
        s = f"  {lane_id}: signal={lane['signal']}, queue={lane['queue_length']}"
        if lane["ev_detected"]:
            dist = f"{lane['ev_distance_m']:.1f}m" if lane["ev_distance_m"] else "at intersection"
            s += f", ⚠️ EV={lane['ev_type']} @ {dist}"
            ev_alerts.append(lane_id)
        if lane["avg_wait_time_s"] > 0:
            s += f", avg_wait={lane['avg_wait_time_s']:.0f}s"
        lanes_summary.append(s)

    alert_str = f"🚨 EV ALERT in lanes: {', '.join(ev_alerts)}" if ev_alerts else "No active EVs"
    return f"""Step {step} | Time: {obs['episode_time_s']:.0f}s | {alert_str}
Current green: {obs['current_green_lane']}
EV crossings: {obs['total_ev_crossings']} | EV stops: {obs['total_ev_stops']}
Global avg wait: {obs['global_avg_wait_s']:.1f}s

LANE STATUS:
{chr(10).join(lanes_summary)}

What is your action?"""


def parse_action(text: str) -> Dict:
    """Parse LLM output to action dict."""
    text = text.strip()
    # Strip markdown fences if present
    if "```" in text:
        text = text.split("```")[1] if "```json" not in text else text.split("```json")[1]
        text = text.split("```")[0]
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Fallback: try to extract JSON from text
        import re
        m = re.search(r'\{[^}]+\}', text)
        if m:
            try:
                return json.loads(m.group())
            except:
                pass
    # Default safe action
    return {"action_type": "hold_green", "duration": 10}


def run_task(client: OpenAI, task_id: str, host: str) -> Dict[str, Any]:
    print(f"\n{'='*60}")
    print(f"  Running {task_id.upper()}")
    print(f"{'='*60}")

    # Reset environment
    resp = requests.post(f"{host}/reset", json={"task_id": task_id, "seed": SEED})
    resp.raise_for_status()
    data = resp.json()
    session_id = data["session_id"]
    obs = data["observation"]
    print(f"  Task: {data['task_description']}")
    print(f"  Session: {session_id}")

    messages = [{"role": "system", "content": build_system_prompt()}]
    step = 0
    done = False
    cumulative_reward = 0.0

    while not done and step < MAX_STEPS:
        # ── Global timeout guard (18-min hard wall) ───────────────────────
        if time.time() - _SCRIPT_START > GLOBAL_TIMEOUT_S:
            print(f"  [WARN] Global 18-min timeout reached — stopping early.")
            break

        # Build user message
        user_msg = build_user_prompt(obs, step)
        messages.append({"role": "user", "content": user_msg})

        # Query LLM
        try:
            llm_resp = client.chat.completions.create(
                model=MODEL_NAME,
                messages=messages,
                max_tokens=100,
                temperature=0.1,
            )
            raw_action = llm_resp.choices[0].message.content or ""
        except Exception as e:
            print(f"  [WARN] LLM error at step {step}: {e}. Using fallback action.")
            raw_action = '{"action_type": "hold_green", "duration": 10}'

        action_dict = parse_action(raw_action)
        messages.append({"role": "assistant", "content": raw_action})

        # Step environment
        step_resp = requests.post(f"{host}/step", json={
            "session_id": session_id,
            "action": action_dict,
        })
        if step_resp.status_code != 200:
            print(f"  [ERROR] Step failed: {step_resp.text}")
            break

        step_data = step_resp.json()
        obs = step_data["observation"]
        reward = step_data["reward"]
        done = step_data["done"]
        cumulative_reward += reward["total"]
        step += 1

        # Progress log
        ev_flag = "🚨" if obs["active_ev_count"] > 0 else "  "
        print(f"  {ev_flag} Step {step:3d} | R={reward['total']:+7.1f} | CumR={cumulative_reward:+8.1f} | "
              f"EVx={obs['total_ev_crossings']} | EVs={obs['total_ev_stops']} | "
              f"green={obs['current_green_lane']} | action={action_dict}")

    # Grade
    grade_resp = requests.post(f"{host}/grade/{session_id}")
    grade_resp.raise_for_status()
    grade_data = grade_resp.json()
    result = grade_data["result"]

    print(f"\n  ── GRADE ──────────────────────────────")
    print(f"  Score:          {result['score']:.4f}")
    print(f"  Passed:         {'✅' if result['passed'] else '❌'}")
    for k, v in result["metrics"].items():
        print(f"  {k:<28} {v}")

    return {
        "task_id": task_id,
        "score": result["score"],
        "passed": result["passed"],
        "metrics": result["metrics"],
        "steps_taken": step,
        "cumulative_reward": cumulative_reward,
    }


def main():
    parser = argparse.ArgumentParser(description="GreenWave Baseline Inference")
    parser.add_argument("--task", choices=TASKS + ["all"], default="all")
    parser.add_argument("--host", default=ENV_HOST)
    args = parser.parse_args()

    client = build_client()
    tasks_to_run = TASKS if args.task == "all" else [args.task]

    # Health check
    try:
        h = requests.get(f"{args.host}/health", timeout=10)
        print(f"✅ Environment healthy: {h.json()}")
    except Exception as e:
        print(f"❌ Cannot reach environment at {args.host}: {e}")
        sys.exit(1)

    results = []
    start_time = time.time()

    for task_id in tasks_to_run:
        try:
            r = run_task(client, task_id, args.host)
            results.append(r)
        except Exception as e:
            print(f"[ERROR] Task {task_id} failed: {e}")
            results.append({"task_id": task_id, "score": 0.0, "passed": False, "error": str(e)})

    elapsed = time.time() - start_time

    print(f"\n{'='*60}")
    print("  FINAL BASELINE SCORES")
    print(f"{'='*60}")
    total_score = 0.0
    for r in results:
        status = "✅" if r.get("passed") else "❌"
        score = r.get("score", 0.0)
        total_score += score
        print(f"  {status} {r['task_id']:<12} score={score:.4f}")

    avg = total_score / len(results) if results else 0.0
    print(f"\n  Average score: {avg:.4f}")
    print(f"  Total runtime: {elapsed:.1f}s")

    # Dump JSON summary
    summary = {
        "model": MODEL_NAME,
        "seed": SEED,
        "results": results,
        "average_score": avg,
        "runtime_s": round(elapsed, 2),
    }
    with open("baseline_scores.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n  Results saved to baseline_scores.json")

    return 0 if all(r.get("passed", False) for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
