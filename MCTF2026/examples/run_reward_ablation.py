import argparse
import ast
import os
import subprocess
import sys
from typing import Dict, Any


def parse_last_behavior_eval(stdout: str) -> Dict[str, Any]:
    lines = [line.strip() for line in stdout.splitlines() if "Behavior eval @ step" in line]
    if not lines:
        return {}
    last = lines[-1]
    payload = last.split(":", 1)[-1].strip()
    try:
        return ast.literal_eval(payload)
    except Exception:
        return {}


def aggregate_team_metrics(metrics: Dict[str, Any]) -> Dict[str, float]:
    if not metrics:
        return {}
    keys = [
        "oob_entries",
        "oob_dwell_steps",
        "flag_pickups",
        "flag_drops",
        "flag_captures",
        "near_flag_conversion",
        "episode_reward",
    ]
    agents = sorted(metrics.keys())
    out = {}
    for k in keys:
        vals = [float(metrics[a].get(k, 0.0)) for a in agents]
        out[k] = sum(vals) / max(1, len(vals))
    return out


def run_training(repo_root: str, reward_fn: str, total_timesteps: int, num_workers: int, num_steps: int, eval_interval: int, eval_games: int) -> Dict[str, Any]:
    train_path = os.path.join(repo_root, "examples", "train.py")
    cmd = [
        sys.executable,
        train_path,
        "--reward-fn", reward_fn,
        "--total-timesteps", str(total_timesteps),
        "--num-workers", str(num_workers),
        "--num-steps", str(num_steps),
        "--eval-interval", str(eval_interval),
        "--eval-games", str(eval_games),
        "--archive-existing-artifacts", "True",
    ]
    proc = subprocess.run(cmd, cwd=repo_root, capture_output=True, text=True)
    if proc.returncode != 0:
        return {"ok": False, "returncode": proc.returncode, "stderr": proc.stderr, "stdout": proc.stdout}
    behavior = parse_last_behavior_eval(proc.stdout)
    return {
        "ok": True,
        "reward_fn": reward_fn,
        "behavior_by_agent": behavior,
        "team_avg": aggregate_team_metrics(behavior),
        "stdout": proc.stdout,
    }


def main():
    parser = argparse.ArgumentParser(description="Run baseline vs shaped reward training ablation.")
    parser.add_argument("--repo-root", default=os.path.dirname(os.path.abspath(__file__)))
    parser.add_argument("--total-timesteps", type=int, default=120000)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--num-steps", type=int, default=400)
    parser.add_argument("--eval-interval", type=int, default=5)
    parser.add_argument("--eval-games", type=int, default=2)
    args = parser.parse_args()

    repo_root = args.repo_root
    if os.path.basename(repo_root).lower() == "examples":
        repo_root = os.path.dirname(repo_root)

    baseline = run_training(
        repo_root=repo_root,
        reward_fn="caps_and_grabs",
        total_timesteps=args.total_timesteps,
        num_workers=args.num_workers,
        num_steps=args.num_steps,
        eval_interval=args.eval_interval,
        eval_games=args.eval_games,
    )
    shaped = run_training(
        repo_root=repo_root,
        reward_fn="mctf_individual_shaping",
        total_timesteps=args.total_timesteps,
        num_workers=args.num_workers,
        num_steps=args.num_steps,
        eval_interval=args.eval_interval,
        eval_games=args.eval_games,
    )

    print("=== Baseline (caps_and_grabs) ===")
    print(baseline.get("team_avg", baseline))
    print("=== Shaped (mctf_individual_shaping) ===")
    print(shaped.get("team_avg", shaped))

    if baseline.get("ok") and shaped.get("ok"):
        b = baseline["team_avg"]
        s = shaped["team_avg"]
        print("=== Delta (shaped - baseline) ===")
        for key in sorted(set(b.keys()).union(s.keys())):
            print(f"{key}: {s.get(key, 0.0) - b.get(key, 0.0):.6f}")


if __name__ == "__main__":
    main()
