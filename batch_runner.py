import argparse
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt

from sim import SimEnv
from perception import Perception
from planner import VLMPlanner
from checker import StateChecker


def parse_args():
    parser = argparse.ArgumentParser(description="Run scripted manipulation scenarios.")
    parser.add_argument(
        "-c",
        "--config",
        type=Path,
        required=True,
        help="Path to JSON file containing a list of scenarios.",
    )
    parser.add_argument(
        "--use-gt-scene",
        action="store_true",
        default=False,
        help="Bypass perception and use ground-truth block poses.",
    )
    parser.add_argument(
        "--log",
        type=Path,
        default=Path("log.json"),
        help="Where to save self-check answers (JSON list).",
    )
    parser.add_argument(
        "--plot",
        type=Path,
        default=Path("log_plot.png"),
        help="Where to save the success-rate bar plot.",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.0,
        help="Seconds to sleep between scenarios (helps avoid API rate limits).",
    )
    return parser.parse_args()


def load_scenarios(path: Path):
    with path.open() as fh:
        data = json.load(fh)
    if not isinstance(data, list):
        raise ValueError("Scenario config must be a list of objects.")
    return data


def refresh_scene(env, eyes, use_gt):
    if use_gt:
        scene = env.get_ground_truth_scene()
    else:
        rgb = env.get_cam_image()
        scene = eyes.analyze(rgb)
    color_to_pose = {obj["color"]: obj["pose"] for obj in scene}
    return scene, color_to_pose


def run_scenario(env, eyes, planner, inspector, scenario, use_gt):
    user_prompt = scenario.get("user", "")
    instruction = scenario.get("instruction")
    self_check = scenario.get("self_check", "")
    case_name = scenario.get("case", instruction or "unknown-case")
    if not instruction:
        print("Skipping scenario without an instruction.")
        return None

    print("\n==============================")
    print(f"User prompt: {user_prompt}")

    scene, color_to_pose = refresh_scene(env, eyes, use_gt)
    initial_pose = dict(color_to_pose)
    print(f"Scene: {scene}")

    t0 = time.time()
    plan = planner.get_plan(instruction, scene)
    plan_latency = time.time() - t0
    print(f"Instruction: {instruction}")
    print(f"Assistant plan: {plan}")
    print(f"Plan latency: {plan_latency:.2f} s")

    def update_scene(update_initial=False):
        nonlocal scene, color_to_pose, initial_pose
        scene, color_to_pose = refresh_scene(env, eyes, use_gt)
        if update_initial:
            initial_pose = dict(color_to_pose)

    for step in plan.get("plan", plan.get("steps", [])):
        skill = step.get("skill")
        print(f"Executing skill: {step}")

        if skill == "pick":
            color = step.get("obj")
            coords = color_to_pose.get(color)
            if coords is None:
                print(f"Skip pick: unknown object '{color}'")
                continue
            env.execute_pick(coords)
            update_scene()
        elif skill == "place_on":
            ref = step.get("ref")
            coords = color_to_pose.get(ref)
            if coords is None:
                print(f"Skip place_on: unknown reference '{ref}'")
                continue
            env.execute_place(coords)
            update_scene()
        elif skill == "place_on_table":
            color = step.get("obj")
            coords = initial_pose.get(color)
            if coords is None:
                print(f"Skip place_on_table: no known pose for '{color}'")
                continue
            env.execute_place(coords)
            update_scene()
        elif skill == "place":
            coords = step.get("arg")
            if coords is None:
                print("Skip place: missing coordinates")
                continue
            env.execute_place(coords)
            update_scene()
        elif skill == "reset":
            print("Resetting robot pose.")
            env.reset_robot_pose()
            update_scene()
        elif skill == "reset_all":
            print("Resetting entire environment.")
            env.reset_env()
            update_scene(update_initial=True)
        else:
            print(f"Unknown skill '{skill}', skipping.")

    print("Scenario execution done.")

    if self_check:
        time.sleep(5)
        side_rgb = env.get_side_cam_image()
        answer = inspector.inspect(side_rgb, self_check)
        log_entry = {
            "user": user_prompt,
            "instruction": instruction,
            "case": case_name,
            "plan_latency_sec": plan_latency,
            "self_check": self_check,
            "answer": answer,
            "scene": scene,
            "success": answer.strip().lower().startswith("yes"),
        }
        print(f"Self-check '{self_check}' => {answer}")
        return log_entry
    return None


def save_log(entries, path: Path):
    if not entries:
        print("No self-check entries to log.")
        return
    with path.open("w") as fh:
        json.dump(entries, fh, indent=2)
    print(f"Wrote {len(entries)} log entries to {path}")


def generate_bar_plot(log_path: Path, plot_path: Path):
    if not log_path.exists():
        print(f"Log file {log_path} not found; skipping plot.")
        return
    with log_path.open() as fh:
        entries = json.load(fh)
    if not entries:
        print("Log file empty; skipping plot.")
        return

    case_order = []
    yes_counts = {}
    for entry in entries:
        case = entry.get("case") or entry.get("instruction") or "unknown-case"
        if case not in case_order:
            case_order.append(case)
        success = entry.get("success")
        if success is None:
            success = entry.get("answer", "").strip().lower().startswith("yes")
        if success:
            yes_counts[case] = yes_counts.get(case, 0) + 1

    if not case_order:
        print("No cases found; skipping plot.")
        return

    values = [yes_counts.get(case, 0) for case in case_order]
    plt.figure(figsize=(max(6, len(case_order)), 4.5))
    plt.bar(case_order, values, color="#4CAF50")
    plt.xlabel("Cases")
    plt.ylabel("Success Rate")
    plt.title("Self-check Success (Yes count)")
    plt.ylim(0, max(values + [1]))
    plt.tight_layout()
    plt.savefig(plot_path)
    plt.close()
    print(f"Saved bar plot to {plot_path}")

def main():
    args = parse_args()
    scenarios = load_scenarios(args.config)
    env = SimEnv(gui=True)
    eyes = Perception()
    planner = VLMPlanner()
    inspector = StateChecker()

    log_entries = []
    for scenario in scenarios:
        entry = run_scenario(
            env, eyes, planner, inspector, scenario, args.use_gt_scene
        )
        if entry:
            log_entries.append(entry)
        if args.delay > 0:
            print(f"Sleeping for {args.delay:.2f}s before next scenario...")
            time.sleep(args.delay)

    save_log(log_entries, args.log)
    generate_bar_plot(args.log, args.plot)


if __name__ == "__main__":
    main()

