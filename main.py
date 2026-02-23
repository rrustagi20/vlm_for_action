import time

from sim import SimEnv
from perception import Perception
from planner import VLMPlanner
from checker import StateChecker

USE_GT_SCENE = False


def main():
    env = SimEnv(gui=True)
    eyes = Perception()
    brain = VLMPlanner()
    inspector = StateChecker()
    
    while True:
        # 1. Wait for user
        input("\nUser:")
        
        # 2. Perception
        if USE_GT_SCENE:
            scene = env.get_ground_truth_scene()
            print(f"Scene (GT): {scene}")
        else:
            rgb = env.get_cam_image()
            scene = eyes.analyze(rgb)
            print(f"Scene: {scene}")
        
        # 3. Instruction
        user_input = input("Instruction: ")
        if user_input == 'q': break
        
        # 4. Plan
        plan = brain.get_plan(user_input, scene)
        print(f"Assistant: {plan}")
        
        # 5. EXECUTION LOOP
        color_to_pose = {obj["color"]: obj["pose"] for obj in scene}
        initial_pose = color_to_pose.copy()

        def refresh_scene(update_initial=False):
            nonlocal scene, color_to_pose, initial_pose
            if USE_GT_SCENE:
                scene = env.get_ground_truth_scene()
            else:
                rgb_latest = env.get_cam_image()
                scene = eyes.analyze(rgb_latest)
            color_to_pose = {obj["color"]: obj["pose"] for obj in scene}
            if update_initial:
                initial_pose = color_to_pose.copy()
        for step in plan.get("plan", plan.get("steps", [])):
            skill = step.get("skill")
            
            if skill == "pick":
                color = step.get("obj")
                coords = color_to_pose.get(color)
                if coords is None:
                    print(f"Skip pick: unknown object '{color}'")
                    continue
                env.execute_pick(coords)
                refresh_scene()
            elif skill == "place_on":
                ref = step.get("ref")
                coords = color_to_pose.get(ref)
                if coords is None:
                    print(f"Skip place: unknown reference '{ref}'")
                    continue
                env.execute_place(coords)
                refresh_scene()
            elif skill == "place_on_table":
                color = step.get("obj")
                start_coords = color_to_pose.get(color)
                if start_coords is None:
                    print(f"Skip place_on_table: unknown object '{color}'")
                    continue
                env.execute_pick(start_coords)
                refresh_scene()
                target_coords = initial_pose.get(color)
                if target_coords is None:
                    print(f"Skip place_on_table: no known initial pose for '{color}'")
                    continue
                env.execute_place(target_coords)
                refresh_scene()
            elif skill == "reset":
                print("Resetting robot pose.")
                env.reset_robot_pose()
                refresh_scene()
            elif skill == "reset_all":
                print("Resetting entire environment.")
                env.reset_env()
                refresh_scene(update_initial=True)
            elif skill == "place":
                coords = step.get("arg")
                if coords is None:
                    print("Skip place: missing coordinates")
                    continue
                env.execute_place(coords)
                refresh_scene()
                
        print("Execution Done.")

        if skill == "place_on_table" or skill == "place_on" or skill == "place" or skill == "pick":
            question = input("Self-check question (press Enter to skip): ").strip()
            if question:
                time.sleep(5)
                side_rgb = env.get_side_cam_image()
                answer = inspector.inspect(side_rgb, question)
                print(f"Inspector: {answer}")

if __name__ == "__main__":
    main()