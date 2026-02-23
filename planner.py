import google.generativeai as genai
import os
import json

class VLMPlanner:
    def __init__(self):

        api_key = os.environ.get("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError("Please set GOOGLE_API_KEY environment variable")
        
        genai.configure(api_key=api_key)

        self.model = genai.GenerativeModel(
            "models/gemini-2.0-flash",
            generation_config={"response_mime_type": "application/json"}
        )
        
        self.system_prompt = """
        You are a robotic manipulator planner.
        
        INPUTS:
        1. Instruction: Natural language command.
        2. Scene: JSON list of objects with keys "color" and "pose" ([x, y]).
        
        OUTPUT:
        Return ONLY a JSON object (no code fences) with the shape:
        {
          "plan": [
            {"skill": "pick", "obj": "<color>"},
            {"skill": "place_on", "obj": "<color>", "ref": "<color>"},
            {"skill": "place_on_table", "obj": "<color>"},
            {"skill": "reset"},
            {"skill": "reset_all"}
          ]
        }
        
        SKILLS:
        - pick: requires "obj" referencing a color string present in Scene.
        - place_on: requires "obj" (the item being moved) and "ref" (destination color).
        - place_on_table: requires "obj" (the item to place back at its original location). 
          - If you choose this skill, assume the robot should pick that object first (no need to add a separate pick step).
        - reset: returns the robot to its default pose; no additional fields.
        - reset_all: fully resets the entire environment to the initial state; no additional fields.
        
        RULES:
        - Colors must exactly match entries in the Scene list.
        - Use only the fields specified above; never output coordinates.
        - Keep the order of steps identical to the execution order.
        - Use "reset" or "reset_all" ONLY if the user instruction explicitly requests a reset.
        - If the instruction cannot be fulfilled, respond with {"plan": []}.
        
        EXAMPLE:
        Scene: [{"color": "red", "pose": [0.55, -0.1]}, {"color": "blue", "pose": [0.6, 0.2]}]
        Instruction: "Put the red block on the blue one"
        Response:
        {
          "plan": [
            {"skill": "pick", "obj": "red"},
            {"skill": "place_on", "obj": "red", "ref": "blue"}
          ]
        }
        """

    def get_plan(self, instruction, scene):
        # Combine everything into one message
        full_prompt = f"""
        {self.system_prompt}
        
        [CURRENT TASK]
        Scene Detected: {json.dumps(scene)}
        User Instruction: "{instruction}"
        
        Generate Plan:
        """
        
        try:
            response = self.model.generate_content(full_prompt)
            return json.loads(response.text)
        except Exception as e:
            print(f"VLM Error: {e}")
            # Return empty plan so main loop doesn't crash
            return {"plan": []}