import pybullet as p
import pybullet_data
import time
import math
import numpy as np


def _ortho_projection_matrix(left, right, bottom, top, near, far):
    """Return an OpenGL-style orthographic projection matrix as a flat list."""
    tx = -(right + left) / (right - left)
    ty = -(top + bottom) / (top - bottom)
    tz = -(far + near) / (far - near)
    return [
        2.0 / (right - left), 0.0, 0.0, 0.0,
        0.0, 2.0 / (top - bottom), 0.0, 0.0,
        0.0, 0.0, -2.0 / (far - near), 0.0,
        tx, ty, tz, 1.0,
    ]

class SimEnv:
    def __init__(self, gui=True):
        self.client = p.connect(p.GUI if gui else p.DIRECT)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -9.8)
        self.table_height = 0.63    
        #NOTE: table height is 0.63 so change z accordingly for everything
        p.loadURDF("plane.urdf")
        self.table = p.loadURDF("table/table.urdf", [0.5, 0, self.table_height - 0.63])
        
        # 2. Load Robot (Franka Panda)
        self.robot = p.loadURDF("franka_panda/panda.urdf", [0, 0, self.table_height], useFixedBase=True)
        # Panda En-Effector Index = 11. Fingers = [9, 10]
        self.ee_idx = 11
        self.fingers = [9, 10]
        self.initial_joint_positions = []
        for j in range(p.getNumJoints(self.robot)):
            # info = p.getJointInfo(self.robot, j)
            state = p.getJointState(self.robot, j)
            # print(j, info[1].decode(), state[0])
            self.initial_joint_positions.append(state[0])
        # 3. Camera Setup (Same as before)
        # Top-down view for perception
        self.view_matrix = p.computeViewMatrix(
            cameraEyePosition=[0.5, 0.0, self.table_height + 1.2],   # above the table center
            cameraTargetPosition=[0.5, 0.0, 0.0],# look straight down
            cameraUpVector=[0, 1, 0]
        )
        if hasattr(p, "computeProjectionMatrixOrtho"):
            self.proj_matrix = p.computeProjectionMatrixOrtho(-0.25, 0.25, -0.25, 0.25, 0.1, 2.0)
        else:
            self.proj_matrix = _ortho_projection_matrix(-0.25, 0.25, -0.25, 0.25, 0.1, 2.0)
        # Side/oblique camera for self-check snapshots
        self.side_view_matrix = p.computeViewMatrix(
            cameraEyePosition=[0.5, -0.8, self.table_height + 0.4],
            cameraTargetPosition=[0.5, 0.0, self.table_height + 0.05],
            cameraUpVector=[0, 0, 1],
        )
        self.side_proj_matrix = p.computeProjectionMatrixFOV(
            fov=60.0, aspect=1.0, nearVal=0.1, farVal=3.0
        )
        
        self.reset_env()

    def reset_env(self):
        # Reset Robot Joint Config
        self.reset_robot_pose()
            
        # Spawn Blocks (Red, Green, Blue)
        if hasattr(self, 'obj_ids'): 
            for uid in self.obj_ids: p.removeBody(uid)
        self.obj_ids = []
        
        positions = [[0.5, -0.1, 0.66], [0.5, 0.1, 0.66], [0.6, 0.0, 0.66]]
        colors = [[0.8, 0, 0, 1], [0, 0.8, 0, 1], [0, 0, 0.8, 1]]
        color_names = ["red", "green", "blue"]
        self.gt_scene = []

        for name, pos, col in zip(color_names, positions, colors):
            uid = p.loadURDF("cube_small.urdf", pos, globalScaling=1.0)
            p.changeVisualShape(uid, -1, rgbaColor=col)
            self.obj_ids.append(uid)
            self.gt_scene.append({"color": name, "pose": pos[:2]})
            
        # Let physics settle
        for _ in range(50): p.stepSimulation()

    def get_ground_truth_scene(self):
        return [obj.copy() for obj in self.gt_scene]
    
    def reset_robot_pose(self):
        """Reset all robot joints to their initial configuration."""
        for i, angle in enumerate(self.initial_joint_positions):
            p.resetJointState(self.robot, i, angle)
        # Clear any lingering constraints from magic grasp
        # self.detach_object()
    
    def get_cam_image(self):
        _, _, rgb, _, _ = p.getCameraImage(640, 640, self.view_matrix, self.proj_matrix, renderer=p.ER_TINY_RENDERER)
        return rgb

    def get_side_cam_image(self, crop_ratio=0.6):
        """Return a side-view RGB image, optionally cropped vertically."""
        width = 640
        height = 480
        _, _, rgb, _, _ = p.getCameraImage(
            width,
            height,
            self.side_view_matrix,
            self.side_proj_matrix,
            renderer=p.ER_TINY_RENDERER,
        )
        img = np.array(rgb, dtype=np.uint8).reshape(height, width, 4)[:, :, :3]
        if crop_ratio and 0 < crop_ratio < 1.0:
            crop_pixels = int((1 - crop_ratio) * height / 2)
            if crop_pixels > 0:
                img = img[crop_pixels : height - crop_pixels]
        return img

    # --- LOW LEVEL CONTROL ---
    # def move_to(self, target_pos):
    #     """
    #     Uses IK to move end-effector to target_pos (x, y, z)
    #     """
    #     # Orientation: Face gripper down (quaternion)
    #     orn = p.getQuaternionFromEuler([math.pi, 0, 0])
        
    #     # Calculate Joint Angles
    #     joint_poses = p.calculateInverseKinematics(
    #         self.robot, self.ee_idx, target_pos, orn,
    #         lowerLimits=[-2.9]*7, upperLimits=[2.9]*7,
    #         jointRanges=[5.8]*7, restPoses=[0]*7,
    #         maxNumIterations=20
    #     )
        
    #     # Apply Motor Control
    #     for i in range(7):
    #         p.setJointMotorControl2(self.robot, i, p.POSITION_CONTROL, joint_poses[i])
            
    #     # Step Simulation to Execute
    #     for _ in range(20): 
    #         p.stepSimulation()
    #         time.sleep(1./240.)

    def move_to(self, target_pos, add_lift=True, max_velocity=1.0):
        """Move end-effector along a (optionally lifted) Cartesian trajectory."""
        trajectory = self.generate_parabolic_trajectory(
            target_pos, add_lift=add_lift
        )
        for waypoint in trajectory:
            self.move2next_waypoint(waypoint, max_velocity=max_velocity)
    
    def generate_parabolic_trajectory(self, target, steps=100, lift=0.1, add_lift=True):
        # generate a parabolic trajectory between the current position and the target position
        current = np.array(p.getLinkState(self.robot, self.ee_idx)[0])
        target = np.array(target)
        alpha = 0.0

        if add_lift:
            lateral = np.linalg.norm((target - current)[:2])
            if lateral < 0.05 and target[2] < current[2]:
                # Pure vertical move downward: no extra lift
                alpha = 0.0
            else:
                z_peak = max(current[2], target[2]) + lift
                alpha = z_peak - 0.5*(current[2] + target[2])

        trajectory = []
        for t in np.linspace(0, 1, steps):
            pos = current + (target - current) * t
            pos[2] = (1 - t)*current[2] + t*target[2] + 4*alpha*t*(1 - t)
            trajectory.append(pos.tolist())
        return trajectory
    
    def move2next_waypoint(self, target_pos, max_velocity=1.0):
        # Orientation: Face gripper down
        orn = p.getQuaternionFromEuler([math.pi, 0, 0])
        
        # 1. Solve IK
        joint_poses = p.calculateInverseKinematics(
            self.robot, self.ee_idx, target_pos, orn,
            lowerLimits=[-2.9]*7, upperLimits=[2.9]*7,
            jointRanges=[5.8]*7, restPoses=[0]*7,
            maxNumIterations=100
        )

        # 2. Set Motor Control
        for i in range(7):
            p.setJointMotorControl2(
                self.robot,
                i,
                p.POSITION_CONTROL,
                joint_poses[i],
                force=100,
                maxVelocity=max_velocity,
            )
            
        # 3. WAIT for convergence
        for _ in range(240 * 1): # Wait up to 2 seconds
            p.stepSimulation()
            # time.sleep(1./240.)
            
            # # Check if we are close (Optional optimization to exit early)
            # current_pos = p.getLinkState(self.robot, self.ee_idx)[0]
            # dist = np.linalg.norm(np.array(current_pos) - np.array(target_pos))
            # if dist < 0.02: # If within 2cm, stop waiting
            #     break

    def control_gripper(self, width):
        """ width=0.0 (Closed), width=0.04 (Open) """
        for i in self.fingers:
            p.setJointMotorControl2(self.robot, i, p.POSITION_CONTROL, width)
        for _ in range(20): 
            p.stepSimulation()
            time.sleep(1./240.)

    # --- CARTESIAN PRIMITIVES (Per your request) ---
    def execute_pick(self, xy_pos):
        x, y = xy_pos
        z_grab  = self.table_height  # Tune this based on block height
        z_hover = z_grab + 0.2
        
        print(f"Primitive: PICK at ({x:.2f}, {y:.2f})")
        
        # 1. Approach
        self.control_gripper(0.04) # Open
        self.move_to([x, y, z_hover])
        
        # 2. Descend
        self.move_to([x, y, z_grab], add_lift=False, max_velocity=0.2)
        time.sleep(0.2)  # allow object to settle under the gripper
        
        # 3. Close (With Magic Constraint for stability)
        self.control_gripper(0.0)
        # self.attach_closest_object() 
        
        # 4. Lift
        self.move_to([x, y, z_hover])

    def execute_place(self, xy_pos):
        x, y = xy_pos
        z_hover = self.table_height + 0.15
        z_place = self.table_height + 0.06 # Drop slightly above to allow stacking
        
        print(f"Primitive: PLACE at ({x:.2f}, {y:.2f})")
        
        # 1. Approach
        self.move_to([x, y, z_hover])
        
        # 2. Descend
        self.move_to([x, y, z_place], add_lift=False, max_velocity=0.2)
        time.sleep(1)
        
        # 3. Open (Release Constraint)
        # self.detach_object()
        self.control_gripper(0.04)
        
        # 4. Retreat
        self.move_to([x, y, z_hover])

    # def attach_closest_object(self):
    #     """ Creates a constraint to lock the object to the gripper """
    #     ee_pos = p.getLinkState(self.robot, self.ee_idx)[0]
        
    #     # Find object closest to gripper
    #     closest_uid = None
    #     min_dist = 0.1
        
    #     for uid in self.obj_ids:
    #         obj_pos, _ = p.getBasePositionAndOrientation(uid)
    #         dist = np.linalg.norm(np.array(ee_pos) - np.array(obj_pos))
    #         if dist < min_dist:
    #             min_dist = dist
    #             closest_uid = uid
        
    #     if closest_uid is not None:
    #         # Create a fixed constraint (The "Magic")
    #         self.constraint = p.createConstraint(
    #             self.robot, self.ee_idx, closest_uid, -1, 
    #             p.JOINT_FIXED, [0, 0, 0], [0, 0, 0.05], [0, 0, 0]
    #         )

    # def detach_object(self):
    #     if hasattr(self, 'constraint'):
    #         p.removeConstraint(self.constraint)
    #         del self.constraint