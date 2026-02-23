import cv2
import numpy as np

class Perception:
    def __init__(self):

        self.img_size = 640
        self.view_width = 0.5
        self.cam_x = 0.5
        self.cam_y = 0.0
        
        self.scale = self.view_width / self.img_size 

        self.colors = {
            "red":   ([0, 100, 100], [10, 255, 255]),
            "green": ([40, 100, 100], [80, 255, 255]),
            "blue":  ([100, 100, 100], [140, 255, 255])
        }

    def analyze(self, rgb_image):
        img = np.array(rgb_image, dtype=np.uint8)
        img = np.reshape(img, (self.img_size, self.img_size, 4))[:, :, :3]
        hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
        
        scene_desc = []
        
        for name, (low, high) in self.colors.items():
            mask = cv2.inRange(hsv, np.array(low), np.array(high))
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            if contours:
                c = max(contours, key=cv2.contourArea)
                M = cv2.moments(c)
                if M["m00"] > 0:
                    u = int(M["m10"] / M["m00"])
                    v = int(M["m01"] / M["m00"])
                    
                    # Center pixel is (320, 320)
                    du = (u - (self.img_size / 2)) * self.scale
                    dv = (v - (self.img_size / 2)) * self.scale
                    
                    world_x = self.cam_x + du
                    world_y = self.cam_y - dv
                    
                    scene_desc.append({
                        "color": name,
                        "pose": [round(world_x, 3), round(world_y, 3)]
                    })
                    
        return scene_desc