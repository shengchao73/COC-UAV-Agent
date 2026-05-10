import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import math
import datetime
from ..config import IMAGE_WIDTH, IMAGE_HEIGHT

class VPFICompressor:
    def __init__(self, width=IMAGE_WIDTH, height=IMAGE_HEIGHT):
        self.width = width
        self.height = height
        # Initialize canvas (black background)
        self.canvas = np.zeros((height, width, 3), dtype=np.uint8)
        
        # Layout configuration (V2.0)
        # Main view (Front) takes center stage
        self.main_view_w = int(width * 0.6)
        self.main_view_h = int(height * 0.6)
        self.main_view_pos = (int((width - self.main_view_w) / 2), int((height - self.main_view_h) / 2))
        
        # Side views (Left, Right, Back) are smaller and stitched
        self.side_view_w = int(width * 0.2)
        self.side_view_h = int(height * 0.2)
        
        # Font Cache
        self.fonts = {}
        self._init_fonts()

    def _init_fonts(self):
        # Load fonts once
        try:
            font_path = "C:/Windows/Fonts/msyh.ttc" 
            self.fonts['default'] = ImageFont.truetype(font_path, 24)
            self.fonts['large'] = ImageFont.truetype(font_path, 36)
            self.fonts['small'] = ImageFont.truetype(font_path, 18)
            self.fonts['history'] = ImageFont.truetype(font_path, 22)
            self.fonts['tiny'] = ImageFont.truetype(font_path, 14)
        except IOError:
             try:
                 font_path = "C:/Windows/Fonts/simhei.ttf"
                 self.fonts['default'] = ImageFont.truetype(font_path, 24)
                 self.fonts['large'] = ImageFont.truetype(font_path, 36)
                 self.fonts['small'] = ImageFont.truetype(font_path, 18)
                 self.fonts['history'] = ImageFont.truetype(font_path, 22)
                 self.fonts['tiny'] = ImageFont.truetype(font_path, 14)
             except IOError:
                 self.fonts['default'] = ImageFont.load_default()
                 self.fonts['large'] = ImageFont.load_default()
                 self.fonts['small'] = ImageFont.load_default()
                 self.fonts['history'] = ImageFont.load_default()
                 self.fonts['tiny'] = ImageFont.load_default()

    def compress(self, images, state, current_task, history_log=None, memory_image=None, full_mission=None, progress=None):
        """
        Compresses multi-modal inputs into a single composite image with V2.0 HUD.
        """
        # Reset canvas
        self.canvas[:] = 0
        
        # 1. Place Images (Stitched Layout)
        # Main (Center) - Pushed UP to touch top edge
        mw, mh = self.main_view_w, self.main_view_h
        mx = int((self.width - mw) / 2)
        my = 0 # Top Edge
        self.main_view_pos = (mx, my)
        
        # Left View (Top Left, aligned with Main Top)
        lx, ly = mx - self.side_view_w, my
        
        # Right View (Top Right, aligned with Main Top)
        rx, ry = mx + mw, my
        
        # Back View (Bottom Left, under Left Cam)
        bx, by = lx, ly + self.side_view_h + 10 
        
        # Bottom View (Bottom Right? Or under Back?)
        # User requested: "加在后部摄像头下面" -> Under Back Cam?
        # But Back Cam is at (lx, ly + h + 10).
        # So Bottom Cam at (lx, ly + 2*h + 20).
        # Let's see if it fits. 
        # Height = 1080. Side h = 216. 3 * 216 = 648. Plenty of space.
        bot_x, bot_y = bx, by + self.side_view_h + 10
        
        self._place_image(images.get("front"), (mx, my), (mw, mh), "[MAIN CAMERA]")
        self._place_image(images.get("left"), (lx, ly), (self.side_view_w, self.side_view_h), "[LEFT CAM]")
        self._place_image(images.get("right"), (rx, ry), (self.side_view_w, self.side_view_h), "[RIGHT CAM]")
        self._place_image(images.get("back"), (bx, by), (self.side_view_w, self.side_view_h), "[REAR CAM]")
        self._place_image(images.get("bottom"), (bot_x, bot_y), (self.side_view_w, self.side_view_h), "[BOTTOM CAM]")
        
        # 2. Render Overlays (Cognitive Anchors) on Main View
        self._draw_cognitive_anchors(state, mx, my, mw, mh)
        
        # 3. Render HUD (Text, Radar, Status)
        self._render_hud_v2(state, current_task, history_log, full_mission, progress)
        
        return self.canvas

    def _place_image(self, image, pos, size, label=None):
        if image is None:
            return
        
        # Resize
        resized = cv2.resize(image, size)
        
        # Place on canvas
        x, y = pos
        h, w = resized.shape[:2]
        self.canvas[y:y+h, x:x+w] = resized
        
        # Draw border
        cv2.rectangle(self.canvas, (x, y), (x+w, y+h), (100, 100, 100), 2)
        
        # Draw label inside image
        if label:
            # Enhanced Label: Larger, colored, with background
            label_scale = 0.8
            thickness = 2
            (text_w, text_h), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, label_scale, thickness)
            
            # Background Box
            cv2.rectangle(self.canvas, (x, y), (x + text_w + 10, y + text_h + 10), (0, 0, 0), -1)
            
            # Text (Cyan for high visibility)
            cv2.putText(self.canvas, label, (x + 5, y + text_h + 5), cv2.FONT_HERSHEY_SIMPLEX, label_scale, (255, 255, 0), thickness)

    def _draw_cognitive_anchors(self, state, x, y, w, h):
        """Draws Crosshair, Horizon, Grid on the Main View area."""
        # 1. Crosshair (Center of Main View)
        cx, cy = x + w // 2, y + h // 2
        color = (0, 255, 0) # Green
        gap = 10
        length = 20
        # Horizontal
        cv2.line(self.canvas, (cx - length, cy), (cx - gap, cy), color, 2)
        cv2.line(self.canvas, (cx + gap, cy), (cx + length, cy), color, 2)
        # Vertical
        cv2.line(self.canvas, (cx, cy - length), (cx, cy - gap), color, 2)
        cv2.line(self.canvas, (cx, cy + gap), (cx, cy + length), color, 2)
        # Center Dot
        cv2.circle(self.canvas, (cx, cy), 2, (0, 0, 255), -1)

        # 1.5 Dynamic Safe Box (New)
        # 30% of view width/height
        box_w = int(w * 0.3)
        box_h = int(h * 0.3)
        box_x1 = cx - box_w // 2
        box_y1 = cy - box_h // 2
        box_x2 = cx + box_w // 2
        box_y2 = cy + box_h // 2
        
        # Draw semi-transparent green box
        overlay = self.canvas.copy()
        cv2.rectangle(overlay, (box_x1, box_y1), (box_x2, box_y2), (0, 255, 0), -1)
        # Lower alpha for lighter color (0.1 instead of 0.2)
        cv2.addWeighted(overlay, 0.1, self.canvas, 0.9, 0, self.canvas)
        # Removed solid border

        # 2. Artificial Horizon
        # Needs Pitch/Roll.
        pitch = state.get('pitch', 0.0)
        roll = state.get('roll', 0.0)
        
        # Convert Pitch to Y offset (approx 5 pixels per degree?)
        pitch_offset = int(pitch * 5)
        
        # Center of horizon line
        hx, hy = cx, cy + pitch_offset
        
        # Rotate line by Roll
        # Simple line: (-100, 0) to (100, 0) rotated
        length_h = 150
        angle_rad = math.radians(roll)
        cos_a, sin_a = math.cos(angle_rad), math.sin(angle_rad)
        
        x1 = int(hx - length_h * cos_a)
        y1 = int(hy + length_h * sin_a)
        x2 = int(hx + length_h * cos_a)
        y2 = int(hy - length_h * sin_a)
        
        # Clip to view
        # Simplified: just draw it, assuming it stays mostly within view
        cv2.line(self.canvas, (x1, y1), (x2, y2), (0, 255, 255), 1)
        
        # 3. Distance Grid (Perspective Lines)
        # Simplified: Static lines at bottom half converging to center?
        # Or just horizontal lines representing distance steps
        # If pitch is 0, horizon is at center.
        # Lines below horizon represent ground distance.
        # y_screen = cy + f * H / Z.  (f=focal length, H=height, Z=distance)
        # Let's draw lines for 5m, 10m, 20m.
        # Assume H (Altitude) = state.get('alt', 5)
        alt = state.get('alt', 5.0)
        if alt < 0.5: alt = 0.5 # Avoid div by zero
        
        focal_length = w # Approx
        
        distances = [5, 10, 20, 50]
        for d in distances:
            # Projection logic (very rough)
            # screen_y = center_y + (f * alt / d)
            # This assumes camera is looking straight down? No, straight forward.
            # If looking forward (Pitch=0), Z is depth. Y is height.
            # y_screen = cy + (f * alt / Z)  (if Z is forward distance)
            try:
                screen_y_offset = int(focal_length * (alt / d))
                # Apply pitch correction roughly
                screen_y = cy + screen_y_offset + pitch_offset
                
                if y < screen_y < y + h:
                    cv2.line(self.canvas, (x + 50, screen_y), (x + w - 50, screen_y), (100, 100, 100), 1)
                    cv2.putText(self.canvas, f"{d}m", (x + 10, screen_y), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
            except:
                pass

        # 4. Compass Tape (Top of Main View)
        yaw = state.get('yaw', 0.0)
        # Tape width
        tape_w = 400
        tape_x = cx - tape_w // 2
        tape_y = y + 10
        
        # Background
        cv2.rectangle(self.canvas, (tape_x, tape_y), (tape_x + tape_w, tape_y + 20), (0, 0, 0), -1)
        cv2.rectangle(self.canvas, (tape_x, tape_y), (tape_x + tape_w, tape_y + 20), (0, 255, 0), 1)
        
        # Draw ticks
        # Visible range: +/- 45 degrees?
        fov = 90
        pixels_per_deg = tape_w / fov
        
        for d in range(int(yaw) - 50, int(yaw) + 50, 10):
            norm_d = d % 360
            offset = (d - yaw) * pixels_per_deg
            tick_x = int(cx + offset)
            
            if tape_x < tick_x < tape_x + tape_w:
                cv2.line(self.canvas, (tick_x, tape_y), (tick_x, tape_y + 5), (0, 255, 0), 1)
                
                label = ""
                if norm_d == 0: label = "N"
                elif norm_d == 90: label = "E"
                elif norm_d == 180: label = "S"
                elif norm_d == 270: label = "W"
                else: label = str(norm_d)
                
                if label:
                    cv2.putText(self.canvas, label, (tick_x - 5, tape_y + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)

        # Center Marker
        cv2.putText(self.canvas, "v", (cx - 5, tape_y + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

    def _draw_compass_widget(self, draw, x, y, size, yaw, vel):
        """Draws Top-Down Orientation (Bird's Eye View)."""
        cx, cy = x + size // 2, y + size // 2
        radius = size // 2 - 10
        
        # Background Circle
        draw.ellipse((cx-radius, cy-radius, cx+radius, cy+radius), outline=(100, 100, 100))
        
        # Grid (Fixed North Up)
        # Vertical Line (North-South)
        draw.line((cx, cy-radius, cx, cy+radius), fill=(50, 50, 50))
        # Horizontal Line (East-West)
        draw.line((cx-radius, cy, cx+radius, cy), fill=(50, 50, 50))
        draw.text((cx-5, cy-radius-15), "N", font=self.fonts['tiny'], fill=(200, 200, 200))
        
        # Drone Arrow (Rotated by Yaw)
        # Yaw 0 = North (Up).
        # Arrow Points to Yaw.
        # Tip coordinates:
        arrow_len = radius * 0.6
        angle_rad = math.radians(yaw - 90) # -90 because 0 deg is usually East in trig, but we want 0=North(Up=-90)
        
        tip_x = cx + arrow_len * math.cos(angle_rad)
        tip_y = cy + arrow_len * math.sin(angle_rad)
        
        # Base of arrow
        base_angle1 = angle_rad + math.radians(150)
        base_angle2 = angle_rad - math.radians(150)
        
        p1_x = cx + (arrow_len*0.5) * math.cos(base_angle1)
        p1_y = cy + (arrow_len*0.5) * math.sin(base_angle1)
        p2_x = cx + (arrow_len*0.5) * math.cos(base_angle2)
        p2_y = cy + (arrow_len*0.5) * math.sin(base_angle2)
        
        draw.polygon([(tip_x, tip_y), (p1_x, p1_y), (p2_x, p2_y)], fill=(255, 255, 0)) # Yellow Drone
        
        # Velocity Vector (Blue Arrow)
        # vel is [vx, vy, vz] in NED. vx=North, vy=East.
        vx, vy = vel[0], vel[1]
        speed = math.sqrt(vx**2 + vy**2)
        if speed > 0.1:
            # Scale vector to fit circle
            max_disp_speed = 5.0 # 5 m/s fills radius
            scale = (radius / max_disp_speed)
            
            end_x = cx + vy * scale # East is +X
            end_y = cy - vx * scale # North is -Y
            
            draw.line((cx, cy, end_x, end_y), fill=(0, 0, 255), width=2)
            # Arrow head? simplified line

    def _draw_3d_axis_widget(self, draw, x, y, size, yaw, pos):
        """Draws 3D Axis Widget (Relative to Screen View)."""
        cx, cy = x + size // 2, y + size // 2
        axis_len = size // 2 - 20
        
        # We want to show Global Axes (X=North, Y=East) relative to Screen (Drone Fwd).
        # Drone Fwd is Up on screen (conceptually).
        # Angle of Global X relative to Drone Fwd is -Yaw.
        # In screen coords: Up is -90 deg.
        # So Global X angle = -90 - Yaw.
        
        yaw_rad = math.radians(yaw)
        
        # Global X (North) - Red
        angle_x = math.radians(-90) - yaw_rad
        x_end_x = cx + axis_len * math.cos(angle_x)
        x_end_y = cy + axis_len * math.sin(angle_x)
        draw.line((cx, cy, x_end_x, x_end_y), fill=(255, 0, 0), width=3)
        draw.text((x_end_x, x_end_y), "X", font=self.fonts['tiny'], fill=(255, 0, 0))
        
        # Global Y (East) - Green
        angle_y = math.radians(0) - yaw_rad # East is 0 deg relative to North? No. East is 90 deg clockwise from North.
        # Relative to Drone Fwd (Up/-90): East is (-90 + 90) - Yaw = -Yaw.
        # Wait.
        # If Yaw=0 (N), X(N) is Up (-90), Y(E) is Right (0).
        # If Yaw=90 (E), X(N) is Left (180), Y(E) is Up (-90).
        # Formula:
        # X_ang = -90 - Yaw
        # Y_ang = 0 - Yaw
        
        y_end_x = cx + axis_len * math.cos(math.radians(0) - yaw_rad)
        y_end_y = cy + axis_len * math.sin(math.radians(0) - yaw_rad)
        draw.line((cx, cy, y_end_x, y_end_y), fill=(0, 255, 0), width=3)
        draw.text((y_end_x, y_end_y), "Y", font=self.fonts['tiny'], fill=(0, 255, 0))
        
        # Global Z (Down) - Blue
        # Hard to show in 2D top-down projection. Maybe just a dot or small line?
        # Let's show a small circle for Body Center
        draw.rectangle((cx-5, cy-5, cx+5, cy+5), fill=(100, 100, 100), outline=(200, 200, 200))
        
        # Text Coords
        draw.text((x, y + size - 20), f"X:{pos[0]:.1f} Y:{pos[1]:.1f}", font=self.fonts['tiny'], fill=(200, 200, 200))

    def _draw_side_profile_widget(self, draw, x, y, size, alt, vel_z):
        """Draws Vertical Profile."""
        # Padding
        pad = 10
        rect_x, rect_y = x + pad, y + pad
        rect_w, rect_h = size - 2*pad, size - 2*pad
        
        # Ground Line (Bottom)
        ground_y = rect_y + rect_h - 10
        draw.line((rect_x, ground_y, rect_x + rect_w, ground_y), fill=(150, 150, 150), width=2)
        draw.text((rect_x, ground_y+2), "0m", font=self.fonts['tiny'], fill=(150, 150, 150))
        
        # Target/Safe Height (e.g. 20m)
        # Scale: Let's say max height shown is 50m.
        max_h = 50.0
        scale = (rect_h - 20) / max_h
        
        target_h = 20.0
        target_y = ground_y - int(target_h * scale)
        draw.line((rect_x, target_y, rect_x + rect_w, target_y), fill=(0, 255, 255), width=1) # Dashed?
        draw.text((rect_x + rect_w - 25, target_y - 10), "20m", font=self.fonts['tiny'], fill=(0, 255, 255))
        
        # Drone Position
        drone_y = ground_y - int(alt * scale)
        # Clamp
        if drone_y < rect_y: drone_y = rect_y
        if drone_y > ground_y: drone_y = ground_y
        
        draw.ellipse((rect_x + rect_w//2 - 4, drone_y - 4, rect_x + rect_w//2 + 4, drone_y + 4), fill=(0, 255, 0))
        
        # Vertical Speed Arrow
        # vel_z: + is Down, - is Up.
        # We want visual speed.
        v_speed = -vel_z
        if abs(v_speed) > 0.1:
            arrow_len = int(v_speed * 5) # 1m/s = 5px
            # Clamp
            if arrow_len > 20: arrow_len = 20
            if arrow_len < -20: arrow_len = -20
            
            start_p = (rect_x + rect_w//2 + 10, drone_y)
            end_p = (rect_x + rect_w//2 + 10, drone_y - arrow_len)
            draw.line([start_p, end_p], fill=(255, 0, 255), width=2)

    def _render_hud_v2(self, state, task, history_log=None, full_mission=None, progress=None):
        import re
        # Convert to PIL
        pil_img = Image.fromarray(cv2.cvtColor(self.canvas, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil_img)
        
        # 1. Top Task Bar (Now moved to Bottom of Main View - Black Area)
        # Main View ends at my + mh.
        # Let's put it at my + mh + 20.
        task_y = self.main_view_pos[1] + self.main_view_h + 20
        task_text = f"当前任务: {task}"
        if len(task_text) > 60: task_text = task_text[:57] + "..."
        
        try:
            text_w = draw.textlength(task_text, font=self.fonts['large'])
        except:
            text_w = len(task_text) * 18
            
        draw.text(((self.width - text_w)/2, task_y), task_text, font=self.fonts['large'], fill=(0, 255, 0))

        # 1.1 Full Mission Display (Smaller, Below Current Task)
        current_y = task_y + 45
        if full_mission:
            mission_text = f"完整任务: {full_mission}"
            if len(mission_text) > 80: mission_text = mission_text[:77] + "..."
            
            try:
                # Use slightly larger font than default, maybe same as history or custom
                m_text_w = draw.textlength(mission_text, font=self.fonts['history'])
            except:
                m_text_w = len(mission_text) * 14
                
            draw.text(((self.width - m_text_w)/2, current_y), mission_text, font=self.fonts['history'], fill=(200, 200, 200))
            current_y += 40 # Increased spacing

        # 1.2 Mission Progress Bar
        if progress:
            # progress is tuple (current, total)
            curr_step, total_step = progress
            if total_step > 0:
                bar_w = 600 # Increased width from 400
                bar_h = 15  # Increased height from 10
                bar_x = (self.width - bar_w) / 2
                bar_y = current_y + 5
                
                # Draw Border
                draw.rectangle((bar_x, bar_y, bar_x + bar_w, bar_y + bar_h), outline=(255, 255, 255), width=2)
                
                # Draw Fill
                ratio = curr_step / total_step
                fill_w = int(bar_w * ratio)
                draw.rectangle((bar_x, bar_y, bar_x + fill_w, bar_y + bar_h), fill=(0, 255, 0))
                
                # Draw Text Label
                prog_label = f"Step {curr_step}/{total_step} ({int(ratio*100)}%)"
                draw.text((bar_x + bar_w + 15, bar_y - 5), prog_label, font=self.fonts['small'], fill=(0, 255, 0))
                
                current_y += 35
                
                # REMOVED: Notes below Progress Bar as requested
        
        # 2. Left Side: Status (with Color Coding)
        status_x = 20
        status_y = current_y + 10
        
        # Battery Color
        bat = state.get('battery', 100)
        bat_color = (0, 255, 0) if bat > 30 else (255, 0, 0)
        
        # Altitude Color
        alt = state.get('alt', 0)
        alt_color = (0, 255, 255)
        if alt < 1.0 or alt > 50: alt_color = (255, 255, 0) # Warning
        
        # Grounded State
        # If alt is very low (e.g. < 0.2m), assume Landed. 
        # Note: AirSim alt can be noisy or offset. User said "-1.3m".
        # Let's use a reasonable threshold relative to "0". 
        # If user says -1.3 is "ground", we might need calibration.
        # But assuming standard AirSim, 0 is launch point.
        # If alt < 0.5, we say LANDED? Or if velocity is near zero?
        # Let's just use Alt < 0.3m.
        flight_state = "STATE: FLYING"
        if alt < 0.3: flight_state = "STATE: LANDED"
        
        # Draw
        # Adjusted Layout: All metrics in one column
        line_h = 30
        draw.text((status_x, status_y), "当前状态:", font=self.fonts['default'], fill=(200, 200, 200))
        
        draw.text((status_x, status_y + 1*line_h), f"{flight_state}", font=self.fonts['default'], fill=alt_color)
        draw.text((status_x, status_y + 2*line_h), f"ALT: {alt:.1f}m", font=self.fonts['default'], fill=alt_color)
        draw.text((status_x, status_y + 3*line_h), f"SPD: {state.get('speed', 0):.1f}m/s", font=self.fonts['default'], fill=(0, 255, 255))
        draw.text((status_x, status_y + 4*line_h), f"BAT: {bat:.1f}%", font=self.fonts['default'], fill=bat_color)
        
        pos = state.get('pos', [0,0,0])
        if hasattr(pos, 'tolist'): pos = pos.tolist()
        draw.text((status_x, status_y + 5*line_h), f"POS: ({pos[0]:.1f}, {pos[1]:.1f}, {pos[2]:.1f})", font=self.fonts['small'], fill=(200, 200, 200))

        # 3. Radar Widget (Right of Status) - REMOVED as requested
        # radar_center = (status_x + 300, status_y + 60)
        # radar_radius = 50
        # draw.ellipse((radar_center[0]-radar_radius, radar_center[1]-radar_radius, 
        #               radar_center[0]+radar_radius, radar_center[1]+radar_radius), outline=(0, 100, 0))
        # draw.ellipse((radar_center[0]-2, radar_center[1]-2, radar_center[0]+2, radar_center[1]+2), fill=(0, 255, 0))
        # draw.text((radar_center[0]-20, radar_center[1]+radar_radius+5), "RADAR", font=self.fonts['tiny'], fill=(0, 100, 0))

        # 4. Right Side: History (Filtered & Feedback)
        hist_x = self.width - 350
        hist_y = self.side_view_h + 20 
        
        draw.text((hist_x, hist_y), "历史指令（从上到下）:", font=self.fonts['default'], fill=(200, 200, 200))
        
        if history_log:
            display_cmds = []
            for item in reversed(history_log): 
                matches = re.findall(r"(\[\[.*?\]\])(\s*\[OK\]|\s*\[FAIL\])?", item)
                for cmd, status in matches:
                    full_str = f"{cmd} {status.strip()}" if status else cmd
                    display_cmds.append(full_str)
                if len(display_cmds) >= 12: 
                    break
            
            # Reverse back to show chronologically
            display_cmds.reverse()
            
            cur_y = hist_y + 40
            for line in display_cmds:
                # Color code status
                fill = (200, 200, 200)
                if "[OK]" in line: fill = (0, 255, 0)
                elif "[FAIL]" in line: fill = (255, 0, 0)
                
                draw.text((hist_x, cur_y), f"> {line}", font=self.fonts['history'], fill=fill)
                cur_y += 30

        # 5. Bottom: Three Instruments (Compass, 3D Axis, Profile)
        # Replaced Safety Prompt with Instruments
        
        inst_size = 180
        inst_y = self.height - inst_size - 60 
        spacing = 80 # Increased spacing from 50 to 80
        
        # Calculate X positions for 3 widgets centered
        total_w = 3 * inst_size + 2 * spacing
        start_x = (self.width - total_w) / 2
        
        x1 = int(start_x)
        x2 = int(start_x + inst_size + spacing)
        x3 = int(start_x + 2 * (inst_size + spacing))
        
        # Extract data
        yaw = state.get('yaw', 0.0)
        vel = state.get('vel', [0,0,0])
        pos_arr = state.get('pos', [0,0,0])
        alt = state.get('alt', 0.0)
        
        # Draw widgets
        self._draw_compass_widget(draw, x1, inst_y, inst_size, yaw, vel)
        self._draw_3d_axis_widget(draw, x2, inst_y, inst_size, yaw, pos_arr)
        self._draw_side_profile_widget(draw, x3, inst_y, inst_size, alt, vel[2])
        
        # Labels and Legends
        label_y = inst_y + inst_size + 5
        legend_y = label_y + 20
        
        # Widget 1: Orientation
        draw.text((x1 + 40, label_y), "Orientation (Bird's Eye)", font=self.fonts['tiny'], fill=(200, 200, 200))
        draw.text((x1 + 10, legend_y), "Yellow: Drone | Blue: Velocity", font=self.fonts['tiny'], fill=(150, 150, 150))
        
        # Widget 2: 3D Axis
        draw.text((x2 + 50, label_y), "3D Axis (Screen View)", font=self.fonts['tiny'], fill=(200, 200, 200))
        draw.text((x2 + 20, legend_y), "Red: North(X) | Green: East(Y)", font=self.fonts['tiny'], fill=(150, 150, 150))
        
        # Widget 3: Profile
        draw.text((x3 + 50, label_y), "Vertical Profile", font=self.fonts['tiny'], fill=(200, 200, 200))
        draw.text((x3 + 20, legend_y), "Green: Self | Cyan: Target (20m)", font=self.fonts['tiny'], fill=(150, 150, 150))
        
        # System Info
        now_str = datetime.datetime.now().strftime("%H:%M:%S")
        sys_text = f"SYSTEM: AUTO | TIME: {now_str}"
        draw.text((self.width - 250, self.height - 30), sys_text, font=self.fonts['small'], fill=(0, 255, 0))

        # Convert back
        self.canvas = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

