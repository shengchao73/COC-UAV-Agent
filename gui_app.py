
import tkinter as tk
from tkinter import ttk, scrolledtext, messagebox
from PIL import Image, ImageTk
import threading
import time
import cv2
import numpy as np
import json
import re
import sys
from pathlib import Path
import logging

# Ensure project path is in sys.path
sys.path.append(str(Path(__file__).parent))

from project.config import OUTPUT_DIR, LLM_API_KEY, LLM_MODEL_PLANNER, LLM_MODEL_PILOT
from project.agents.planner import PlannerAgent
from project.agents.pilot import PilotAgent
from project.core.compressor import VPFICompressor
from project.core.memory import MemorySystem
from project.core.controller import DroneController
from project.utils.llm_client import LLMClient
from launch_scenes import find_executables, launch_scene

def _sanitize_filename(name: str) -> str:
    if not name:
        return ""
    name = str(name).strip().strip('"').strip("'")
    name = name.replace("\\", "_").replace("/", "_")
    invalid = '<>:"/\\|?*'
    name = "".join("_" if ch in invalid or ord(ch) < 32 else ch for ch in name)
    name = name.strip().strip(".")
    return name

def _extract_json_field(text: str, field: str) -> str:
    if not text: return ""
    try:
        # Try to parse the whole text as JSON first
        data = json.loads(text)
        return str(data.get(field, ""))
    except json.JSONDecodeError:
        # Fallback to regex extraction if JSON is embedded in markdown
        match = re.search(r"```(?:json)?(.*?)```", text, re.DOTALL)
        if match:
            try:
                data = json.loads(match.group(1))
                return str(data.get(field, ""))
            except:
                pass
    return ""

def _extract_tag_text(text: str, tag: str) -> str:
    # Deprecated but kept for compatibility or fallback
    if not text:
        return ""
    m = re.search(rf"<{tag}>(.*?)</{tag}>", text, re.DOTALL | re.IGNORECASE)
    return m.group(1).strip() if m else ""

# Redirect Logger to GUI
class TextHandler(logging.Handler):
    def __init__(self, text_widget):
        logging.Handler.__init__(self)
        self.text_widget = text_widget

    def emit(self, record):
        msg = self.format(record)
        def append():
            self.text_widget.configure(state='normal')
            self.text_widget.insert(tk.END, msg + '\n')
            self.text_widget.see(tk.END)
            self.text_widget.configure(state='disabled')
        self.text_widget.after(0, append)

class VisionWorker:
    def __init__(self, controller, compressor):
        self.controller = controller
        self.compressor = compressor
        self.running = False
        self.thread = None
        self.latest_frame = None
        self.latest_raw_images = {}
        self.lock = threading.Lock()
        self.frame_ready_event = threading.Event()
        
        self.mission_data = {
            "task": "",
            "history_log": [],
            "full_mission": "",
            "progress": None
        }
        self.capture_anim_step = 0

    def start(self):
        if self.running: return
        self.running = True
        self.thread = threading.Thread(target=self._run)
        self.thread.daemon = True
        self.thread.start()

    def stop(self):
        self.running = False
        if self.thread: self.thread.join(timeout=1.0)

    def _run(self):
        while self.running:
            try:
                # 1. Fetch
                images = self.controller.get_images()
                state = self.controller.get_state()
                
                with self.lock:
                    self.latest_raw_images = images
                
                # 2. Render
                # Use .copy() or similar if mission_data is mutable list?
                # history_log is a list.
                t_data = self.mission_data.copy()
                
                frame = self.compressor.compress(
                    images, 
                    state, 
                    current_task=t_data["task"],
                    history_log=t_data["history_log"],
                    full_mission=t_data["full_mission"],
                    progress=t_data["progress"]
                )
                
                # 3. Animation
                if self.capture_anim_step > 0:
                    self._draw_capture_border(frame)
                    self.capture_anim_step -= 1
                
                # 4. Update
                with self.lock:
                    self.latest_frame = frame
                
                # Signal that a new frame is ready
                self.frame_ready_event.set()
                
                time.sleep(0.03) # ~30 FPS
            except Exception as e:
                print(f"VisionWorker Error: {e}")
                time.sleep(1)

    def _draw_capture_border(self, frame):
        h, w = frame.shape[:2]
        colors = [(0, 255, 255), (255, 0, 255), (255, 255, 0)] # Cyan, Magenta, Yellow
        color = colors[self.capture_anim_step % len(colors)]
        cv2.rectangle(frame, (0, 0), (w-1, h-1), color, thickness=15)

    def update_mission_data(self, **kwargs):
        for k, v in kwargs.items():
            if k in self.mission_data:
                self.mission_data[k] = v

    def capture_snapshot(self):
        # Trigger animation
        self.capture_anim_step = 6 
        
        # Clear event to wait for the NEXT frame (which will have updated mission_data)
        self.frame_ready_event.clear()
        
        # Wait for the next frame to be rendered
        # Timeout 1.0s to prevent hanging if worker crashes
        flag = self.frame_ready_event.wait(timeout=1.0)
        if not flag:
            print("Warning: VisionWorker frame timeout!")
        
        # Return current clean frame (or wait?)
        # We want the LLM to see what the user saw *just before* the flash.
        with self.lock:
            if self.latest_frame is not None:
                return self.latest_frame.copy()
        return None

    def get_raw_image(self, cam_name):
        with self.lock:
            return self.latest_raw_images.get(cam_name)

class UAVApp:
    def __init__(self, root):
        self.root = root
        self.root.title("UAV Mission Control Center")
        self.root.geometry("1280x800")

        self.log_font = ("Microsoft YaHei UI", 10)
        self.log_font_bold = ("Microsoft YaHei UI", 10, "bold")
        
        # Style
        style = ttk.Style()
        style.theme_use('clam')
        
        # --- Internal State ---
        self.running = False
        self.thread = None
        self.scenes = []
        self.scene_map = {}
        self.planner_model_var = tk.StringVar(value=LLM_MODEL_PLANNER)
        self.pilot_model_var = tk.StringVar(value=LLM_MODEL_PILOT)
        
        # Vision System
        self.vision_worker = None
        
        # Initialize Components (Lazy load to speed up GUI start)
        self.components_loaded = False
        
        # --- Layout Management ---
        # 1. Top Frame
        self.top_frame = ttk.LabelFrame(root, text="System Control")
        self.top_frame.pack(side="top", fill="x", padx=10, pady=5)
        
        # 2. Bottom Frame (Create it now so we can pack it at bottom)
        self.bottom_frame = ttk.LabelFrame(root, text="任务发布")
        self.bottom_frame.pack(side="bottom", fill="x", padx=10, pady=10)
        
        # 3. Middle Frame (Fills the rest)
        self.mid_paned = ttk.PanedWindow(root, orient="horizontal")
        self.mid_paned.pack(side="top", fill="both", expand=True, padx=10, pady=5)

        # --- Top Frame Content ---
        ttk.Label(self.top_frame, text="Select Scene:").pack(side="left", padx=5)
        self.scene_var = tk.StringVar()
        self.scene_combo = ttk.Combobox(self.top_frame, textvariable=self.scene_var, width=40, state="readonly")
        self.scene_combo.pack(side="left", padx=5)
        self.load_scenes()
        
        ttk.Button(self.top_frame, text="Launch Scene", command=self.launch_selected_scene).pack(side="left", padx=5)
        
        ttk.Label(self.top_frame, text=" | Control Mode:").pack(side="left", padx=5)
        self.mode_var = tk.StringVar(value="AI")
        ttk.Radiobutton(self.top_frame, text="AI Pilot", variable=self.mode_var, value="AI").pack(side="left")
        ttk.Radiobutton(self.top_frame, text="Manual", variable=self.mode_var, value="Manual").pack(side="left")

        ttk.Label(self.top_frame, text=" | Planner:").pack(side="left", padx=5)
        self.planner_model_combo = ttk.Combobox(self.top_frame, textvariable=self.planner_model_var, width=18)
        self.planner_model_combo["values"] = [LLM_MODEL_PLANNER, "qwen3.5-plus", "qwen3.5-flash", "qwen3-vl-flash", "qwen2.5-vl-72b-instruct"]
        self.planner_model_combo.pack(side="left", padx=2)

        ttk.Label(self.top_frame, text="Pilot:").pack(side="left", padx=5)
        self.pilot_model_combo = ttk.Combobox(self.top_frame, textvariable=self.pilot_model_var, width=18)
        self.pilot_model_combo["values"] = [LLM_MODEL_PILOT, "qwen3.5-plus", "qwen3.5-flash", "qwen3-vl-flash", "qwen2.5-vl-72b-instruct"]
        self.pilot_model_combo.pack(side="left", padx=2)

        ttk.Button(self.top_frame, text="Apply Models", command=self.apply_models).pack(side="left", padx=5)

        # --- Bottom Frame Content ---
        ttk.Label(self.bottom_frame, text="Mission Instruction:").pack(side="left", padx=5)
        self.input_entry = ttk.Entry(self.bottom_frame, width=80)
        self.input_entry.pack(side="left", fill="x", expand=True, padx=5)
        self.input_entry.bind("<Return>", lambda e: self.start_mission())
        
        self.start_btn = ttk.Button(self.bottom_frame, text="Execute Mission", command=self.start_mission)
        self.start_btn.pack(side="left", padx=5)
        
        self.stop_btn = ttk.Button(self.bottom_frame, text="Stop", command=self.stop_mission, state="disabled")
        self.stop_btn.pack(side="left", padx=5)

        # --- Middle Frame Content ---
        # Left: HUD Display
        self.hud_frame = ttk.LabelFrame(self.mid_paned, text="Live HUD (V-PFI)")
        self.mid_paned.add(self.hud_frame, weight=2)
        
        self.hud_label = ttk.Label(self.hud_frame, text="Waiting for feed...")
        self.hud_label.pack(fill="both", expand=True)
        
        # Right: Interaction & Logs
        self.info_frame = ttk.LabelFrame(self.mid_paned, text="Mission Log & Analysis")
        self.mid_paned.add(self.info_frame, weight=1)
        
        # ... Boxes ...
        self.task_box = ttk.LabelFrame(self.info_frame, text="任务")
        self.task_box.pack(fill="both", expand=True, padx=5, pady=5)
        self.task_text = scrolledtext.ScrolledText(self.task_box, state='disabled', height=5, font=self.log_font, wrap="word")
        self.task_text.pack(fill="both", expand=True, padx=5, pady=5)

        self.hud_box = ttk.LabelFrame(self.info_frame, text="HUD 内容")
        self.hud_box.pack(fill="both", expand=True, padx=5, pady=5)
        self.hud_text = scrolledtext.ScrolledText(self.hud_box, state='disabled', height=5, font=self.log_font, wrap="word")
        self.hud_text.pack(fill="both", expand=True, padx=5, pady=5)

        self.think_box = ttk.LabelFrame(self.info_frame, text="模型思考")
        self.think_box.pack(fill="both", expand=True, padx=5, pady=5)
        self.think_text = scrolledtext.ScrolledText(self.think_box, state='disabled', height=5, font=self.log_font, wrap="word")
        self.think_text.pack(fill="both", expand=True, padx=5, pady=5)

        self.instr_box = ttk.LabelFrame(self.info_frame, text="指令")
        self.instr_box.pack(fill="both", expand=True, padx=5, pady=5)
        self.instr_text = scrolledtext.ScrolledText(self.instr_box, state='disabled', height=5, font=self.log_font_bold, wrap="word")
        self.instr_text.pack(fill="both", expand=True, padx=5, pady=5)

        self.logger = logging.getLogger("GUI_Logger")
        self.logger.setLevel(logging.INFO)
        handler = TextHandler(self.task_text)
        handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
        self.logger.addHandler(handler)
        
        # Start HUD updater
        self.update_hud()

    def load_scenes(self):
        self.scenes = find_executables()
        values = [f"{exe.name} ({exe.parent.name})" for exe in self.scenes]
        self.scene_map = {values[i]: self.scenes[i] for i in range(len(values))}
        self.scene_combo['values'] = values
        if values:
            self.scene_combo.current(0)

    def launch_selected_scene(self):
        idx = self.scene_combo.current()
        exe = None
        if 0 <= idx < len(self.scenes):
            exe = self.scenes[idx]
        else:
            exe = self.scene_map.get(self.scene_var.get())

        if exe is not None:
            launch_scene(exe)
            messagebox.showinfo("Launched", f"Launched {exe.name}")
        else:
            messagebox.showerror("Error", "Please select a valid scene.")

    def log(self, msg):
        self.task_text.configure(state='normal')
        self.task_text.insert(tk.END, msg + "\n")
        self.task_text.see(tk.END)
        self.task_text.configure(state='disabled')

    def _set_box_text(self, widget, text: str):
        widget.configure(state='normal')
        widget.delete("1.0", tk.END)
        # Try to format JSON if possible
        try:
            if text and (text.strip().startswith("{") or text.strip().startswith("[")):
                parsed = json.loads(text)
                formatted = json.dumps(parsed, indent=2, ensure_ascii=False)
                widget.insert(tk.END, formatted)
            else:
                widget.insert(tk.END, text or "")
        except:
            widget.insert(tk.END, text or "")
        
        widget.configure(state='disabled')

    def init_components(self):
        if self.components_loaded:
            return True
        self.log("Initializing AI Agents...")
        try:
            self.llm_client = LLMClient(api_key=LLM_API_KEY)
            self.planner = PlannerAgent(self.llm_client, model=self.planner_model_var.get().strip() or LLM_MODEL_PLANNER)
            self.pilot = PilotAgent(self.llm_client, model=self.pilot_model_var.get().strip() or LLM_MODEL_PILOT)
            self.compressor = VPFICompressor()
            self.memory = MemorySystem()
            self.controller = DroneController()
            diagnostics = self.controller.get_connection_diagnostics()
            self.log(f"Simulator Backend: {diagnostics['backend']}")
            self.log(f"Connection Status: {diagnostics['status']}")
            
            # Start Vision Thread
            self.vision_worker = VisionWorker(self.controller, self.compressor)
            self.vision_worker.start()
            
            self.components_loaded = True
            self.log("AI System Ready.")
            return True
        except Exception as e:
            self.log(f"Initialization Failed: {e}")
            self.components_loaded = False
            self.controller = None
            self.vision_worker = None
            return False

    def apply_models(self):
        planner_model = self.planner_model_var.get().strip()
        pilot_model = self.pilot_model_var.get().strip()
        if not planner_model:
            planner_model = LLM_MODEL_PLANNER
            self.planner_model_var.set(planner_model)
        if not pilot_model:
            pilot_model = LLM_MODEL_PILOT
            self.pilot_model_var.set(pilot_model)

        if self.components_loaded:
            self.planner.model = planner_model
            self.pilot.model = pilot_model
            self.log(f"Models applied: Planner={planner_model} | Pilot={pilot_model}")

    def update_hud(self):
        # Check for latest image from VisionWorker (Memory)
        if self.vision_worker and self.vision_worker.latest_frame is not None:
            try:
                # Get frame (already BGR)
                cv_img = self.vision_worker.latest_frame
                
                # Convert to RGB for Tkinter
                cv_img = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
                
                # Resize to fit hud_frame
                h, w, _ = cv_img.shape
                frame_w = self.hud_frame.winfo_width()
                frame_h = self.hud_frame.winfo_height()
                
                if frame_w > 10 and frame_h > 10:
                    scale = min(frame_w/w, frame_h/h)
                    new_w, new_h = int(w*scale), int(h*scale)
                    cv_img = cv2.resize(cv_img, (new_w, new_h))
                
                pil_img = Image.fromarray(cv_img)
                tk_img = ImageTk.PhotoImage(pil_img)
                
                self.hud_label.configure(image=tk_img, text="")
                self.hud_label.image = tk_img
            except Exception as e:
                pass
        
        self.root.after(30, self.update_hud) # 30ms refresh rate (~33fps)

    def start_mission(self):
        if self.running: return
        
        instruction = self.input_entry.get().strip()
        if not instruction:
            messagebox.showwarning("Input", "Please enter a mission instruction.")
            return

        if not self.init_components():
            messagebox.showerror("Initialization Failed", "仿真连接或组件初始化失败，请先检查日志中的连接错误信息。")
            return
        self.running = True
        self.start_btn.config(state="disabled")
        self.stop_btn.config(state="normal")
        self.input_entry.config(state="disabled")

        self._set_box_text(self.task_text, "")
        self._set_box_text(self.hud_text, "")
        self._set_box_text(self.think_text, "")
        self._set_box_text(self.instr_text, "")
        self.log(f"\n>>> Mission Started: {instruction}")
        
        self.thread = threading.Thread(target=self.mission_loop, args=(instruction,))
        self.thread.daemon = True
        self.thread.start()

    def stop_mission(self):
        self.running = False
        self.log("\n>>> Stopping Mission...")

    def mission_loop(self, instruction):
        try:
            self.log("Planning...")
            tasks = self.planner.plan(instruction)
            if not tasks:
                self.log("Planning failed.")
                self.finish_mission()
                return

            self.log(f"Plan: {len(tasks)} tasks generated.")
            for t in tasks:
                self.log(f" - {t}")

            task_idx = 0
            while task_idx < len(tasks) and self.running:
                current_task = tasks[task_idx]
                self.log(f"\n[Executing Task {task_idx+1}/{len(tasks)}]: {current_task}")
                self._set_box_text(
                    self.task_text,
                    f"完整任务:\n{instruction}\n\n当前任务({task_idx+1}/{len(tasks)}):\n{current_task}\n"
                )
                
                # Execution Loop
                should_replan = False
                task_complete = False
                
                while self.running and not task_complete and not should_replan:
                    # A. Sync Vision Data
                    self.vision_worker.update_mission_data(
                        task=current_task,
                        full_mission=instruction,
                        progress=(task_idx + 1, len(tasks)),
                        history_log=self.pilot.history
                    )
                    
                    # Small buffer to ensure data is picked up by worker loop
                    # (Though the Event wait in capture_snapshot handles it mostly)
                    
                    # B. Capture Snapshot (Triggers Animation & Waits for fresh frame)
                    composite_img = self.vision_worker.capture_snapshot()
                    if composite_img is None:
                        time.sleep(0.1)
                        continue
                        
                    # Save for Pilot (Robust Write)
                    save_path = OUTPUT_DIR / "latest_view.jpg"
                    is_success, buffer = cv2.imencode(".jpg", composite_img)
                    if is_success:
                        with open(str(save_path), "wb") as f:
                            f.write(buffer)
                    
                    # C. Decide
                    if self.mode_var.get() == "AI":
                        llm_response = self.pilot.decide(str(save_path), current_task)

                        # Try parsing as JSON first
                        hud_text = _extract_json_field(llm_response, "HUD")
                        think_text = _extract_json_field(llm_response, "think")
                        instr_text = _extract_json_field(llm_response, "instruction")
                        
                        # Fallback to XML tags if JSON extraction failed (empty)
                        if not hud_text and not think_text and not instr_text:
                            hud_text = _extract_tag_text(llm_response, "HUD")
                            think_text = _extract_tag_text(llm_response, "think")
                            instr_text = _extract_tag_text(llm_response, "instruction")

                        if not instr_text:
                            instr_text = llm_response.strip()

                        self._set_box_text(self.hud_text, hud_text)
                        self._set_box_text(self.think_text, think_text)
                        
                        # If instr_text is a list (from JSON), convert to string commands
                        if isinstance(instr_text, list):
                             instr_text = "\n".join(instr_text)
                        
                        self._set_box_text(self.instr_text, instr_text)

                        commands = re.findall(r"\[\[.*?\]\]", str(instr_text))
                        
                        if not commands:
                            # Check for PLAN request
                            if "[[PLAN" in instr_text:
                                should_replan = True
                                self.log("Pilot requested replanning.")
                                break
                        
                        for cmd in commands:
                            if not self.running: break
                            
                            self.log(f"Executing: {cmd}")
                            result = self.controller.execute_command(cmd)
                            
                            if result == "DONE":
                                task_complete = True
                                self.log(f"Task {task_idx+1} Complete.")
                                break
                            elif isinstance(result, tuple) and result[0] == "CAPTURE":
                                cam_name, filename = result[1], result[2]
                                filename = _sanitize_filename(filename)
                                if not filename:
                                    filename = f"capture_{int(time.time())}.jpg"
                                ext = Path(filename).suffix.lower()
                                encode_ext = ".png" if ext == ".png" else ".jpg"
                                if ext not in (".jpg", ".jpeg", ".png"):
                                    filename += encode_ext
                                
                                # Get raw image from VisionWorker
                                save_img = self.vision_worker.get_raw_image(cam_name)
                                if save_img is None:
                                    save_img = self.vision_worker.get_raw_image("front")
                                
                                if save_img is None:
                                    self.log(f"Capture failed (No Data): {cam_name}")
                                else:
                                    out_path = OUTPUT_DIR / filename
                                    ok, buf = cv2.imencode(encode_ext, save_img)
                                    if not ok:
                                        self.log(f"Capture failed (Encode Error): {filename}")
                                    else:
                                        try:
                                            with open(str(out_path), "wb") as f:
                                                f.write(buf)
                                            self.log(f"Image saved: {out_path}")
                                        except Exception as e:
                                            self.log(f"Capture failed (Write Error): {e}")
                                
                            # Update history
                            if self.pilot.history and cmd in self.pilot.history[-1]:
                                self.pilot.history[-1] = self.pilot.history[-1].replace(cmd, f"{cmd} [OK]")
                                
                        # Update Vision Data after execution (History changed)
                        self.vision_worker.update_mission_data(history_log=self.pilot.history)
                                
                    else:
                        # Manual Mode (Placeholder)
                        time.sleep(1)
                    
                    if task_complete: break
                    time.sleep(0.5)
                
                if should_replan:
                    # Simple Replan Mock
                    self.log("Replanning triggered...")
                    break 
                
                task_idx += 1
            
            if self.running:
                self.log("Mission Complete. Landing.")
                self.controller.land()
                
        except Exception as e:
            self.log(f"Error in mission loop: {e}")
            import traceback
            traceback.print_exc()
        finally:
            self.finish_mission()

    def finish_mission(self):
        self.running = False
        self.root.after(0, lambda: self.reset_ui())

    def reset_ui(self):
        self.start_btn.config(state="normal")
        self.stop_btn.config(state="disabled")
        self.input_entry.config(state="normal")

if __name__ == "__main__":
    root = tk.Tk()
    app = UAVApp(root)
    root.mainloop()
