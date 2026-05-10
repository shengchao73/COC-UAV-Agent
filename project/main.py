import time
import cv2
import json
import logging
from pathlib import Path
from .config import OUTPUT_DIR, LLM_API_KEY, LLM_API_BASE
from .agents.planner import PlannerAgent
from .agents.pilot import PilotAgent
from .core.compressor import VPFICompressor
from .core.memory import MemorySystem
from .core.controller import DroneController
from .utils.llm_client import LLMClient

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def _sanitize_filename(name: str) -> str:
    if not name:
        return ""
    name = str(name).strip().strip('"').strip("'")
    name = name.replace("\\", "_").replace("/", "_")
    invalid = '<>:"/\\|?*'
    name = "".join("_" if ch in invalid or ord(ch) < 32 else ch for ch in name)
    name = name.strip().strip(".")
    return name

def main():
    logger.info("Starting UAV Agent System...")
    
    # Initialize Components
    llm_client = LLMClient(api_key=LLM_API_KEY)
    planner = PlannerAgent(llm_client)
    pilot = PilotAgent(llm_client)
    compressor = VPFICompressor()
    memory = MemorySystem()
    controller = DroneController()

    # 1. Get User Instruction
    import sys
    if len(sys.argv) > 1:
        instruction = " ".join(sys.argv[1:])
    else:
        # Check if running in non-interactive mode
        if not sys.stdin.isatty():
             # Try to read from stdin if piped
             try:
                 instruction = sys.stdin.read().strip()
             except:
                 instruction = ""
        else:
             instruction = input("Enter mission instruction (e.g., 'Find the red car near the park'): ")
    
    if not instruction:
        instruction = "Take off and hover at 5 meters."
    
    logger.info(f"Planning mission for: {instruction}")
    
    # 2. Plan Mission
    tasks = planner.plan(instruction)
    if not tasks:
        logger.error("Failed to generate plan. Exiting.")
        return

    logger.info(f"Plan generated: {len(tasks)} tasks.")
    for t in tasks:
        logger.info(f" - {t}")

    # 3. Execution Loop
    task_idx = 0
    
    while task_idx < len(tasks):
        current_task_desc = tasks[task_idx]
        logger.info(f"Executing Task {task_idx+1}/{len(tasks)}: {current_task_desc}")
        
        # Inner Loop: Real-time control for current task
        start_time = time.time()
        should_replan = False
        
        while True:
            # A. Observe
            images = controller.get_images()
            state = controller.get_state()
            
            # B. Memory Recall
            mem_overlay = None
            
            # C. Compress (V-PFI)
            # Pass Pilot history to Compressor for rendering
            # Updated to pass full instruction and progress
            composite_img = compressor.compress(
                images, 
                state, 
                current_task_desc, 
                pilot.history, 
                mem_overlay,
                full_mission=instruction,
                progress=(task_idx + 1, len(tasks))
            )
            
            # Save for debugging/viewing
            output_path = OUTPUT_DIR / "latest_view.jpg"
            # Ensure cv2 is available (it should be, imported at top)
            try:
                is_success, buffer = cv2.imencode(".jpg", composite_img)
                if is_success:
                    with open(str(output_path), "wb") as f:
                        f.write(buffer)
            except Exception as e:
                logger.error(f"Failed to save debug image: {e}")
            
            # D. Decide (Pilot Agent)
            # Returns a string command like "[[MOVE: 5]]"
            command_str = pilot.decide(str(OUTPUT_DIR / "latest_view.jpg"), current_task_desc)
            logger.info(f"Pilot Command: {command_str}")
            
            # E. Act (Execute discrete command OR sequence)
            # Split multiple commands: "[[A]] [[B]]" -> ["[[A]]", "[[B]]"]
            import re
            m = re.search(r"<instruction>(.*?)</instruction>", command_str, re.DOTALL | re.IGNORECASE)
            instruction_text = m.group(1).strip() if m else command_str
            commands = re.findall(r"\[\[.*?\]\]", instruction_text)
            
            if not commands:
                # If no strict command found, check if it's a bare PLAN request (though prompt encourages format)
                if "[[PLAN" in instruction_text:
                     # Attempt to parse manually if regex failed or just treat as generic plan
                     logger.info("Pilot requested replanning (inferred).")
                     should_replan = True
                     # Extract reason if possible, otherwise generic
                     reason = instruction_text
                     # Call Planner
                     new_tasks = planner.plan(instruction, context=reason)
                     if new_tasks:
                         tasks = new_tasks
                         task_idx = 0
                         logger.info(f"New Plan generated: {len(tasks)} tasks.")
                     break
                pass
            
            task_complete = False
            for cmd in commands:
                result = controller.execute_command(cmd)
                
                if result == "DONE":
                    elapsed = time.time() - start_time
                    logger.info(f"Task {task_idx+1} Completed in {elapsed:.1f}s.")
                    task_complete = True
                    break
                
                # Append status to history if command was successful
                # Find the last occurrence of this command in history and append [OK]
                # Note: This is a bit tricky since history has the full LLM text.
                # We'll assume the LLM just generated this command.
                if pilot.history and cmd in pilot.history[-1]:
                     pilot.history[-1] = pilot.history[-1].replace(cmd, f"{cmd} [OK]")
                if isinstance(result, tuple):
                    # Handle Tuple return for special commands
                    if result[0] == "PLAN":
                        reason = result[1]
                        logger.info(f"Pilot requested replanning: {reason}")
                        new_tasks = planner.plan(instruction, context=reason)
                        if new_tasks:
                            tasks = new_tasks
                            task_idx = 0
                            logger.info(f"New Plan generated: {len(tasks)} tasks.")
                            should_replan = True
                        break
                    
                    elif result[0] == "MEM_SAVE":
                        desc = result[1]
                        # Get current state
                        state = controller.get_state()
                        pos = state.get("pos")
                        if pos is not None:
                             # Convert numpy to list
                             pos_list = pos.tolist() if hasattr(pos, "tolist") else list(pos)
                             mem_text = f"Location: {desc}. Coordinates: {pos_list}. Altitude: {state.get('alt', 0)}"
                             logger.info(f"Saving Memory: {mem_text}")
                             memory.add_memory(mem_text, metadata={"type": "location", "pos": str(pos_list)})
                             pilot.history.append(f"System: Saved location '{desc}' at {pos_list}")
                        else:
                             pilot.history.append(f"System: Failed to save location '{desc}' (No GPS)")
                    
                    elif result[0] == "MEM_SEARCH":
                        query = result[1]
                        logger.info(f"Searching Memory: {query}")
                        results = memory.query_memory(query, k=1)
                        if results:
                            top = results[0]
                            res_text = top['text']
                            pilot.history.append(f"System: Found memory: {res_text}")
                        else:
                            pilot.history.append(f"System: No memory found for '{query}'")

                    elif result[0] == "CAPTURE":
                        cam_name, filename = result[1], result[2]
                        logger.info(f"Capturing image from {cam_name} as {filename}")
                        
                        try:
                            # Check if we have the image in current 'images' dict
                            if cam_name in images:
                                img = images[cam_name]
                            else:
                                img = images.get("front") # Fallback
                            
                            if img is not None:
                                filename = _sanitize_filename(filename)
                                if not filename:
                                    filename = f"capture_{int(time.time())}.jpg"

                                ext = Path(filename).suffix.lower()
                                encode_ext = ".png" if ext == ".png" else ".jpg"
                                if ext not in (".jpg", ".jpeg", ".png"):
                                    filename += encode_ext
                                    ext = encode_ext

                                save_path = OUTPUT_DIR / filename
                                is_success, buffer = cv2.imencode(encode_ext, img)
                                if not is_success:
                                    logger.error(f"Failed to encode image: {filename}")
                                    pilot.history.append(f"System: Failed to save image {filename} (Encode Error)")
                                else:
                                    try:
                                        with open(str(save_path), "wb") as f:
                                            f.write(buffer)
                                        logger.info(f"Image saved to {save_path}")
                                        pilot.history.append(f"System: Image captured: {filename}")
                                    except Exception as e:
                                        logger.error(f"Failed to write image: {save_path} ({e})")
                                        pilot.history.append(f"System: Failed to write image {filename} ({e})")
                            else:
                                 pilot.history.append(f"System: Failed to capture image (No Data)")
                        except Exception as e:
                            logger.error(f"Capture failed: {e}")
                            pilot.history.append(f"System: Capture failed: {e}")

                # Handle Standard Success (True) or Legacy string return
                elif result == "PLAN":
                    logger.info("Pilot requested replanning (legacy).")
                    new_tasks = planner.plan(instruction, context="Pilot requested replanning.")
                    if new_tasks:
                        tasks = new_tasks
                        task_idx = 0
                        should_replan = True
                    break
                
                else:
                    # Standard command success (e.g. MOVE, HOVER returned True/None)
                    # Append status to history if command was successful
                    if pilot.history and cmd in pilot.history[-1]:
                         pilot.history[-1] = pilot.history[-1].replace(cmd, f"{cmd} [OK]")
            
            if should_replan:
                break

            if task_complete:
                break
            
            # Timeout check removed as per user request
            # if time.time() - start_time > 60: 
            #    logger.info(f"Task {task_idx+1} Timeout. Moving to next.")
            #    break
                
            time.sleep(0.5)
            
        if should_replan:
            continue # Restart outer loop with new tasks and task_idx=0 (which was reset above)
            
        task_idx += 1

    logger.info("Mission Complete. Landing.")
    controller.land()

if __name__ == "__main__":
    main()
