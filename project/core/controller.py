import time
import numpy as np
import cv2
import math
import sys
from pathlib import Path


AIRSIM_BACKEND = None
PROJECT_AIRSIM_AVAILABLE = False

PROJECT_AIRSIM_PYTHON_DIR = Path(__file__).resolve().parents[2] / "ProjectAirSim" / "client" / "python" / "projectairsim" / "src"
if PROJECT_AIRSIM_PYTHON_DIR.exists():
    projectairsim_path = str(PROJECT_AIRSIM_PYTHON_DIR)
    if projectairsim_path not in sys.path:
        sys.path.insert(0, projectairsim_path)
        print(f"[DEBUG] Added to sys.path: {projectairsim_path}")
else:
    print(f"[DEBUG] Path does not exist: {PROJECT_AIRSIM_PYTHON_DIR}")

PROJECT_AIRSIM_IMPORT_ERROR = ""

try:
    from projectairsim import ProjectAirSimClient, Drone, World
    from projectairsim.types import ImageType
    from projectairsim.utils import unpack_image
    PROJECT_AIRSIM_AVAILABLE = True
    print("[DEBUG] Project AirSim modules imported successfully!")
except ImportError as e:
    ProjectAirSimClient = None
    Drone = None
    World = None
    ImageType = None
    unpack_image = None
    missing_name = getattr(e, "name", "") or ""
    if missing_name and missing_name != "projectairsim":
        PROJECT_AIRSIM_IMPORT_ERROR = f"缺少依赖模块: {missing_name}"
    else:
        PROJECT_AIRSIM_IMPORT_ERROR = str(e)
    print(f"[DEBUG] Project AirSim import failed: {PROJECT_AIRSIM_IMPORT_ERROR}")

try:
    import airsim
    HAS_AIRSIM = True
    AIRSIM_BACKEND = "airsim"
    print("[DEBUG] Legacy airsim module found")
except ImportError:
    HAS_AIRSIM = False
    AIRSIM_BACKEND = None
    if PROJECT_AIRSIM_AVAILABLE:
        print("[DEBUG] Using Project AirSim vNext (no legacy airsim compatibility layer)")
    else:
        detail = f" ({PROJECT_AIRSIM_IMPORT_ERROR})" if PROJECT_AIRSIM_IMPORT_ERROR else ""
        print(f"Warning: Neither Project AirSim nor legacy AirSim available{detail}. Will use MockController if needed.")

from ..config import AIRSIM_IP, AIRSIM_PORT

class DroneController:
    def __init__(self):
        self.client = None
        self.projectairsim_client = None
        self.projectairsim_world = None
        self.projectairsim_drone = None
        self.backend = "mock"
        self.connection_status = "未连接"
        self.connection_error = ""
        print("[INIT] DroneController 初始化开始...")
        self.camera_aliases = {
            "front": ["front", "0", "front_center", "fpv"],
            "left": ["left", "1", "front_left"],
            "right": ["right", "2", "front_right"],
            "back": ["back", "3", "back_center", "rear"],
            "bottom": ["bottom", "4", "down", "downward"]
        }
        self.projectairsim_camera_aliases = {
            "front": ["front_center", "front", "FrontCamera", "0"],
            "left": ["front_left", "left", "LeftCamera", "1"],
            "right": ["front_right", "right", "RightCamera", "2"],
            "back": ["back_center", "rear", "back", "RearCamera", "3"],
            "bottom": ["DownCamera", "bottom", "down", "BottomCamera", "4"]
        }

        if PROJECT_AIRSIM_AVAILABLE:
            print("[INIT] 尝试连接 Project AirSim...")
            try:
                print("[INIT] 创建 ProjectAirSimClient...")
                self.projectairsim_client = ProjectAirSimClient()
                print("[INIT] 调用 client.connect()...")
                self.projectairsim_client.connect()
                print("[INIT] 创建 World...")
                self.projectairsim_world = World(self.projectairsim_client, "", delay_after_load_sec=0)
                print("[INIT] 推断无人机名称...")
                actor_name = self._guess_projectairsim_actor_name()
                print(f"[INIT] 使用无人机名称: {actor_name}")
                print("[INIT] 创建 Drone 对象...")
                self.projectairsim_drone = Drone(self.projectairsim_client, self.projectairsim_world, actor_name)
                print("[INIT] 启用 API 控制...")
                self.projectairsim_drone.enable_api_control()
                print("[INIT] 解锁无人机...")
                self.projectairsim_drone.arm()
                self.backend = "projectairsim"
                self.connection_status = f"已连接 Project AirSim ({actor_name})"
                print(f"[SUCCESS] {self.connection_status}")
                return
            except Exception as e:
                print(f"[ERROR] Project AirSim 连接失败: {type(e).__name__}: {e}")
                import traceback
                traceback.print_exc()
                self.projectairsim_client = None
                self.projectairsim_world = None
                self.projectairsim_drone = None
                self.connection_error = f"Project AirSim 连接失败: {e}"

        if HAS_AIRSIM:
            print(f"[INIT] 尝试连接旧版 AirSim RPC ({AIRSIM_IP}:{AIRSIM_PORT})...")
            try:
                self.client = airsim.MultirotorClient(ip=AIRSIM_IP, port=AIRSIM_PORT)
                self.client.confirmConnection()
                self.client.enableApiControl(True)
                self.client.armDisarm(True)
                self.backend = "airsim"
                self.connection_status = f"已连接 AirSim RPC ({AIRSIM_IP}:{AIRSIM_PORT})"
                print(f"[SUCCESS] {self.connection_status}")
            except Exception as e:
                print(f"[ERROR] AirSim RPC 连接失败: {type(e).__name__}: {e}")
                self.client = None
                extra = f"; {self.connection_error}" if self.connection_error else ""
                self.connection_error = f"AirSim RPC 连接失败: {e}{extra}"
                raise RuntimeError(self.connection_error)
        else:
            extra = f"; {self.connection_error}" if self.connection_error else ""
            import_detail = f"; Project AirSim 导入失败: {PROJECT_AIRSIM_IMPORT_ERROR}" if PROJECT_AIRSIM_IMPORT_ERROR else ""
            print(f"[ERROR] 没有可用的仿真客户端{import_detail}{extra}")
            raise RuntimeError(f"未检测到可用的仿真客户端{import_detail}{extra}")

    def get_connection_diagnostics(self):
        return {
            "backend": self.backend,
            "status": self.connection_status,
            "error": self.connection_error,
            "projectairsim_available": PROJECT_AIRSIM_AVAILABLE,
            "airsim_available": HAS_AIRSIM,
            "rpc_ip": AIRSIM_IP,
            "rpc_port": AIRSIM_PORT,
        }

    def _guess_projectairsim_actor_name(self):
        config = self.projectairsim_world.get_configuration()
        for actor in config.get("actors", []):
            if "robot-config" in actor:
                return actor.get("name", "Drone1")
        return "Drone1"

    def _projectairsim_pose_to_state(self, pose, battery=100.0):
        translation = pose.get("translation", {}) if isinstance(pose, dict) else {}
        rotation = pose.get("rotation", {}) if isinstance(pose, dict) else {}
        pos = np.array([
            float(translation.get("x", 0.0)),
            float(translation.get("y", 0.0)),
            float(translation.get("z", 0.0)),
        ], dtype=float)
        altitude = -pos[2]

        w = float(rotation.get("w", 1.0))
        x = float(rotation.get("x", 0.0))
        y = float(rotation.get("y", 0.0))
        z = float(rotation.get("z", 0.0))

        sinr_cosp = 2 * (w * x + y * z)
        cosr_cosp = 1 - 2 * (x * x + y * y)
        roll = math.atan2(sinr_cosp, cosr_cosp)

        sinp = 2 * (w * y - z * x)
        if abs(sinp) >= 1:
            pitch = math.copysign(math.pi / 2, sinp)
        else:
            pitch = math.asin(sinp)

        siny_cosp = 2 * (w * z + x * y)
        cosy_cosp = 1 - 2 * (y * y + z * z)
        yaw = math.atan2(siny_cosp, cosy_cosp)

        return {
            "pos": pos,
            "alt": altitude,
            "vel": np.array([0.0, 0.0, 0.0]),
            "speed": 0.0,
            "orientation": np.array([x, y, z, w]),
            "battery": battery,
            "roll": math.degrees(roll),
            "pitch": math.degrees(pitch),
            "yaw": math.degrees(yaw),
            "timestamp": time.time(),
        }

    def takeoff(self, altitude=5):
        if HAS_AIRSIM:
            # Check if event loop is already running (Tornado conflict)
            # AirSim Python client uses msgpack-rpc which uses Tornado IOLoop.
            # If we are in a thread, we might need to handle this.
            # But the error "IOLoop is already running" suggests we are trying to start a loop
            # inside an existing loop context or thread issue.
            
            # WORKAROUND: Use the client directly without Async wrappers if possible, 
            # OR wrap in a way that doesn't conflict. 
            # Actually, standard AirSim client calls like takeoffAsync().join() 
            # create a Future and wait for it.
            
            # If this is called from a thread (Mission Thread), it should be fine 
            # UNLESS AirSim client instance was created in a different thread context
            # that started an IOLoop?
            
            # The client is created in UAVApp.init_components (GUI Thread or Mission Thread?).
            # In gui_app.py: init_components is called by start_mission (GUI Thread).
            # Then mission_loop runs in a NEW Thread.
            # The client object is shared.
            # msgpack-rpc might not be thread-safe if IOLoop is involved.
            
            # Try using the synchronous versions if available? 
            # AirSim Python client only exposes Async + .join() pattern for most things.
            
            # FIX: Ensure we use a fresh client in the thread OR handle the loop.
            # However, creating a new client per thread is heavy.
            
            # Let's try to wrap the join in a way that respects existing loops?
            # Or simpler: Just use time.sleep for now if join() fails? 
            # No, we need to know when it's done.
            
            # The error specifically comes from msgpackrpc/future.py -> join -> loop.start().
            # It tries to start the IOLoop.
            
            # If IOLoop is already running, we can't start it again.
            # This happens if the client was created in a thread that started the loop,
            # and now we are in another thread?
            
            # Robust Fix: Use non-async calls where possible (e.g. simSetVehiclePose?) 
            # No, Takeoff is complex.
            
            # Let's try catching the RuntimeError and just waiting?
            # If IOLoop is running, the future might complete anyway?
            
            f = self.client.takeoffAsync()
            try:
                f.join()
            except RuntimeError as e:
                if "IOLoop is already running" in str(e):
                    # If loop is running, just wait for future to complete
                    # But AirSim's Future doesn't have a simple blocking wait without join() 
                    # that starts the loop.
                    # We might have to poll?
                    # This is a known issue with AirSim python client in multi-threaded apps.
                    
                    # Hack: Just wait a fixed time for takeoff
                    time.sleep(4) 
                else:
                    raise e
            
            f = self.client.moveToZAsync(-altitude, 1)
            try:
                f.join()
            except RuntimeError as e:
                if "IOLoop is already running" in str(e):
                    time.sleep(3)
                else:
                    raise e
        else:
            print(f"[Mock] Taking off to {altitude}m...")
            time.sleep(1)

    def land(self):
        if HAS_AIRSIM:
            f = self.client.landAsync()
            try:
                f.join()
            except RuntimeError as e:
                if "IOLoop is already running" in str(e):
                    time.sleep(4)
                else:
                    raise e
        else:
            print("[Mock] Landing...")
            time.sleep(1)

    def move_velocity(self, vx, vy, vz, yaw_rate, duration=0.1):
        """
        Move by velocity in body frame.
        """
        if HAS_AIRSIM:
            # Convert yaw_rate to DrivetrainType
            drivetrain = airsim.DrivetrainType.MaxDegreeOfFreedom
            yaw_mode = airsim.YawMode(is_rate=True, yaw_or_rate=math.degrees(yaw_rate))
            
            f = self.client.moveByVelocityBodyFrameAsync(
                float(vx), float(vy), float(vz), 
                float(duration), 
                drivetrain=drivetrain, 
                yaw_mode=yaw_mode
            )
            try:
                f.join()
            except RuntimeError as e:
                if "IOLoop is already running" in str(e):
                    # For movement, just wait duration
                    time.sleep(duration)
                else:
                    raise e
        else:
            print(f"[Mock] Moving: vx={vx:.2f}, vy={vy:.2f}, vz={vz:.2f}, yaw={yaw_rate:.2f}")

    def move_to_position_local(self, x, y, z, velocity=2.0):
        """
        Move to local NED position (relative to start).
        z is negative for altitude (Up).
        """
        if HAS_AIRSIM:
            f = self.client.moveToPositionAsync(float(x), float(y), float(z), float(velocity))
            try:
                f.join()
            except RuntimeError as e:
                if "IOLoop is already running" in str(e):
                    # Estimate duration
                    # We don't know current pos easily here without querying.
                    # Just wait a safe amount or poll?
                    # Let's wait 1s per 2m? 
                    # Better: Just sleep a bit. The command is async on server side anyway.
                    time.sleep(2) 
                else:
                    raise e
        else:
            print(f"[Mock] Moving to Pos: {x}, {y}, {z}")

    def get_state(self):
        """
        Returns a dict with state info (position, orientation, battery).
        """
        if self.backend == "projectairsim" and self.projectairsim_drone is not None:
            pose = self.projectairsim_drone.get_ground_truth_pose()
            battery = 100.0
            try:
                battery_state = self.projectairsim_drone.get_battery_state("Battery")
                battery = float(battery_state.get("battery_remaining", battery))
            except Exception:
                pass
            return self._projectairsim_pose_to_state(pose, battery=battery)

        if self.backend == "airsim":
            state = self.client.getMultirotorState()
            kinematics = state.kinematics_estimated
            # AirSim Z is negative for Up. Invert it for altitude.
            pos = kinematics.position.to_numpy_array()
            altitude = -pos[2] 
            
            # Calculate speed (magnitude of velocity vector)
            vel = kinematics.linear_velocity.to_numpy_array()
            speed = np.linalg.norm(vel)
            
            # Get Orientation (Quaternion)
            orientation = kinematics.orientation
            
            # Convert Quaternion to Euler (Roll, Pitch, Yaw)
            # airsim.to_eularian_angles returns (pitch, roll, yaw) in radians?
            # Let's use manual conversion to be safe and get Degrees
            # q = (w, x, y, z)
            w, x, y, z = orientation.w_val, orientation.x_val, orientation.y_val, orientation.z_val
            
            # Roll (x-axis rotation)
            sinr_cosp = 2 * (w * x + y * z)
            cosr_cosp = 1 - 2 * (x * x + y * y)
            roll = math.atan2(sinr_cosp, cosr_cosp)

            # Pitch (y-axis rotation)
            sinp = 2 * (w * y - z * x)
            if abs(sinp) >= 1:
                pitch = math.copysign(math.pi / 2, sinp) # use 90 degrees if out of range
            else:
                pitch = math.asin(sinp)

            # Yaw (z-axis rotation)
            siny_cosp = 2 * (w * z + x * y)
            cosy_cosp = 1 - 2 * (y * y + z * z)
            yaw = math.atan2(siny_cosp, cosy_cosp)
            
            return {
                "pos": pos,
                "alt": altitude,
                "vel": vel,
                "speed": speed,
                "orientation": orientation.to_numpy_array(),
                "battery": 100.0,
                "roll": math.degrees(roll),
                "pitch": math.degrees(pitch),
                "yaw": math.degrees(yaw),
                "timestamp": state.timestamp
            }
        else:
            return {
                "pos": np.array([0, 0, -5]),
                "alt": 5.0,
                "vel": np.array([0, 0, 0]),
                "speed": 0.0,
                "orientation": np.array([0, 0, 0, 1]),
                "battery": 95.0,
                "roll": 0.0,
                "pitch": 0.0,
                "yaw": 0.0,
                "timestamp": time.time()
            }

    def execute_command(self, command_str):
        """
        Parses and executes a command string like [[MOVE: 5]]
        """
        import re
        
        def safe_float(val, default=0.0):
            try:
                return float(val)
            except (ValueError, TypeError):
                return default

        # Updated regex to support filenames (quotes, dots) and broader args
        match = re.search(r"\[\[(\w+)(?::\s*([^\]]+))?\]\]", command_str)
        if not match:
            # If no command found, do nothing or log
            return False

        action = match.group(1).upper()
        # Parse value if exists, otherwise default
        try:
            val_str = match.group(2)
            if val_str and "," not in val_str:
                 value = safe_float(val_str)
            else:
                 value = 0.0
        except:
            value = 0.0

        # Log action
        print(f" > Controller executing: {action} (Args: {match.group(2)})")

        if action == "TAKEOFF":
            self.takeoff(value if value > 0 else 5)
        elif action == "LAND":
            self.land()
        elif action == "MOVE":
            # Move forward X meters at 2m/s
            speed = 2.0
            dist = safe_float(val_str) if val_str else 0.0
            duration = abs(dist) / speed
            vx = speed if dist > 0 else -speed
            self.move_velocity(vx, 0, 0, 0, duration)
        
        elif action == "MOVE_REL":
            # [[MOVE_REL: x, y, z]] (Body Frame: Forward, Right, Up)
            args_str = match.group(2) if match.group(2) else ""
            args = [x.strip() for x in args_str.split(",")]
            
            x = safe_float(args[0]) if len(args) > 0 and args[0] else 0.0
            y = safe_float(args[1]) if len(args) > 1 and args[1] else 0.0
            z = safe_float(args[2]) if len(args) > 2 and args[2] else 0.0
            
            # Convert to AirSim Body Frame (Z is Down)
            as_x = x
            as_y = y
            as_z = -z 
            
            print(f" > Executing Rel Move: Fwd={as_x}, Right={as_y}, Up={z}")
            
            speed = 2.0
            dist = math.sqrt(as_x**2 + as_y**2 + as_z**2)
            if dist > 0.1:
                duration = dist / speed
                vx = (as_x / dist) * speed
                vy = (as_y / dist) * speed
                vz = (as_z / dist) * speed
                
                self.move_velocity(vx, vy, vz, 0, duration)
            
        elif action == "MOVE_ABS":
            # [[MOVE_ABS: x, y, z]] (Local NED Frame / Absolute)
            args_str = match.group(2) if match.group(2) else ""
            args = [x.strip() for x in args_str.split(",")]
            
            x = safe_float(args[0]) if len(args) > 0 and args[0] else 0.0
            y = safe_float(args[1]) if len(args) > 1 and args[1] else 0.0
            z = safe_float(args[2]) if len(args) > 2 and args[2] else 0.0
            
            # AirSim uses NED. So Z input (Altitude) -> -Z
            ned_z = -z
            
            print(f" > Executing Abs Move: X={x}, Y={y}, Alt={z}")
            
            self.move_to_position_local(x, y, ned_z)

        elif action == "MEM_SAVE":
             print(f" > Memory Save Requested: {match.group(2)}")
             return ("MEM_SAVE", match.group(2))

        elif action == "MEM_SEARCH":
             print(f" > Memory Search Requested: {match.group(2)}")
             return ("MEM_SEARCH", match.group(2))

        elif action == "ROTATE":
            rate_deg = 30.0
            deg = safe_float(val_str) if val_str else 0.0
            duration = abs(deg) / rate_deg
            yaw_rate_rad = math.radians(rate_deg) if deg > 0 else math.radians(-rate_deg)
            self.move_velocity(0, 0, 0, yaw_rate_rad, duration)
        elif action == "ASCEND":
            dist = safe_float(val_str) if val_str else 0.0
            self.move_velocity(0, 0, -1.0, 0, abs(dist))
        elif action == "DESCEND":
            dist = safe_float(val_str) if val_str else 0.0
            self.move_velocity(0, 0, 1.0, 0, abs(dist))
        elif action == "HOVER":
            duration = safe_float(val_str) if val_str else 1.0
            if HAS_AIRSIM:
                try:
                    self.client.hoverAsync().join()
                except RuntimeError as e:
                    if "IOLoop is already running" in str(e):
                        pass
                    else:
                        raise
            time.sleep(duration)
        elif action == "CIRCLE":
            args_str = match.group(2) if match.group(2) else ""
            args = [x.strip() for x in args_str.split(",")]
            
            radius = safe_float(args[0]) if len(args) > 0 and args[0] else 5.0
            if radius <= 0.1: radius = 5.0
            
            direction = safe_float(args[1]) if len(args) > 1 and args[1] else 1.0 
            
            speed = 2.0 
            circumference = 2 * math.pi * radius
            duration = circumference / speed
            
            yaw_rate = speed / radius 
            
            if direction > 0: 
                 vy = speed
                 yaw_rate_val = - (speed / radius) 
            else: 
                 vy = -speed
                 yaw_rate_val = (speed / radius)
                 
            deg_s = math.degrees(yaw_rate_val)
            print(f" > Executing POI Circle: Radius={radius}m, Dir={direction}, Vy={vy}, YawRate={deg_s:.1f} deg/s")
            
            steps = 20
            dt = duration / steps
            for _ in range(steps):
                self.move_velocity(0, vy, 0, yaw_rate_val, dt)
            
            self.move_velocity(0, 0, 0, 0, 0.5)

        elif action == "SCAN_GRID":
            args_str = match.group(2) if match.group(2) else ""
            args = [x.strip() for x in args_str.split(",")]
            
            length = safe_float(args[0]) if len(args) > 0 and args[0] else 10.0
            width = safe_float(args[1]) if len(args) > 1 and args[1] else 10.0
            step = safe_float(args[2]) if len(args) > 2 and args[2] else 2.0 
            if step <= 0.1: step = 2.0
            
            print(f" > Executing Centered Scan Grid: {length}x{width}, Step={step}")
            
            speed = 2.0 
            
            start_z = -5.0 
            if HAS_AIRSIM:
                 pos = self.client.getMultirotorState().kinematics_estimated.position
                 start_z = pos.z_val
            
            def move_flat(vx, vy, duration):
                if HAS_AIRSIM:
                     self.client.moveByVelocityBodyFrameAsync(
                        safe_float(vx), safe_float(vy), 0, 
                        safe_float(duration), 
                        drivetrain=airsim.DrivetrainType.MaxDegreeOfFreedom, 
                        yaw_mode=airsim.YawMode(is_rate=False, yaw_or_rate=0)
                     ).join()
                else:
                     print(f"[Mock] Moving Flat: {vx}, {vy}")

            move_flat(speed, 0, (length/2)/speed)
            move_flat(0, -speed, (width/2)/speed)
            
            if HAS_AIRSIM: self.client.moveToZAsync(start_z, 1.0).join()
            
            num_passes = int(width / step)
            direction_flag = -1 
            
            for i in range(num_passes):
                v_long = speed if direction_flag == 1 else -speed
                move_flat(v_long, 0, length/speed)
                
                if i < num_passes - 1: 
                     move_flat(0, speed, step/speed)
                
                if HAS_AIRSIM: self.client.moveToZAsync(start_z, 1.0).join()
                
                direction_flag *= -1 
            
            end_x = (length/2) if (num_passes % 2 == 0) else -(length/2)
            end_y = -(width/2) + (num_passes-1)*step
            
            t_x = abs(end_x) / speed
            v_return_x = -speed if end_x > 0 else speed
            if t_x > 0.1:
                move_flat(v_return_x, 0, t_x)
                
            t_y = abs(end_y) / speed
            v_return_y = -speed if end_y > 0 else speed
            if t_y > 0.1:
                move_flat(0, v_return_y, t_y)

            if HAS_AIRSIM: self.client.moveToZAsync(start_z, 1.0).join()
            
            print(" > Scan Complete. Returned to origin.")
            
        elif action == "ALIGN":
            args_str = match.group(2) if match.group(2) else ""
            args = [x.strip() for x in args_str.split(",")]
            
            x_err = safe_float(args[0]) if len(args) > 0 and args[0] else 0.0
            y_err = safe_float(args[1]) if len(args) > 1 and args[1] else 0.0
            
            yaw_rate = x_err * 1.0 
            z_vel = y_err * 2.0 
            
            duration = 1.0
            
            print(f" > Aligning: X_Err={x_err:.2f} -> YawRate={yaw_rate:.2f}, Y_Err={y_err:.2f} -> Z_Vel={z_vel:.2f}")
            self.move_velocity(0, 0, z_vel, yaw_rate, duration)
            
        elif action == "PLAN":
             # [[PLAN: reason]]
             reason = match.group(2).strip() if match.group(2) else "No reason provided"
             return ("PLAN", reason)

        elif action == "DONE":
            return "DONE"
            
        elif action == "CAPTURE":
            # [[CAPTURE: cam_name, filename]]
            args_str = match.group(2) if match.group(2) else ""
            args = [x.strip() for x in args_str.split(",")]
            cam_name = (args[0] if len(args) > 0 else "front").strip().strip('"').strip("'").lower()
            
            filename_raw = ",".join(args[1:]).strip() if len(args) > 1 else ""
            # Sanitize filename (remove quotes, invalid chars)
            filename = filename_raw.strip().strip('"').strip("'")
            if not filename: filename = f"capture_{int(time.time())}.jpg"
            
            print(f" > Capture Requested: Cam={cam_name}, File={filename}")
            return ("CAPTURE", cam_name, filename)
        
        return True

    def get_images(self):
        """
        Captures images from multiple cameras.
        Returns: dict of numpy arrays (BGR format).
        """
        images = {}
        
        if self.backend == "projectairsim" and self.projectairsim_drone is not None:
            images = {name: None for name in self.projectairsim_camera_aliases}
            for logical_name, aliases in self.projectairsim_camera_aliases.items():
                for alias in aliases:
                    try:
                        responses = self.projectairsim_drone.get_images(alias, [ImageType.SCENE])
                    except Exception:
                        continue

                    response = responses.get(ImageType.SCENE)
                    if response is None:
                        continue

                    try:
                        image = unpack_image(response)
                    except Exception:
                        image = None

                    if image is not None:
                        if len(image.shape) == 2:
                            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
                        elif image.shape[2] == 4:
                            image = cv2.cvtColor(image, cv2.COLOR_RGBA2BGR)
                        else:
                            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
                        images[logical_name] = image
                        break

            if images["front"] is None:
                for fallback_name in ("left", "right", "back", "bottom"):
                    if images[fallback_name] is not None:
                        images["front"] = images[fallback_name]
                        break
            return images

        if self.backend == "airsim":
            images = {name: None for name in self.camera_aliases}

            def build_requests(camera_name):
                return [
                    airsim.ImageRequest(camera_name, airsim.ImageType.Scene, False, False),
                    airsim.ImageRequest(camera_name, airsim.ImageType.Scene, False, True)
                ]

            def decode_response(resp):
                if resp is None:
                    return None

                data = getattr(resp, "image_data_uint8", None)
                if not data:
                    return None

                img1d = np.frombuffer(data, dtype=np.uint8)
                if img1d.size == 0:
                    return None

                height = int(getattr(resp, "height", 0) or 0)
                width = int(getattr(resp, "width", 0) or 0)

                if getattr(resp, "compress", False):
                    decoded = cv2.imdecode(img1d, cv2.IMREAD_COLOR)
                    return decoded

                if height <= 0 or width <= 0:
                    decoded = cv2.imdecode(img1d, cv2.IMREAD_COLOR)
                    return decoded

                pixel_count = height * width
                if pixel_count <= 0:
                    return None

                channels = img1d.size // pixel_count
                if channels == 4:
                    bgra = img1d.reshape(height, width, 4)
                    return cv2.cvtColor(bgra, cv2.COLOR_BGRA2BGR)
                if channels == 3:
                    bgr = img1d.reshape(height, width, 3)
                    return bgr

                decoded = cv2.imdecode(img1d, cv2.IMREAD_COLOR)
                return decoded

            for logical_name, aliases in self.camera_aliases.items():
                for alias in aliases:
                    try:
                        responses = self.client.simGetImages(build_requests(alias))
                    except Exception:
                        continue

                    image = None
                    for response in responses:
                        image = decode_response(response)
                        if image is not None:
                            break

                    if image is not None:
                        images[logical_name] = image
                        break

            if images["front"] is None:
                for fallback_name in ("left", "right", "back", "bottom"):
                    if images[fallback_name] is not None:
                        images["front"] = images[fallback_name]
                        break
                
        else:
            # Return dummy noise images
            dummy = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
            images = {
                "front": dummy,
                "left": dummy,
                "right": dummy,
                "back": dummy,
                "bottom": dummy
            }
            
        return images

class MockAirSimClient:
    """Simulates basic AirSim client methods."""
    def confirmConnection(self): pass
    def enableApiControl(self, val): pass
    def armDisarm(self, val): pass
    def takeoffAsync(self): return self
    def landAsync(self): return self
    def moveToZAsync(self, z, v): return self
    def join(self): pass
