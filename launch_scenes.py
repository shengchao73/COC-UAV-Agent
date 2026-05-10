import subprocess
import os
import sys
from pathlib import Path

SCENES_DIR = Path(r"e:\Users-1313we\Downloads\无人机\ue4场景")

def find_executables():
    """Recursively find .exe files in the scenes directory."""
    exes = []
    for root, dirs, files in os.walk(SCENES_DIR):
        for file in files:
            # Filter out known auxiliary binaries and crash reporters
            if file.lower().endswith(".exe") and \
               "CrashReportClient" not in root and \
               "UE4PrereqSetup" not in file and \
               "UEPrereqSetup" not in file and \
               "PrereqSetup" not in file and \
               "Engine/Binaries" not in root.replace("\\", "/"): # Skip engine binaries
                exes.append(Path(root) / file)

    # De-duplicate by exe name (prefer the shorter path, usually the real launcher)
    best_by_name = {}
    for p in exes:
        key = p.name.lower()
        if key not in best_by_name:
            best_by_name[key] = p
        else:
            if len(str(p)) < len(str(best_by_name[key])):
                best_by_name[key] = p

    return list(best_by_name.values())

def launch_scene(exe_path):
    """Launch the selected scene executable."""
    print(f"Launching {exe_path}...")
    try:
        # Launch detached process, setting CWD to the executable's directory
        # This is crucial for UE4 games to find their Content/Engine folders
        subprocess.Popen(
            [str(exe_path), "-ResX=640", "-ResY=480", "-Windowed"],
            cwd=str(exe_path.parent) 
        )
        print("Scene launched successfully!")
    except Exception as e:
        print(f"Error launching scene: {e}")

def main():
    print(f"Scanning for scenes in {SCENES_DIR}...")
    exes = find_executables()
    
    if not exes:
        print("No scene executables found.")
        return

    print("\nAvailable Scenes:")
    for i, exe in enumerate(exes):
        print(f"{i+1}. {exe.name} ({exe.parent})")
    
    choice = input("\nEnter the number of the scene to launch (or 'q' to quit): ")
    if choice.lower() == 'q':
        return
    
    try:
        idx = int(choice) - 1
        if 0 <= idx < len(exes):
            launch_scene(exes[idx])
        else:
            print("Invalid selection.")
    except ValueError:
        print("Invalid input.")

if __name__ == "__main__":
    main()
