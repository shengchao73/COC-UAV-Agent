import sys
import os
from pathlib import Path

# Add project directory to sys.path
sys.path.append(str(Path(__file__).parent / "project"))

from project.main import main

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nMission Aborted by User.")
        sys.exit(0)
