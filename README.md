# COC-UAV-Agent: Context Optical Compression for UAV Multi-modal Embodied Intelligence

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/license-Academic-green.svg)](LICENSE)

> **基于光学上下文压缩的无人机多模态Agent具身智能决策系统**  
> An embodied intelligence system that enables autonomous UAV decision-making through **Visual-Prompt Fusion Interface (V-PFI)** — compressing multi-view visual context into a single optically-fused image for efficient VLM reasoning.

---

## 1. Overview

Traditional embodied AI systems feed multi-camera streams and flight telemetry into LLMs/VLMs as lengthy text or multiple independent images, causing **token overflow**, **high latency**, and **poor spatial alignment**.

**COC-UAV-Agent** solves this via **optical context compression**:

- **Multi-view fusion**: Front / Left / Right / Back / Bottom camera feeds are stitched into one 1920×1080 composite.
- **HUD overlay**: Real-time flight data (altitude, speed, 3D coordinates, compass, artificial horizon) is rendered directly onto the image.
- **Task embedding**: Current sub-task, full mission context, and execution history are burned into the visual stream.
- **Single-shot VLM inference**: The VLM "sees" everything at a glance — just like a human pilot — dramatically reducing token cost and inference latency.

### Key Results

| Metric | Value |
|--------|-------|
| Context compression ratio | **~5×** (5 images → 1) |
| Token reduction | **~60–80%** vs. text-based prompting |
| Info fidelity | **87–95%** |
| End-to-end latency | **< 2 s** per decision cycle |

---

## 2. Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                        User Instruction                      │
└──────────────────────────┬──────────────────────────────────┘
                           ▼
┌─────────────────────────────────────────────────────────────┐
│  Planner Agent (LLM)  ──►  Atomic task decomposition        │
│  e.g. "fly to tower → scan → capture photo"                 │
└──────────────────────────┬──────────────────────────────────┘
                           ▼
┌─────────────────────────────────────────────────────────────┐
│  Drone Controller  ──►  Fetch 5-camera images + telemetry   │
└──────────────────────────┬──────────────────────────────────┘
                           ▼
┌─────────────────────────────────────────────────────────────┐
│  V-PFI Compressor  ──►  Optical fusion into single HUD      │
│  • Image stitching  • HUD overlay  • Task embedding         │
└──────────────────────────┬──────────────────────────────────┘
                           ▼
┌─────────────────────────────────────────────────────────────┐
│  Pilot Agent (VLM)  ──►  Spatial reasoning + control cmds   │
│  Output: [[MOVE:10]] [[ROTATE:90]] [[CAPTURE]] ...          │
└──────────────────────────┬──────────────────────────────────┘
                           ▼
┌─────────────────────────────────────────────────────────────┐
│  Memory System (RAG)  ──►  Cross-task long-term memory      │
│  ChromaDB vector store with graceful JSON fallback          │
└─────────────────────────────────────────────────────────────┘
```

### Module Responsibilities

| Module | File | Role |
|--------|------|------|
| **Planner Agent** | `project/agents/planner.py` | High-level task decomposition via text LLM (Qwen / GPT-4o-mini) |
| **Pilot Agent** | `project/agents/pilot.py` | Visual spatial decision-making via VLM (Qwen-VL / GPT-4o) |
| **V-PFI Compressor** | `project/core/compressor.py` | Optical context compression: stitch + HUD + embed |
| **Memory System** | `project/core/memory.py` | RAG with ChromaDB; auto-fallback to JSON keyword search |
| **Drone Controller** | `project/core/controller.py` | AirSim/ProjectAirSim API wrapper; auto Mock mode |
| **LLM Client** | `project/utils/llm_client.py` | Unified OpenAI-compatible API client |
| **GUI App** | `gui_app.py` | Tkinter visualization: real-time HUD, model switching, manual override |

---

## 3. Quick Start

### 3.1 Prerequisites

- Python 3.8+
- (Optional) [ProjectAirSim](https://github.com/microsoft/AirSim) or Microsoft AirSim UE4 environment

### 3.2 Install

```bash
pip install -r requirements.txt
```

### 3.3 Configure

Edit `project/config.py`:

```python
LLM_API_KEY = "sk-your-key"
LLM_API_BASE = "https://api.openai.com/v1"   # or DashScope / other compatible endpoint
LLM_MODEL_PLANNER = "qwen3.5-plus"           # Text LLM for planning
LLM_MODEL_PILOT = "qwen3-vl-flash"           # VLM for visual decision
```

> The system auto-detects AirSim on port `41451`. If unavailable, it gracefully falls back to **Mock Mode** (synthetic images + simulated telemetry) so you can develop without the simulator.

### 3.4 Run

**CLI mode:**
```bash
python run.py
# or with inline instruction
python run.py "fly to the red car and take a photo"
```

**GUI mode:**
```bash
python gui_app.py
```

---

## 4. V-PFI: Visual-Prompt Fusion Interface

The core innovation. Instead of sending 5 separate images + long text descriptions to the VLM, V-PFI renders everything into one **cockpit-style synthetic view**:

```
┌─────────┬──────────────────────┬─────────┐
│  Left   │      Front (Main)    │  Right  │
│ Camera  │     Camera (60%)     │ Camera  │
│  (20%)  │                      │  (20%)  │
├─────────┴──────────────────────┴─────────┤
│ Back │ HUD: ALT 15m | SPD 5m/s | BAT 87% │
│ Cam  │ Compass | 3D Axis | Task: Scan...  │
├──────┴───────────────────────────────────┤
│ History Log + Memory Recall Overlay      │
└──────────────────────────────────────────┘
```

**Benefits:**
- **Token efficiency**: One image vs. 5 images + lengthy text → ~60–80% token reduction.
- **Spatial alignment**: VLM sees spatial relationships natively; no coordinate system translation needed.
- **Human-pilot intuition**: HUD design mimics real cockpit instruments, leveraging VLM's pre-trained visual understanding.

---

## 5. Supported Commands

The Pilot Agent outputs structured JSON containing command sequences:

| Command | Example | Description |
|---------|---------|-------------|
| `[[TAKEOFF:h]]` | `[[TAKEOFF:5]]` | Take off to `h` meters |
| `[[LAND]]` | `[[LAND]]` | Vertical landing |
| `[[MOVE:d]]` | `[[MOVE:20]]` | Fly forward `d` meters (max 100) |
| `[[MOVE_REL:x,y,z]]` | `[[MOVE_REL:0,0,5]]` | Relative move (forward, right, up) |
| `[[ROTATE:deg]]` | `[[ROTATE:90]]` | Yaw rotation (+ = right, – = left) |
| `[[ASCEND:d]]` / `[[DESCEND:d]]` | `[[ASCEND:3]]` | Vertical climb / descent |
| `[[HOVER:t]]` | `[[HOVER:3]]` | Hover for `t` seconds |
| `[[ALIGN:x,y]]` | `[[ALIGN:0.1,-0.2]]` | Align target to crosshair (-1 ~ 1) |
| `[[CIRCLE:r,dir]]` | `[[CIRCLE:10,1]]` | Orbit radius `r`, dir: 1 CW / -1 CCW |
| `[[CAPTURE:cam,name]]` | `[[CAPTURE:front,tower]]` | Capture photo from camera |
| `[[MEM_SAVE:name]]` | `[[MEM_SAVE:tower_loc]]` | Save location to memory |
| `[[MEM_SEARCH:name]]` | `[[MEM_SEARCH:tower]]` | Retrieve from memory |
| `[[DONE]]` | `[[DONE]]` | Mark current sub-task complete |

---

## 6. Project Structure

```
.
├── project/
│   ├── agents/
│   │   ├── planner.py          # Task decomposition (LLM)
│   │   └── pilot.py            # Visual decision (VLM)
│   ├── core/
│   │   ├── compressor.py       # V-PFI optical compression
│   │   ├── memory.py           # RAG memory (ChromaDB / JSON)
│   │   └── controller.py       # AirSim / Mock interface
│   ├── utils/
│   │   └── llm_client.py       # Unified LLM API client
│   ├── config.py               # API keys, paths, HUD style
│   └── main.py                 # Main execution loop
├── run.py                      # CLI entry point
├── gui_app.py                  # Tkinter GUI with real-time HUD
├── launch_scenes.py            # Auto-detect & launch UE4 scenes
├── requirements.txt            # Python dependencies
└── README.md                   # This file
```

---

## 7. License

This project is released under an **Academic License** for research and educational purposes.  
See [LICENSE](LICENSE) for details.

---

## 8. Citation

If you use this work in your research, please cite:

```bibtex
@thesis{coc_uav_agent_2025,
  title   = {基于光学上下文压缩的无人机多模态Agent具身智能决策系统研究},
  author  = {},
  year    = {2025},
  type    = {本科毕业论文}
}
```

---

## 9. Acknowledgements

- [ProjectAirSim](https://github.com/microsoft/AirSim) / Microsoft AirSim for the UAV simulation platform.
- Qwen-VL, GPT-4o for multi-modal reasoning capabilities.
