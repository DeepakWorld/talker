import os
import sys

# Get the absolute path to the SadTalker folder
now_dir = os.path.dirname(os.path.abspath(__file__))

# Add the SadTalker folder to the very front of the system path
if now_dir not in sys.path:
    sys.path.insert(0, now_dir)

try:
    from .nodes.SadTalkerNode import SadTalkerNode
    from .nodes.LoadRefVideo import LoadRefVideo

    NODE_CLASS_MAPPINGS = {
        "SadTalker": SadTalkerNode,
        "LoadRefVideo": LoadRefVideo
    }

    NODE_DISPLAY_NAME_MAPPINGS = {
        "SadTalker": "SadTalker",
        "LoadRefVideo": "LoadRefVideo"
    }
    print("### [SadTalker] Nodes Loaded Successfully!")
except Exception as e:
    print(f"### [SadTalker] Critical Load Error: {e}")

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
