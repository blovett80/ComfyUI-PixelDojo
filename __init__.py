from .media import NODES
from .pixeldojo_api import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

for name, (node, label) in NODES.items():
    NODE_CLASS_MAPPINGS[name] = node
    NODE_DISPLAY_NAME_MAPPINGS[name] = "PixelDojo " + label

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
