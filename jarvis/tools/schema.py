"""schema.py: the helper every tool module uses to describe itself to the model.

Kept in its own file so tool modules and tools/__init__.py don't import
each other in a circle (Python can't load two files that need each other
first).
"""


def tool(name: str, description: str, properties: dict | None = None, required: list | None = None):
    """Build the tool description format the model expects."""
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties or {},
                "required": required or [],
            },
        },
    }
