"""Shared helper for loading lyingman sub-modules directly.

The lyingman __init__.py imports heavy dependencies (langchain_core, etc.)
that aren't needed for unit testing pure logic modules. This helper loads
individual .py files without triggering the package __init__.py.
"""
import importlib.util
import sys
import os
import types

LYINGMAN_DIR = os.path.join(os.path.dirname(__file__), "..", "lyingman")

# Mock langchain_core.tools so emotion_skills.py can be imported
if "langchain_core" not in sys.modules:
    _langchain_core = types.ModuleType("langchain_core")
    _langchain_core_tools = types.ModuleType("langchain_core.tools")
    _langchain_core_tools.tool = lambda fn=None, *args, **kwargs: fn if fn else (lambda f: f)
    _langchain_core.tools = _langchain_core_tools
    sys.modules["langchain_core"] = _langchain_core
    sys.modules["langchain_core.tools"] = _langchain_core_tools


def _load_module(module_name: str, file_name: str = None):
    """Load a module from the lyingman directory by filename, bypassing __init__.py."""
    full_name = f"lyingman.{module_name}"
    if full_name in sys.modules:
        return sys.modules[full_name]
    if file_name is None:
        file_name = module_name + ".py"
    filepath = os.path.join(LYINGMAN_DIR, file_name)
    spec = importlib.util.spec_from_file_location(full_name, filepath)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[full_name] = mod
    spec.loader.exec_module(mod)
    return mod


# Pre-load the dependency chain (order matters)
roles_mod = _load_module("roles")
game_state_mod = _load_module("game_state")
game_logic_mod = _load_module("game_logic")
event_system_mod = _load_module("event_system")
config_mod = _load_module("config")
config_loader_mod = _load_module("config_loader")
emotion_skills_mod = _load_module("emotion_skills")
