"""Agent cooperation utilities.

WebSearch is now provided by shared.agent_utils.
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..'))

from shared.agent_utils import WebSearch

websearch = WebSearch(api_key="51109e5e1fd67c96a7a51eb74e5ae8ca.SCpBvbMmVT6i3axx")


from langchain_experimental.utilities import PythonREPL
repl = PythonREPL()
