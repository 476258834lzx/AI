"""Agent plan utilities.

WebSearch is now provided by shared.agent_utils.
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..'))

from shared.agent_utils import WebSearch

websearch = WebSearch(api_key="b93302ef60ff45e4b92f65bbfcab6636.duqW1qveGPNb8Wo2")
