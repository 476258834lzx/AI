"""conftest.py - pytest auto-imports this file.

Sets up module loading for lyingman sub-modules without triggering __init__.py.
Test files access loaded modules via `from _test_helpers import *`.
"""
import sys
import os

# Ensure the tests directory is on the path so _test_helpers can be imported
sys.path.insert(0, os.path.dirname(__file__))
