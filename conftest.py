"""
Shared pytest configuration and fixtures.
"""
import sys
import os

# Ensure the project root is on the path for all test files
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
