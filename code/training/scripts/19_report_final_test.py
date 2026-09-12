"""Combine only the four completed saved evaluations; never runs inference."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.final_evaluation import aggregate

if __name__ == "__main__":
    aggregate()
