"""One command reproduces the whole project:   python run.py
load -> validate -> split -> tune (5-fold CV) -> choose threshold -> test once -> save."""
from src.pipeline import PediAppendixProject

if __name__ == "__main__":
    project = PediAppendixProject(random_state=42)
    project.run()
