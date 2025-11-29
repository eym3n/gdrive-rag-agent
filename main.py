import os
import sys
from pathlib import Path


def main():
    """
    Entry point to run the Streamlit application.
    """
    app_path = Path(__file__).parent / "src" / "ui" / "streamlit_app.py"

    print(f"Starting Streamlit app from {app_path}...")

    # Use sys.executable to ensure we use the same python environment
    os.execv(sys.executable, [sys.executable, "-m", "streamlit", "run", str(app_path)])


if __name__ == "__main__":
    main()
