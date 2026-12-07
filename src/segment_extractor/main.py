from pathlib import Path
import sys

# Allow running directly via `streamlit run src/segment_extractor/main.py`
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.segment_extractor.ui import App


def main() -> None:
    """Entrypoint that instantiates and runs the Segment Extractor Streamlit app."""
    App().run()


if __name__ == "__main__":
    main()
