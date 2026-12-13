# The project is installed editable, so env/, council and evaluation/ import directly.
# scripts/ is a script directory rather than a package, so it is not installed; put it
# on the path the same way scripts/train_reinforce_twin.py does when it imports
# run_evaluation at runtime.
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
