"""Check the source layout using only the Python standard library."""

import argparse
from pathlib import Path


# Check that the launcher can find its source files using only the standard library.
def main() -> int:
    # Require an explicit check so a bare invocation can show usage.
    parser = argparse.ArgumentParser(description="ArmType remote development project")
    parser.add_argument("--check", action="store_true", help="Check source and remote configuration files")
    arguments = parser.parse_args()
    if not arguments.check:
        parser.print_help()
        return 0

    # Resolve required files relative to the source so the check works from any folder.
    root = Path(__file__).resolve().parent.parent
    required = ("configs/remote.json", "infra/modal_app.py", "docker/Dockerfile", "scripts/modal.ps1", "requirements/remote.txt")
    missing = [name for name in required if not (root / name).is_file()]
    if missing:
        print("Missing files: " + ", ".join(missing))
        return 1
    # Report success and show the command for verifying Modal access.
    print("ArmType source layout is ready.")
    print("Compute and persistent model storage use Modal.")
    print("Connection check: .\\scripts\\modal.ps1 Check")
    return 0
