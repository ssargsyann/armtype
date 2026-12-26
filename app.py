"""Run the initial ArmType workspace checks."""

# Share the same lightweight CLI for direct and module launches.
from armtype.cli import main


# Run the CLI on direct invocation so importing app.py stays safe.
if __name__ == "__main__":
    raise SystemExit(main())
