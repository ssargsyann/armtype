"""Allow python -m armtype."""

# Reuse the direct launcher so both entry points validate the same layout.
from armtype.cli import main


# Propagate the CLI exit code when the package is run as a module.
raise SystemExit(main())
