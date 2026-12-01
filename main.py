import sys

from kig.cli import main

if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        if len(sys.argv) > 2 and sys.argv[1] == "smoke-ui":
            from pathlib import Path
            import traceback
            Path(sys.argv[2]).write_text(traceback.format_exc(), encoding="utf-8")
            sys.exit(1)
        raise

