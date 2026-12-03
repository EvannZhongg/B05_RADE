"""Small stdlib-only launcher; runs as a script to avoid importing the Agent."""

import os
import subprocess
import sys

from resource_limits import enter_scope


if __name__ == "__main__":
    try:
        enter_scope(sys.argv[1])
    except Exception as error:
        sys.exit(f"Cannot enter process resource scope: {error}")
    command = sys.argv[2:]
    if os.name == "nt":
        sys.exit(subprocess.call(command))
    os.execvpe(command[0], command, os.environ)
