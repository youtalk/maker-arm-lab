"""While the arm holds with no command and J2 or J3 is over the limit: a line on the terminal
every 10 s. It only reads the daemon's state, and it ends with the daemon.

    python3 heat.py CLI INTERFACE SOCKET TTY [LIMIT_C]
"""

import json
import subprocess
import sys
import time
from pathlib import Path

cli, interface, socket, tty = sys.argv[1:5]
limit = float(sys.argv[5]) if len(sys.argv) > 5 else 52.0
"""C. The way home closes at 58 C, and an arm that holds the start pose warms by 3 C a minute."""
command = [cli, "status", "--interface", interface, "--socket", socket]
missing = 0
while missing < 5:
    out = subprocess.run(command, capture_output=True, text=True, check=False).stdout
    line = next((x[7:] for x in out.splitlines() if x.startswith("STATUS ")), None)
    missing = 0 if line else missing + 1
    state = json.loads(line) if line else {"mode": None}
    if state["mode"] == "holding":
        hot = max((t for t in state["temp_c"][1:3] if t is not None), default=0.0)
        if hot > limit:
            text = f">>> THE SHOULDER IS AT {hot:.0f} C AND THE ARM HOLDS. Type the step now:  home"
            print(time.strftime("%T"), text, flush=True)
            try:
                Path(tty).write_text(f"\r\n\a{text}\r\n")
            except OSError:
                pass  # the terminal is gone, the log has the line
            time.sleep(8)
    time.sleep(2)
