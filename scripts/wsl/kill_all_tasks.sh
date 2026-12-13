#!/bin/bash
# Canonical Emergency Task Killer: cancel in-flight tasks, kill workers, and
# clear slot leases in the Castor state dir.
# Note: do NOT use 'set -e' so all cleanup steps execute unconditionally.
#
# The state dir is `~/.castor` (tasks/, tasks/slots/). On a WSL distro whose
# `~/.castor` is symlinked to the Windows master, the SAME files are visible
# from both sides — but each OS's status server binds its own loopback, so a
# port recorded by the other OS is unreachable from here. Prefer the local
# status port file for THIS host, fall back to the configured default, and
# never probe the Windows host IP: the status server binds 127.0.0.1 only.
# Note: do NOT use 'set -e' so all cleanup steps execute unconditionally.

STATE_DIR="${CASTOR_STATE_DIR:-$HOME/.castor}"

echo "[kill_all_tasks:wsl] 1. Notifying local status coordinator..."
# This host's scope-stamped port file (written by this OS's status server),
# then the legacy unscoped file, then the configured default port.
NOTIFIED=0
for port_file in "$STATE_DIR"/ports/status.*.port; do
  [ -f "$port_file" ] || continue
  PORT=$(tr -dc '0-9' < "$port_file" 2>/dev/null)
  [ -n "$PORT" ] || continue
  if curl -s -m 2 -X POST "http://127.0.0.1:$PORT/tasks/cancel_all" >/dev/null 2>&1; then
    echo "   -> cancel_all accepted on 127.0.0.1:$PORT"
    NOTIFIED=1
  fi
done
if [ "$NOTIFIED" -eq 0 ]; then
  # Default port (config.ports.status); may be another OS's server — the
  # loopback bind means this only succeeds when THIS host runs one.
  curl -s -m 2 -X POST http://127.0.0.1:18021/tasks/cancel_all >/dev/null 2>&1 || true
fi

echo "[kill_all_tasks:wsl] 2. Terminating running worker processes..."
# Detached slot-holder workers (`castor __sem_child`) are the only background
# Castor processes; task work itself runs in-process inside the MCP server.
pkill -9 -f 'castor __sem_child' 2>/dev/null || true

echo "[kill_all_tasks:wsl] 3. Purging slot leases..."
rm -f "$STATE_DIR"/tasks/slots/*.json 2>/dev/null || true

echo "[kill_all_tasks:wsl] 4. Updating in-flight task records on disk..."
python3 - "$STATE_DIR" << 'PYEOF' 2>/dev/null || true
import json, glob, os, sys, time

state_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/.castor")
task_dirs = [os.path.join(state_dir, "tasks")]

for d in task_dirs:
    if not os.path.isdir(d):
        continue
    for f in glob.glob(os.path.join(d, "task_*.json")):
        try:
            with open(f, "r", encoding="utf-8") as fp:
                data = json.load(fp)
            if data.get("status") in ("completed", "failed", "cancelled"):
                continue
            data["status"] = "cancelled"
            data["reason"] = "Cancelled by emergency task killer."
            data["ended_at"] = int(time.time() * 1000)
            with open(f, "w", encoding="utf-8") as fp:
                json.dump(data, fp, indent=2)
            print(f"   -> Cancelled disk task: {os.path.basename(f)}")
        except Exception:
            pass
PYEOF

echo "[kill_all_tasks:wsl] Done. All worker processes stopped and leases cleared."