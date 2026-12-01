import json
import subprocess
import sys


def test_worker_replies_one_json_line_per_request_and_survives_errors(tmp_path):
    p = subprocess.Popen(
        [sys.executable, "-m", "dualcam.ui.worker"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    try:
        for req in ({"step": "explode", "session": str(tmp_path)}, {"step": "decode", "session": str(tmp_path)}):
            p.stdin.write(json.dumps(req) + "\n")
            p.stdin.flush()
            reply = json.loads(p.stdout.readline())
            assert reply["ok"] is False and reply["error"]
    finally:
        p.stdin.close()
        p.wait(timeout=10)
