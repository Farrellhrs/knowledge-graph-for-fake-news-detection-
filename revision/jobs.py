"""
Run training jobs in parallel (the equivalent of the old --parallel --workers N).

Reads jobs from stdin, one per line:  <name> TAB <done-marker path> TAB <command>
  * a job whose done-marker exists is skipped without starting Python
  * up to --jobs commands run at once; each writes to <log-dir>/<name>.log
  * Ctrl+C / SIGTERM is forwarded to every running job (they stop cleanly and
    resume from their last checkpoint on the next run); queued jobs are dropped
  * a failed job does not stop the others; failures are listed at the end and the
    exit code is 1, so re-running the same command retries only what is missing

    python -m revision.jobs --jobs 2 --log-dir ../work/logs < jobs.tsv
"""

import argparse
import shlex
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path


def stamp():
    return datetime.now().strftime("%H:%M:%S")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--log-dir", required=True)
    ap.add_argument("--label", default="jobs")
    a = ap.parse_args()
    log_dir = Path(a.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    queue, skipped = [], 0
    for line in sys.stdin:
        line = line.rstrip("\n")
        if not line.strip():
            continue
        name, marker, cmd = line.split("\t", 2)
        if Path(marker).exists():
            skipped += 1
        else:
            queue.append((name, cmd))
    total = len(queue)
    print(f"[{stamp()}] {a.label}: {total} to run, {skipped} already finished, {a.jobs} in parallel", flush=True)

    running, failed, done = {}, [], 0
    stopping = False

    def stop(signum, frame):
        nonlocal stopping
        if stopping:
            for p, _ in running.values():
                p.kill()
            return
        stopping = True
        print(f"\n[{stamp()}] stopping {len(running)} running job(s); they resume on the next run "
              f"(press Ctrl+C again to force)", flush=True)
        for p, _ in running.values():
            p.send_signal(signal.SIGINT)

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)

    while (queue and not stopping) or running:
        while queue and not stopping and len(running) < a.jobs:
            name, cmd = queue.pop(0)
            log = open(log_dir / f"{name}.log", "a")
            log.write(f"\n===== {datetime.now().isoformat()} {cmd}\n")
            log.flush()
            # own session: Ctrl+C reaches only this runner, which forwards it in a controlled way
            p = subprocess.Popen(shlex.split(cmd), stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            running[name] = (p, time.time())
            print(f"[{stamp()}] start  {name}", flush=True)
        time.sleep(1)
        for name, (p, t0) in list(running.items()):
            rc = p.poll()
            if rc is None:
                continue
            del running[name]
            mins = (time.time() - t0) / 60
            if stopping:
                print(f"[{stamp()}] paused {name}", flush=True)
            elif rc == 0:
                done += 1
                print(f"[{stamp()}] done   {name} ({mins:.1f} min) [{done}/{total}]", flush=True)
            else:
                failed.append(name)
                print(f"[{stamp()}] FAILED {name} (exit {rc}, see {log_dir / (name + '.log')})", flush=True)

    if stopping:
        sys.exit(130)
    if failed:
        print(f"[{stamp()}] {a.label}: {len(failed)} failed: {', '.join(failed)}. "
              f"Re-run the same command to retry them.", flush=True)
        sys.exit(1)
    print(f"[{stamp()}] {a.label}: all finished", flush=True)


if __name__ == "__main__":
    main()
