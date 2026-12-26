"""Run a machine's experiment queue, one run after another, forever.
When its own queue is empty it takes the next free run from
queues/shared.txt (the pool), so no machine waits idle (D37).

python src/run_queue.py pc      (Windows PC, CPU)
python src/run_queue.py mac     (MacBook M1, GPU through MPS)
python src/run_queue.py gpu     (Windows laptop, NVIDIA GPU through CUDA)

Reads queues/<name>.txt: one run per line, the arguments of train.py
(lines starting with # are skipped). A finished run is recorded in
queues/<name>.done, so the queue can be stopped and started again at any
time. When nothing is left it waits and picks up lines added later, so it
never needs restarting. train.py checks the validation CER after every
epoch and keeps the best checkpoint.
"""

import hashlib
import os
import subprocess
import sys
import time

import data as D

name = sys.argv[1]
qdir = f"{D.ROOT}/queues"
queue = f"{qdir}/{name}.txt"
own_done = f"{qdir}/{name}.done"
device = "mps" if name == "mac" else "cuda" if name.startswith("gpu") else "cpu"
threads = "10" if name == "pc" else "8"
src = os.path.dirname(os.path.abspath(__file__))

# one runner per machine (D98): a second copy (a logon task + a watchdog
# restart) took the same run and both trained into one checkpoint. The lock
# is a file in the machine's own temp folder, held open while this runs; the
# OS frees it when the process dies, so a crash never leaves it stuck.
import tempfile
_lock = open(os.path.join(tempfile.gettempdir(), f"ahd_runner_{name}.lock"), "a+")
try:
    if os.name == "nt":
        import msvcrt
        msvcrt.locking(_lock.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl
        fcntl.flock(_lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
except OSError:
    print(f"another run_queue.py {name} is already running on this machine; exiting", flush=True)
    sys.exit(0)


def lines(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [l.strip() for l in f if l.strip() and not l.strip().startswith("#")]


shared = f"{qdir}/shared.txt"            # pool for whichever machine is free
shared_done = f"{qdir}/shared.done"
claims = f"{qdir}/claims"


def claim(line):
    """Take a pool run for this machine; False if another machine has it.
    Creating a file with O_EXCL is atomic on the share (D37)."""
    os.makedirs(claims, exist_ok=True)
    path = f"{claims}/{hashlib.sha1(line.encode()).hexdigest()[:12]}"
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        with open(path, encoding="utf-8") as f:
            return f.read().strip() == name     # ours: restarted after a stop
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(name)
    return True


HB = f"{qdir}/heartbeat"


def beat(state):
    """queues/heartbeat/<name>.txt: time, state and run, rewritten every
    minute, so the PC can see a machine that stopped (src/status.py, D88)."""
    try:
        os.makedirs(HB, exist_ok=True)
        with open(f"{HB}/{name}.txt", "w", encoding="utf-8") as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}\t{state}\n")
    except OSError:
        pass                                 # the share is down: nothing to do


def run(line):
    args = line.split() + ["--device", device, "--threads", threads]
    p = subprocess.Popen([sys.executable, f"{src}/train.py"] + args, cwd=src)
    while p.poll() is None:
        beat(f"running\t{line}")
        time.sleep(60)
    return p.returncode


# A failed run resumes from checkpoints/<name>_last.pt, so it is retried: 3
# times two minutes apart, then once every 30 minutes, so a night-long share
# drop does not end the queue (D25, D88).
failed, last_try, waiting = {}, {}, False


def ready(l):
    k = failed.get(l, 0)
    return k < 3 or time.time() - last_try.get(l, 0) > 1800


while True:
    try:
        done = set(lines(own_done))
        todo = [l for l in lines(queue) if l not in done and ready(l)]
        done_file = own_done
        if not todo:
            sdone = set(lines(shared_done))
            pool = [l for l in lines(shared) if l not in sdone and ready(l)]
            todo = next(([l] for l in pool if claim(l)), [])
            done_file = shared_done
    except OSError as e:                     # the share dropped: wait for it
        print(f"!! share not reachable ({e}); retrying in 60 s", flush=True)
        beat("share down")
        time.sleep(60)
        continue
    if not todo:
        if not waiting:
            print("queue empty, waiting for new runs (Ctrl+C to stop)", flush=True)
            waiting = True
        beat("idle")
        time.sleep(60)
        continue
    waiting = False
    line = todo[0]
    print(f"== {line}", flush=True)
    rc = run(line)
    if rc != 0:
        failed[line] = failed.get(line, 0) + 1
        last_try[line] = time.time()
        print(f"!! failed ({failed[line]}): {line}", flush=True)
        beat(f"failed {failed[line]}\t{line}")
        time.sleep(120)
        continue
    for _ in range(10):                      # record it even through a drop
        try:
            with open(done_file, "a", encoding="utf-8") as f:
                f.write(line + "\n")
            break
        except OSError:
            time.sleep(60)
