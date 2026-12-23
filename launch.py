"""Start N workers of run_protocol.py and keep them running until the queue is empty (restarts a crashed worker,
at most MAX_RESTARTS times). Cross-platform (Linux, macOS, Windows).

    python launch.py --pilot --workers 20          # short pilot, then prints the time estimate of the full run
    python launch.py --workers 20                  # the full protocol (see run_all.sh for an unattended start)
    python launch.py --suite epfy                  # the earlier EPF portfolio suite (see run_epfy.sh)
    python launch.py --suite epfyn                 # epfy with 6 and 24 items (see run_epfyn.sh)
    python launch.py --suite spx                   # the portfolio on S&P 500 data (see run_spx.sh)
    python launch.py --suite ff12                  # the portfolio on the Fama-French 12 industries (see run_ff12.sh)
    python launch.py --suite ff12v                 # the same data, weekly realized volatilities (see run_ff12v.sh)
    python launch.py --suite epfyk                 # epfy, clipping with a searched radius (see run_epfyk.sh)
    python launch.py --suite epfykw                # the same, radius searched over [0.001, 10] (see run_epfykw.sh)

When the workers are done, the results are packed into results/<run>_results.jsonl.gz (protocol/export.py): the
one file to copy back.

Every worker is single-threaded (OMP / MKL / NUMBA / torch threads = 1). CPU use is capped at MAX_CPUS = 16
cores: at most 16 workers, and on Linux the supervisor and its workers are pinned to 16 cores (CPU affinity), so
nothing can spill over to the other cores.
"""
import argparse
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
MAX_RESTARTS = 20
MAX_CPUS = 16          # hard cap on the CPU cores used: at most 16 single-threaded workers, pinned to 16 cores


def cap_cpus(n):
    """Pin this process (and so every worker it starts) to n CPU cores where the OS allows it (Linux); elsewhere the
    cap is the number of single-threaded workers."""
    if hasattr(os, "sched_setaffinity"):
        cpus = sorted(os.sched_getaffinity(0))[:n]
        os.sched_setaffinity(0, cpus)
        return cpus
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=min(MAX_CPUS, os.cpu_count() or 1),
                    help=f"number of single-threaded workers (at most {MAX_CPUS})")
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--suite", default="main", choices=("main", "epfy", "epfyw", "epfm", "epfyn", "spx", "ff12", "ff12v", "epfyk", "epfykw"))
    ap.add_argument("--root", default="")
    ap.add_argument("--db-dir", default="")
    ap.add_argument("--skip-checks", action="store_true")
    a = ap.parse_args()
    if a.workers > MAX_CPUS:
        print(f"--workers {a.workers} capped to {MAX_CPUS}", flush=True)
        a.workers = MAX_CPUS
    cpus = cap_cpus(a.workers)
    if cpus is not None:
        print(f"pinned to {len(cpus)} CPU cores: {cpus}", flush=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMBA_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", PYTHONWARNINGS="ignore")
    py = sys.executable
    name = "protocol" + ("" if a.suite == "main" else f"_{a.suite}") + ("_pilot" if a.pilot else "")
    root = a.root or os.path.join(HERE, "results", name)
    os.makedirs(os.path.join(root, "logs"), exist_ok=True)
    if not a.skip_checks:
        print("checks: protocol tests", flush=True)
        subprocess.run([py, "-m", "protocol.test_protocol"], cwd=HERE, env=env, check=True)
        if not a.pilot:
            subprocess.run([py, "-m", "protocol.freeze", "--check", "--suite", a.suite], cwd=HERE, env=env, check=True)
    args = ["--suite", a.suite, "--root", root] + (["--db-dir", a.db_dir] if a.db_dir else []) + (["--pilot"] if a.pilot else [])
    procs, restarts, outs = {}, {i: 0 for i in range(a.workers)}, {}

    def start(i):
        outs[i] = open(os.path.join(root, "logs", f"worker_{i}.out"), "a")
        procs[i] = subprocess.Popen([py, "run_protocol.py", "--worker", str(i)] + args, cwd=HERE, env=env,
                                    stdout=outs[i], stderr=subprocess.STDOUT)

    t0 = time.time()
    for i in range(a.workers):
        start(i)
    print(f"{a.workers} workers started, logs in {os.path.join(root, 'logs')}", flush=True)
    while procs:
        time.sleep(10)
        for i, p in list(procs.items()):
            rc = p.poll()
            if rc is None:
                continue
            outs[i].close()
            del procs[i]
            if rc != 0:
                restarts[i] += 1
                if restarts[i] <= MAX_RESTARTS:
                    print(f"worker {i} exited with code {rc}; restart {restarts[i]}/{MAX_RESTARTS}", flush=True)
                    time.sleep(5)
                    start(i)
                else:
                    print(f"worker {i} failed {MAX_RESTARTS} times; see logs/worker_{i}.out", flush=True)
    print(f"all workers finished in {(time.time() - t0) / 3600:.2f} h", flush=True)
    subprocess.run([py, "-m", "protocol.export", "--root", root, "--suite", a.suite], cwd=HERE, env=env)
    if a.pilot:
        subprocess.run([py, "-m", "protocol.estimate", "--root", root, "--workers", str(a.workers), "--suite", a.suite],
                       cwd=HERE, env=env)


if __name__ == "__main__":
    main()
