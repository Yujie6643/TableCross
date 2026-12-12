"""Wait for idle physical GPUs; GPU 7 is opt-in via GPU_ALLOW_7=1."""
import os
import csv
import io
import subprocess
import time


def query_gpus():
    def query(option):
        return subprocess.run(['nvidia-smi', option, '--format=csv,noheader,nounits'],
                              check=True, capture_output=True, text=True, timeout=20).stdout
    rows = csv.reader(io.StringIO(query('--query-gpu=index,uuid,memory.used,utilization.gpu')))
    gpus = []
    for row in rows:
        index, uuid, memory, utilization = [value.strip() for value in row]
        # Unknown metrics are unavailable, never assumed idle.
        try:
            gpus.append((int(index), uuid, float(memory), float(utilization)))
        except ValueError:
            continue
    active = {line.strip() for line in query('--query-compute-apps=gpu_uuid').splitlines() if line.strip()}
    return gpus, active


def wait_for_gpus(candidates=None, max_memory=1000, max_utilization=10, poll_seconds=30,
                  query=query_gpus, sleep=time.sleep, count=3):
    excluded = set() if os.environ.get('GPU_ALLOW_7', '0') == '1' else {7}
    policy = 'GPU 7 allowed' if not excluded else 'GPU 7 excluded'
    if not isinstance(count, int) or count < 1:
        raise ValueError('GPU count must be a positive integer')
    if max_memory < 0 or not 0 <= max_utilization <= 100 or poll_seconds <= 0:
        raise ValueError('Invalid GPU idle thresholds/poll interval')
    if candidates is not None:
        candidates = {int(value) for value in candidates.split(',')} - excluded
        if len(candidates) < count:
            raise ValueError(f'Need at least {count} candidate GPU indices under policy: {policy}')
    previous = set()
    while True:
        gpus, active = query()
        available = [g for g in gpus if g[0] not in excluded and (candidates is None or g[0] in candidates)]
        if len(available) < count:
            raise RuntimeError(f'Fewer than {count} eligible GPUs with readable metrics; check nvidia-smi/candidates')
        idle = {index for index, uuid, memory, utilization in available
                if uuid not in active and memory <= max_memory and utilization <= max_utilization}
        stable = sorted(idle & previous)
        if len(stable) >= count:
            selected = ','.join(map(str, stable[:count]))
            print(f'[GPU READY] physical GPUs={selected}; {policy}', flush=True)
            return selected
        print(f'[GPU WAIT] idle={sorted(idle)}; need {count} idle GPUs in two consecutive checks; '
              f'{policy}; retry in {poll_seconds}s', flush=True)
        previous = idle
        sleep(poll_seconds)


def main():
    import argparse
    import contextlib
    import sys
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--count', type=int, default=3)
    parser.add_argument('--candidates')
    parser.add_argument('--max-memory', type=float, default=1000)
    parser.add_argument('--max-utilization', type=float, default=10)
    parser.add_argument('--poll-seconds', type=float, default=30)
    args = parser.parse_args()
    # Keep shell command substitution machine-readable, but show wait progress live.
    with contextlib.redirect_stdout(sys.stderr):
        selected = wait_for_gpus(candidates=args.candidates, count=args.count,
                                max_memory=args.max_memory, max_utilization=args.max_utilization,
                                poll_seconds=args.poll_seconds)
    print(selected)


if __name__ == '__main__':
    main()
