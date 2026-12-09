"""Coordination of the 16 CPU jobs and already submitted GPU preparation jobs."""
import hashlib
import json
from pathlib import Path
import time


def index_digest(root):
    return hashlib.sha256((root/'waymo_val_index.json').read_bytes()).hexdigest()


def wait_for_shards(root, phases, num_shards, poll_seconds=10):
    state = root/'.cpu_shards16'
    if not state.is_dir() or 'clips' not in phases or num_shards != 1:
        return phases
    digest = index_digest(root)
    print('[CPU] Waiting for 16 CPU shards and final validation', flush=True)
    while True:
        done = state/'complete.json'
        if done.is_file():
            receipt = json.loads(done.read_text())
            if receipt['index_sha256'] != digest:
                raise ValueError('CPU completion belongs to a different index')
            if not (root/'.waymo_clips_done').is_file():
                raise ValueError('CPU completion exists without clip gate')
            print('[CPU] All 16 shards validated; continuing GPU preparation', flush=True)
            return [p for p in phases if p != 'clips']
        time.sleep(poll_seconds)
