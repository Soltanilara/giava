"""Waiting on worker processes without ever hanging on a dead one.

generate.py, render_dataset.py and eval_policy.py fan out over spawned
processes that report through a queue.  A worker that is killed or
segfaults sends nothing, and a plain q.get() then waits forever -- which is
what happened on 2026-11-02 when four generate.py workers died at start-up.
"""

from __future__ import annotations


def get_or_dead(q, procs, exited: set, tag: str, poll_s: float = 10.0):
    """Next queue message, or None after noticing a worker that died without
    saying so (killed, segfault); that worker's id is then added to
    `exited`.  `procs` is a list (id = position) or a dict {id: Process};
    the caller adds an id to `exited` itself when that worker's final
    message arrives."""
    import queue
    while True:
        try:
            return q.get(timeout=poll_s)
        except queue.Empty:
            for i, p in (procs.items() if isinstance(procs, dict) else enumerate(procs)):
                if i not in exited and p.exitcode is not None:
                    try:                                 # its last words may still be queued
                        return q.get(timeout=1.0)
                    except queue.Empty:
                        pass
                    exited.add(i)
                    print(f"[{tag}] worker {i} died (exit code {p.exitcode}) without reporting", flush=True)
                    return None
