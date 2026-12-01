"""Section 2 · ways to run N tasks.  YOU EDIT THIS FILE.

Every runner takes the same arguments and returns the list of results in task order:
    run_xxx(fn, tasks, n) -> list
where `tasks` is a list of tuples of ints and `fn(*task)` does one unit of work.

Status:
    run_sequential   given
    run_threads      given
    run_processes    fixed: works under spawn on every OS
    run_async        done (IO work only: use the async variant of W3)
"""
from __future__ import annotations

import asyncio
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor


def _star(job):
    """Unpack (fn, task) and call fn(*task).

    Lives at module level so a spawned child can find it by import: pickle sends functions
    by reference (module + qualified name), never by code. The old `lambda t: fn(*t)` has no
    importable name, so it could not be pickled and the pool failed before running anything.
    `fn` itself must also be module-level (W1/W2/W3 in workloads.py are).
    """
    fn, task = job
    return fn(*task)


def run_sequential(fn, tasks, n=1):
    return [fn(*t) for t in tasks]


def run_threads(fn, tasks, n):
    with ThreadPoolExecutor(max_workers=n) as ex:
        return list(ex.map(lambda t: fn(*t), tasks))


def run_processes(fn, tasks, n):
    # Same start method on Linux, macOS and Windows, so the lab measures the same thing everywhere.
    with ProcessPoolExecutor(max_workers=n, mp_context=mp.get_context("spawn")) as ex:
        # Executor.map keeps results in task order, whatever order the workers finish in.
        return list(ex.map(_star, [(fn, t) for t in tasks]))


async def run_async(afn, tasks, n):
    """Run `afn(*task)` coroutines with at most n in flight. Return results in task order."""
    sem = asyncio.Semaphore(n)          # caps concurrent requests, like a connection pool of size n

    async def one(task):
        async with sem:
            return await afn(*task)

    # gather returns results in the order the coroutines were passed in, not completion order.
    return list(await asyncio.gather(*(one(t) for t in tasks)))


RUNNERS = {"sequential": run_sequential, "threads": run_threads, "processes": run_processes}
