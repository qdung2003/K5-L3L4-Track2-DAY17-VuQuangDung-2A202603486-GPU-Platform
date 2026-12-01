"""Section 2 · autoscaling policies.  YOU EDIT THIS FILE (policy_queue).

A policy is called every DECIDE_EVERY seconds with an observation and a dict it may use
as memory. It returns the number of workers it wants (the controller clamps to [MIN, MAX]).

    Obs fields:
      t            seconds since start
      waiting      tasks in the queue, not started
      running      tasks being served right now
      ready        workers that finished cold start and take work
      starting     workers still in cold start (they cost money, serve nothing)
      cpu          mean CPU utilisation of ready workers, 0..1
      cold_s       cold start of one worker, seconds (from your Section 1 result)
      capacity     tasks/s one ready worker can serve
"""
from __future__ import annotations

import math
from dataclasses import dataclass

MIN_WORKERS, MAX_WORKERS = 1, 16
DECIDE_EVERY = 5


@dataclass
class Obs:
    t: float
    waiting: int
    running: int
    ready: int
    starting: int
    cpu: float
    cold_s: float
    capacity: float


def policy_cpu(obs: Obs, mem: dict) -> int:
    """Baseline, shaped like the Kubernetes HPA: desired = ceil(current * metric / target),
    tolerance 10 %, scale-down only after the recommendation has stayed lower for 30 s."""
    target, tol, window = 0.60, 0.10, 30
    current = obs.ready + obs.starting
    ratio = obs.cpu / target
    desired = current if abs(ratio - 1) <= tol else math.ceil(current * ratio)
    hist = mem.setdefault("recs", [])
    hist.append((obs.t, desired))
    mem["recs"] = hist = [(t, d) for t, d in hist if obs.t - t <= window]
    if desired < current:
        desired = max(d for _, d in hist)
    return desired


QUEUE_HEADROOM = 1.2     # run at ~83 % of capacity so Poisson noise does not grow a queue
QUEUE_DRAIN_S = 3.0      # extra workers to clear the current backlog in about this many seconds
QUEUE_TREND_K = 1.5      # how far to trust the recent arrival trend over one cold start
QUEUE_DOWN_WIN_S = 5     # scale down only to the highest recommendation of the last 5 s


def policy_queue(obs: Obs, mem: dict) -> int:
    """Scale on the work that is arriving and waiting, not on CPU.

    IO-bound workers sit at ~15 % CPU even when the queue explodes, so CPU never crosses the
    HPA target. Instead:

      1. arrival rate  lam ≈ served last second + growth of the queue per second.
         (`running` in the simulator = tasks served this second.)
      2. a worker asked for now is useful only after cold_s seconds, so size for the rate
         expected then: lam + K · (rising slope) · cold_s. Never extrapolate a falling slope.
      3. workers = lam_future · headroom / capacity  +  backlog / (capacity · drain_s).
      4. desired counts ready + starting together (the controller compares it with both), so
         workers still in cold start are counted once, not ignored and not double-counted.
      5. scale-down hysteresis: when the recommendation drops, keep the max of the last
         QUEUE_DOWN_WIN_S seconds, so one quiet interval does not throw away workers that just
         paid a cold start.
    """
    cap = obs.capacity
    dt = (obs.t - mem["t"]) if "t" in mem else DECIDE_EVERY
    dt = dt or DECIDE_EVERY
    prev_waiting = mem.get("waiting", obs.waiting)
    lam = max(0.0, obs.running + (obs.waiting - prev_waiting) / dt)
    slope = (lam - mem.get("lam", lam)) / dt
    mem.update(t=obs.t, waiting=obs.waiting, lam=lam)

    lam_when_ready = lam + QUEUE_TREND_K * max(0.0, slope) * obs.cold_s
    need = lam_when_ready * QUEUE_HEADROOM / cap + obs.waiting / (cap * QUEUE_DRAIN_S)
    desired = max(MIN_WORKERS, math.ceil(need))

    current = obs.ready + obs.starting
    recs = [(t, d) for t, d in mem.get("recs", []) if obs.t - t <= QUEUE_DOWN_WIN_S]
    recs.append((obs.t, desired))
    mem["recs"] = recs
    if desired < current:
        desired = max(d for _, d in recs)
    return desired


POLICIES = {"cpu": policy_cpu, "queue": policy_queue}
