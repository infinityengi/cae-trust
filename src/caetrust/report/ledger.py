"""Solver-hours cost ledger."""

from __future__ import annotations


def hours_saved(
    n_total: int,
    n_deferred: int,
    c_solver_h: float,
    c_surr_h: float,
    train_h: float = 0.0,
    studies: int = 1,
) -> float:
    """Solver hours saved versus running the solver on every design.

    Baseline n_total*c_solver_h, minus deferred solves, surrogate inference on all designs and
    training cost amortised over `studies`.
    """
    baseline = n_total * c_solver_h
    spent = n_deferred * c_solver_h + n_total * c_surr_h
    return float(baseline - spent - train_h / studies)
