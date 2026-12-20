"""Substep count and collision rate for any Newton example the benches wrap.

Every bench subclasses a Newton example. These helpers let each one run with
``--substeps S --collide-every K`` (S solver substeps per frame, a collision
pass every K substeps), the same way for every collision method, so a sweep
over solver settings compares like for like.
"""
from __future__ import annotations


def add_args(ap):
    ap.add_argument("--substeps", type=int, default=None,
                    help="solver substeps per frame for every variant (default: the example's own)")
    ap.add_argument("--collide-every", type=int, default=None,
                    help="a collision pass every K substeps (default: the example's own rate)")


def apply(ex, substeps, collide_every, attr="collide_every"):
    """Set the substep count (keeping the frame length) and the collision period on ``ex``.

    ``attr`` names the example's own period attribute when it has one (the Panda
    example uses ``collide_substeps``). Returns (substeps, collide period).
    """
    if substeps:
        ex.sim_substeps = int(substeps)
        ex.sim_dt = ex.frame_dt / ex.sim_substeps
    if collide_every:
        setattr(ex, attr, int(collide_every))
    elif not hasattr(ex, attr):
        setattr(ex, attr, ex.sim_substeps)
    return ex.sim_substeps, getattr(ex, attr)


def collides_per_frame(ex, attr="collide_every"):
    k = max(1, int(getattr(ex, attr, ex.sim_substeps)))
    return -(-int(ex.sim_substeps) // k)


def keep_state_buffer(ex, simulate):
    """Run ``simulate()`` and make ``ex.state_0`` the same buffer it was before.

    Examples swap state_0 and state_1 after every substep. With an odd substep
    count the newest state ends up in the other buffer, which breaks CUDA-graph
    replay (the graph reads the buffer it was captured with). Copying back costs
    one state copy per frame, only when the count is odd.
    """
    s0 = ex.state_0
    simulate()
    if ex.state_0 is not s0:
        s0.assign(ex.state_0)
        ex.state_1 = ex.state_0
        ex.state_0 = s0
