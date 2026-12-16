"""The Newton adapter writes contacts Newton reads with the right sign and frames."""
import numpy as np
import pytest
import warp as wp

newton = pytest.importorskip("newton")
trimesh = pytest.importorskip("trimesh")

from sdfcd.newton_adapter import (  # noqa: E402
    EqualDistanceContacts, MeshPairReference, contact_min_separation, mesh_grid,
)


def _box_mesh(h):
    m = trimesh.creation.box(extents=(2 * h, 2 * h, 2 * h))
    return newton.Mesh(np.asarray(m.vertices, np.float32), np.asarray(m.faces, np.int32).reshape(-1))


def _two_boxes(dz, tilt=0.0):
    b = newton.ModelBuilder()
    mesh = _box_mesh(0.05)
    q = wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), tilt)
    b0 = b.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()))
    s0 = b.add_shape_mesh(b0, mesh=mesh)
    b1 = b.add_body(xform=wp.transform(wp.vec3(0.01, 0.0, 0.1 + dz), q))
    s1 = b.add_shape_mesh(b1, mesh=mesh)
    model = b.finalize(device="cpu")
    return model, np.array([[s1, s0]], np.int32)


def test_mesh_grid_matches_box_sdf():
    m = trimesh.creation.box(extents=(0.1, 0.1, 0.1))
    g = mesh_grid(m.vertices, m.faces, 0.005, 0.02, device="cpu")
    p = np.array([[0.0, 0.0, 0.0], [0.07, 0.0, 0.0], [0.0, 0.0, -0.06]])
    np.testing.assert_allclose(g.sample(p), [-0.05, 0.02, 0.01], atol=1e-3)


@pytest.mark.parametrize("reduce", ["early", "late", False])
@pytest.mark.parametrize("dz", [-0.002, 0.0005])
def test_contacts_reach_newton_with_right_separation(dz, reduce):
    model, pairs = _two_boxes(dz)
    state = model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state)
    contacts = newton.Contacts(1000, 0, device="cpu")
    contacts.rigid_contact_count.zero_()
    eq = EqualDistanceContacts(model, pairs, cell=0.002, eps=0.001, method="hierarchical", slots=16, reduce=reduce)
    eq.collide(state, contacts)
    sep, cnt = contact_min_separation(model, state, contacts, pairs)
    assert cnt[0] > 0
    assert abs(sep[0] - dz) < 0.001
    # normal points from shape 0 (top box) to shape 1 (bottom box): down
    n = int(contacts.rigid_contact_count.numpy()[0])
    assert np.median(contacts.rigid_contact_normal.numpy()[:n, 2]) < -0.9
    exact = MeshPairReference(model, pairs, spacing=0.004).min_distance(state)
    assert abs(exact[0] - dz) < 2e-4


@pytest.mark.parametrize("static_first", [True, False])
@pytest.mark.parametrize("dz", [-0.002, 0.0005])
def test_static_shape_pairs(dz, static_first):
    """A box resting on a static (body -1) box, placed off the origin and rotated."""
    b = newton.ModelBuilder()
    mesh = _box_mesh(0.05)
    q = wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), 0.3)
    s_static = b.add_shape_mesh(-1, mesh=mesh, xform=wp.transform(wp.vec3(0.2, -0.1, 0.0), q))
    b1 = b.add_body(xform=wp.transform(wp.vec3(0.21, -0.1, 0.1 + dz), wp.quat_identity()))
    s1 = b.add_shape_mesh(b1, mesh=mesh)
    model = b.finalize(device="cpu")
    pairs = np.array([[s_static, s1]] if static_first else [[s1, s_static]], np.int32)
    state = model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state)
    contacts = newton.Contacts(1000, 0, device="cpu")
    contacts.rigid_contact_count.zero_()
    eq = EqualDistanceContacts(model, pairs, cell=0.002, eps=0.001, slots=16)
    eq.collide(state, contacts)
    sep, cnt = contact_min_separation(model, state, contacts, pairs)
    assert cnt[0] > 0
    assert abs(sep[0] - dz) < 0.001
    exact = MeshPairReference(model, pairs, spacing=0.004).min_distance(state)
    assert abs(exact[0] - dz) < 2e-4


@pytest.mark.parametrize("dz", [-0.002, 0.0005])
def test_primitives_and_two_shapes_per_body(dz):
    """A box primitive and a capsule on one body, both resting on static mesh boxes."""
    b = newton.ModelBuilder()
    mesh = _box_mesh(0.05)
    s_floor = b.add_shape_mesh(-1, mesh=mesh, xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()))
    s_floor2 = b.add_shape_mesh(-1, mesh=mesh, xform=wp.transform(wp.vec3(0.3, 0.0, 0.0), wp.quat_identity()))
    body = b.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.07 + dz), wp.quat_identity()))
    s_box = b.add_shape_box(body, hx=0.02, hy=0.02, hz=0.02)
    # Capsule along z (radius 0.01, half height 0.02): its bottom is 0.03 below its centre.
    s_cap = b.add_shape_capsule(body, radius=0.01, half_height=0.02,
                                xform=wp.transform(wp.vec3(0.3, 0.0, 0.01), wp.quat_identity()))
    model = b.finalize(device="cpu")
    pairs = np.array([[s_box, s_floor], [s_cap, s_floor2]], np.int32)
    state = model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state)
    contacts = newton.Contacts(1000, 0, device="cpu")
    contacts.rigid_contact_count.zero_()
    eq = EqualDistanceContacts(model, pairs, cell=0.002, eps=0.001, slots=16)
    eq.collide(state, contacts)
    sep, cnt = contact_min_separation(model, state, contacts, pairs)
    assert (cnt > 0).all()
    assert np.all(np.abs(sep - dz) < 0.001)
    exact = MeshPairReference(model, pairs, spacing=0.004).min_distance(state)
    assert np.all(np.abs(exact - dz) < 5e-4)


@pytest.mark.parametrize("dz", [-0.001, 0.0003])
def test_patch_selection_keeps_outline_and_depth(dz):
    """Selection keeps the deepest contact and the face's extent with far fewer contacts."""
    model, pairs = _two_boxes(dz)
    state = model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state)
    out = {}
    for sel in (0, 6, "newton"):
        contacts = newton.Contacts(4000, 0, device="cpu")
        contacts.rigid_contact_count.zero_()
        eq = EqualDistanceContacts(model, pairs, cell=0.002, eps=0.001, slots=128, select=sel)
        eq.collide(state, contacts)
        n = int(contacts.rigid_contact_count.numpy()[0])
        sep, cnt = contact_min_separation(model, state, contacts, pairs)
        bq = state.body_q.numpy()
        p0 = contacts.rigid_contact_point0.numpy()[:n]
        w = np.array([_quat_rotate(bq[1][3:], p) + bq[1][:3] for p in p0])  # shape 0 is on body 1
        out[sel] = (n, sep[0], w)
    n_all, sep_all, w_all = out[0]
    n_sel, sep_sel, w_sel = out[6]
    assert n_sel <= 12 < n_all
    assert abs(sep_sel - sep_all) < 1e-6
    # The kept contacts span (nearly) the same footprint as all contacts.
    for ax in (0, 1):
        span_all = np.ptp(w_all[:, ax])
        assert np.ptp(w_sel[:, ax]) > 0.8 * span_all
    n_nw, sep_nw, w_nw = out["newton"]
    assert n_nw < n_all and abs(sep_nw - sep_all) < 1e-6
    for ax in (0, 1):
        assert np.ptp(w_nw[:, ax]) > 0.8 * np.ptp(w_all[:, ax])
    print("contacts all/ours/newton-rule:", n_all, n_sel, n_nw)


def _quat_rotate(q, v):
    x, y, z, w = q
    u = np.array([x, y, z])
    return v + 2.0 * np.cross(u, np.cross(u, v) + w * v)


def test_hydro_stiffness_gives_patch_force():
    """Sum of stiffness * depth over our kept contacts ~ kh_eff * overlap area * depth."""
    dz = -0.001
    model, pairs = _two_boxes(dz)
    kh = 1.0e10
    model.shape_material_kh = wp.array(np.full(model.shape_count, kh, np.float32), dtype=float, device="cpu")
    state = model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state)
    contacts = newton.Contacts(8000, 0, device="cpu", per_contact_shape_properties=True)
    contacts.clear()
    eq = EqualDistanceContacts(model, pairs, cell=0.002, eps=0.001, reduce=False, select="newton",
                               stiffness="hydro")
    eq.collide(state, contacts)
    n = int(contacts.rigid_contact_count.numpy()[0])
    k = contacts.rigid_contact_stiffness.numpy()[:n]
    r = eq.selector.results()
    g = r["gap"][:n]
    pen = g < 0
    force = float(np.sum(k[pen] * -g[pen]))
    expected = 0.5 * kh * (0.09 * 0.10) * -dz  # top box offset 10 mm in x
    assert 0.7 * expected < force < 1.3 * expected, (force, expected)
    assert np.all(k[~pen] > 0)


@pytest.mark.parametrize("dz", [-0.001, 0.005])
def test_fine_eps_keeps_contact_and_cuts_candidates(dz):
    """Testing far sub-blocks as single 2h cells keeps the touching contacts exact."""
    model, pairs = _two_boxes(dz)
    state = model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state)
    out = {}
    for fe in (None, 0.0005):
        contacts = newton.Contacts(8000, 0, device="cpu")
        contacts.rigid_contact_count.zero_()
        eq = EqualDistanceContacts(model, pairs, cell=0.001, eps=0.008, reduce=False, fine_eps=fe)
        eq.collide(state, contacts)
        sep, _ = contact_min_separation(model, state, contacts, pairs)
        out[fe] = (int(eq.detector.out.cand_count.numpy()[0]), sep[0])
    assert abs(out[0.0005][1] - out[None][1]) < 2e-5
    if dz > 0:
        assert out[0.0005][0] < 0.5 * out[None][0]
    print("candidates full/fine_eps:", out[None][0], out[0.0005][0])


@pytest.mark.parametrize("dz", [-0.001, 0.0004, 0.005])
def test_fine_scale_2_keeps_contact_and_cuts_candidates(dz):
    """Testing every sub-block as one 2h cell: refinement recovers the gap with fewer candidates."""
    model, pairs = _two_boxes(dz, tilt=0.05)
    state = model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state)
    out = {}
    for fs in (1, 2):
        contacts = newton.Contacts(20000, 0, device="cpu")  # 1h makes ~11k contacts
        contacts.rigid_contact_count.zero_()
        eq = EqualDistanceContacts(model, pairs, cell=0.001, eps=0.008, reduce=False, fine_scale=fs)
        eq.collide(state, contacts)
        sep, _ = contact_min_separation(model, state, contacts, pairs)
        out[fs] = (int(eq.detector.out.cand_count.numpy()[0]), sep[0])
    print("candidates 1h/2h:", out[1][0], out[2][0], "min sep:", out[1][1], out[2][1])
    assert abs(out[2][1] - out[1][1]) < 5e-5
    assert out[2][0] < 0.5 * out[1][0]


@pytest.mark.parametrize("dz", [-0.001, 0.0004])
def test_late_refine_matches_full_finish(dz):
    """Selecting raw candidates and finishing only the kept ones gives the same contact."""
    model, pairs = _two_boxes(dz, tilt=0.05)
    kh = 1.0e10
    model.shape_material_kh = wp.array(np.full(model.shape_count, kh, np.float32), dtype=float, device="cpu")
    state = model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state)
    out = {}
    for late in (False, True, "overlap"):
        contacts = newton.Contacts(8000, 0, device="cpu", per_contact_shape_properties=True)
        contacts.clear()
        eq = EqualDistanceContacts(model, pairs, cell=0.002, eps=0.001, reduce=False, select="newton",
                                   stiffness="hydro", late_refine=late)
        eq.collide(state, contacts)
        n = int(contacts.rigid_contact_count.numpy()[0])
        sep, _ = contact_min_separation(model, state, contacts, pairs)
        g = eq.selector.results()["gap"][:n]
        k = contacts.rigid_contact_stiffness.numpy()[:n]
        out[late] = (n, sep[0], float(np.sum(k[g < 0] * -g[g < 0])))
    print("full / late / overlap:", out[False], out[True], out["overlap"])
    assert abs(out[True][1] - out[False][1]) < 1e-4
    assert abs(out[True][0] - out[False][0]) <= max(3, 0.2 * out[False][0])
    assert abs(out["overlap"][1] - out[False][1]) < 1e-4
    if dz < 0:
        assert 0.8 * out[False][2] < out[True][2] < 1.25 * out[False][2]
        assert 0.75 * out[False][2] < out["overlap"][2] < 1.25 * out[False][2]
