"""Fused Triton Schur-complement reduction and back-substitution kernels.

Replaces the per-bucket ``Vb / db`` allocation + full-square ``torch.bmm`` +
separate gradient and back-substitution ``bmm`` passes of
:mod:`epo.lm_helpers.solve` with two flat-scheduled kernels across all buckets:

1. :func:`schur_reduce_triton`: computes upper-triangle tiles of the symmetric
   weighted Gram matrix ``W_b W_b^T`` where ``W_b = V_b H_ll^{-1/2}``
   (mirroring off-diagonal tiles), ``V_b H_ll^-1 g_l`` (on diagonal tiles),
   and optionally ``dl_own = -H_ll^-1 g_l`` (on tile ``(0, 0)``) in a single
   pass over ``V`` without materialising ``V_b / db``. Scaling symmetrically
   by ``H_ll^{-1/2}`` keeps the raw Gram matrix bitwise symmetric (and PSD up
   to floating-point accumulation error) while halving register pressure under
   ``tf32x3`` tensor-core emulation on SM80+ GPUs (full FP32 accuracy under
   ``high``/``medium`` matmul precision; ``ieee`` on pre-Ampere GPUs or under
   ``highest``).
2. :func:`schur_back_triton`: computes ``dl = -H_ll^-1 (g_l + v_scale V^T dc)``
   directly in one pass over ``V``.

Note on CUDA graph capture: :func:`_build_schur_plan` converts bucket indices on
the host on first call and caches the resulting device tensors in
``land["plans"]``. Callers capturing :func:`solve_schur_try` in a CUDA graph
must run one eager solve first (as :meth:`EPOLM._solve` does) so the cached
tile and scatter plans already exist before capture begins.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _schur_reduce_kernel(  # noqa: PLR0913
    V_ptr, denom_ptr, gl_ptr, live_ptr,
    t_img_ptr, t_voff_ptr, t_soff_ptr, t_goff_ptr,
    t_di_ptr, t_db_ptr, t_m0_ptr, t_n0_ptr,
    S_ptr, g_ptr, own_ptr, P,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    HAS_LIVE: tl.constexpr, SPLIT: tl.constexpr,
    PRECISION: tl.constexpr,
):  # fmt: skip
    """Upper-triangle symmetric weighted Gram + diagonal gradient + optional ``dl_own``."""
    tid = tl.program_id(0)
    img = tl.load(t_img_ptr + tid).to(tl.int64)
    voff = tl.load(t_voff_ptr + tid).to(tl.int64)
    soff = tl.load(t_soff_ptr + tid).to(tl.int64)
    goff = tl.load(t_goff_ptr + tid).to(tl.int64)
    Di = tl.load(t_di_ptr + tid)
    Db = tl.load(t_db_ptr + tid).to(tl.int64)
    m0 = tl.load(t_m0_ptr + tid)
    n0 = tl.load(t_n0_ptr + tid)
    is_diag = m0 == n0
    write_own = SPLIT and is_diag and (m0 == 0)

    live_i = tl.load(live_ptr + img) if HAS_LIVE else P
    live_i = tl.maximum(tl.minimum(live_i, P), 0)

    rm = m0 + tl.arange(0, BM)
    rn = n0 + tl.arange(0, BN)
    mm = rm < Di
    mn = rn < Di
    v_row_m = (voff + rm.to(tl.int64)) * P
    v_row_n = (voff + rn.to(tl.int64)) * P
    img_base = img * P

    acc = tl.zeros([BM, BN], dtype=tl.float32)
    gacc = tl.zeros([BM], dtype=tl.float32)

    for k0 in range(0, live_i, BK):
        rk = k0 + tl.arange(0, BK)
        mk = rk < live_i
        db = tl.load(denom_ptr + img_base + rk, mask=mk, other=1.0)
        # Distinguish exact zero from invalid (NaN / negative) denominators so
        # NaNs propagate instead of silently zeroing the Schur correction.
        inv_s = tl.where(
            mk, tl.where(db == 0.0, 0.0, tl.div_rn(1.0, tl.sqrt_rn(db))), 0.0
        )
        a = tl.load(
            V_ptr + v_row_m[:, None] + rk[None, :],
            mask=mm[:, None] & mk[None, :],
            other=0.0,
        )
        aw = a * inv_s[None, :]
        if is_diag:
            acc = tl.dot(aw, tl.trans(aw), acc, input_precision=PRECISION)
            gl = tl.load(gl_ptr + img_base + rk, mask=mk, other=0.0)
            gd = tl.where(mk, tl.where(db == 0.0, 0.0, tl.div_rn(gl, db)), 0.0)
            gacc += tl.sum(a * gd[None, :], axis=1)
            if write_own:
                tl.store(own_ptr + img_base + rk, -gd, mask=mk)
        else:
            b = tl.load(
                V_ptr + v_row_n[:, None] + rk[None, :],
                mask=mn[:, None] & mk[None, :],
                other=0.0,
            )
            bw = b * inv_s[None, :]
            acc = tl.dot(aw, tl.trans(bw), acc, input_precision=PRECISION)

    if is_diag:
        # tf32x3 evaluates (A_hi@A_lo^T) and (A_lo@A_hi^T) in fixed order,
        # leaving ~1-ULP asymmetry on diagonal tiles; symmetrise once on store.
        acc = 0.5 * (acc + tl.trans(acc))
    out_mn = soff + rm.to(tl.int64)[:, None] * Db + rn.to(tl.int64)[None, :]
    tl.store(S_ptr + out_mn, acc, mask=mm[:, None] & mn[None, :])
    if is_diag:
        tl.store(g_ptr + goff + rm.to(tl.int64), gacc, mask=mm)
    else:
        out_nm = soff + rn.to(tl.int64)[:, None] * Db + rm.to(tl.int64)[None, :]
        tl.store(S_ptr + out_nm, tl.trans(acc), mask=mn[:, None] & mm[None, :])


@triton.jit
def _schur_back_kernel(  # noqa: PLR0913
    V_ptr, gidx_ptr, dc_ptr, denom_ptr, gl_ptr, live_ptr,
    b_img_ptr, b_voff_ptr, b_di_ptr,
    out_ptr, P, n_c, vs,
    BP: tl.constexpr, BD: tl.constexpr, HAS_LIVE: tl.constexpr,
):  # fmt: skip
    """Per-image fused ``dl = -(gl + vs * V^T dc) / db``."""
    img_slot = tl.program_id(1)
    img = tl.load(b_img_ptr + img_slot).to(tl.int64)
    live_i = tl.load(live_ptr + img) if HAS_LIVE else P
    live_i = tl.maximum(tl.minimum(live_i, P), 0)
    p0 = tl.program_id(0) * BP
    if p0 >= live_i:
        return
    p = p0 + tl.arange(0, BP)
    mp = p < live_i
    voff = tl.load(b_voff_ptr + img_slot).to(tl.int64)
    Di = tl.load(b_di_ptr + img_slot)

    acc = tl.zeros([BP], dtype=tl.float32)
    for d0 in range(0, Di, BD):
        d = d0 + tl.arange(0, BD)
        md = d < Di
        row = voff + d.to(tl.int64)
        gi = tl.load(gidx_ptr + row, mask=md, other=n_c)
        ok = md & (gi < n_c)
        dc = tl.load(dc_ptr + gi, mask=ok, other=0.0)
        v = tl.load(
            V_ptr + row[:, None] * P + p[None, :],
            mask=ok[:, None] & mp[None, :],
            other=0.0,
        )
        acc += tl.sum(v * dc[:, None], axis=0)

    img_base = img * P
    gl = tl.load(gl_ptr + img_base + p, mask=mp, other=0.0)
    db = tl.load(denom_ptr + img_base + p, mask=mp, other=1.0)
    dl = tl.where(mp, tl.where(db == 0.0, 0.0, -tl.div_rn(gl + acc * vs, db)), 0.0)
    tl.store(out_ptr + img_base + p, dl, mask=mp)


def _build_schur_plan(land, bm):
    """Cached flat GPU tile schedule (reduce) and image table (back-sub)."""
    plans = land["plans"]
    key = ("schur_triton_plan", bm)
    plan = plans.get(key)
    if plan is not None:
        return plan
    dev = land["V"].device
    D_list = land.get("D")
    t_img, t_voff, t_soff, t_goff = [], [], [], []
    t_di, t_db, t_m0, t_n0 = [], [], [], []
    b_img, b_voff, b_di = [], [], []
    sbase = gbase = 0
    for idx, Db, off in land["buckets"]:
        imgs = idx.tolist()
        for pos, img in enumerate(imgs):
            voff = off + pos * Db
            soff = sbase + pos * Db * Db
            goff = gbase + pos * Db
            Di = int(D_list[img]) if D_list is not None else Db
            if Di <= 0:
                continue
            b_img.append(img)
            b_voff.append(voff)
            b_di.append(Di)
            n_t = (Di + bm - 1) // bm
            for tm in range(n_t):
                m0 = tm * bm
                for tn in range(tm, n_t):
                    t_img.append(img)
                    t_voff.append(voff)
                    t_soff.append(soff)
                    t_goff.append(goff)
                    t_di.append(Di)
                    t_db.append(Db)
                    t_m0.append(m0)
                    t_n0.append(tn * bm)
        nb = len(imgs)
        sbase += nb * Db * Db
        gbase += nb * Db

    def _i32(xs):
        return torch.tensor(xs, device=dev, dtype=torch.int32)

    def _i64(xs):
        return torch.tensor(xs, device=dev, dtype=torch.int64)

    plan = {
        "n_tiles": len(t_img),
        "n_imgs": len(b_img),
        "s_total": sbase,
        "g_total": gbase,
        "t_img": _i32(t_img),
        "t_voff": _i64(t_voff),
        "t_soff": _i64(t_soff),
        "t_goff": _i64(t_goff),
        "t_di": _i32(t_di),
        "t_db": _i32(t_db),
        "t_m0": _i32(t_m0),
        "t_n0": _i32(t_n0),
        "b_img": _i32(b_img),
        "b_voff": _i64(b_voff),
        "b_di": _i32(b_di),
    }
    plans[key] = plan
    return plan


def schur_reduce_triton(land, denom, split=False, bm=64):
    """Compute flattened ``(S_all, g_all, dl_own)`` across all buckets in one launch."""
    V = land["V"]
    gl = land["g"]
    dev = V.device
    P = V.shape[1]
    plan = _build_schur_plan(land, bm)
    S_all = torch.zeros(plan["s_total"], device=dev, dtype=V.dtype)
    g_all = torch.zeros(plan["g_total"], device=dev, dtype=V.dtype)
    dl_own = torch.zeros_like(denom) if split else None
    if plan["n_tiles"] == 0 or P == 0:
        return S_all, g_all, dl_own
    live = land.get("live")
    has_live = live is not None
    major = torch.cuda.get_device_capability(dev)[0]
    try:
        highest = torch.get_float32_matmul_precision() == "highest"
    except RuntimeError:
        highest = not torch.backends.cuda.matmul.allow_tf32
    prec = "ieee" if major < 8 or highest else "tf32x3"
    with torch.cuda.device(dev):
        _schur_reduce_kernel[(plan["n_tiles"],)](
            V, denom, gl, live if has_live else plan["t_img"],
            plan["t_img"], plan["t_voff"], plan["t_soff"], plan["t_goff"],
            plan["t_di"], plan["t_db"], plan["t_m0"], plan["t_n0"],
            S_all, g_all, dl_own if split else denom, P,
            BM=bm, BN=bm, BK=32, HAS_LIVE=has_live, SPLIT=split,
            PRECISION=prec, num_warps=4, num_stages=2,
        )  # fmt: skip
    return S_all, g_all, dl_own


def schur_back_triton(delta_c, land, denom, bp=256, bd=32, bm=64):
    """Compute ``delta_l`` across all buckets in one launch."""
    V = land["V"]
    gl = land["g"]
    P = V.shape[1]
    plan = _build_schur_plan(land, bm)
    delta_l = torch.zeros_like(denom)
    if plan["n_imgs"] == 0 or P == 0:
        return delta_l
    dc = delta_c.to(V.dtype).contiguous()
    live = land.get("live")
    has_live = live is not None
    with torch.cuda.device(V.device):
        _schur_back_kernel[(triton.cdiv(P, bp), plan["n_imgs"])](
            V, land["gidx"], dc, denom, gl, live if has_live else plan["b_img"],
            plan["b_img"], plan["b_voff"], plan["b_di"],
            delta_l, P, land["n_c"], float(land["v_scale"]),
            BP=bp, BD=bd, HAS_LIVE=has_live, num_warps=4, num_stages=2,
        )  # fmt: skip
    return delta_l
