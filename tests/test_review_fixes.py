"""CPU-runnable regression tests for multi-GPU pinning, caches, guards, and defaults."""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]


def _launches_outside_device_ctx(path: Path) -> list[int]:
    """Return line numbers of Triton kernel launches not inside ``torch.cuda.device(...)``."""
    tree = ast.parse(path.read_text(), filename=str(path))
    bad: list[int] = []

    def _is_cuda_device_ctx(item: ast.withitem) -> bool:
        expr = item.context_expr
        if not isinstance(expr, ast.Call):
            return False
        fn = expr.func
        return (
            isinstance(fn, ast.Attribute)
            and fn.attr == "device"
            and isinstance(fn.value, ast.Attribute)
            and fn.value.attr == "cuda"
        )

    def _is_kernel_launch(node: ast.AST) -> bool:
        return (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Subscript)
            and isinstance(node.func.value, ast.Name)
            and (
                node.func.value.id.endswith("_kernel")
                or node.func.value.id
                in {
                    "_segmented_group_sum",
                    "_nearest_centroid",
                    "_centroid_tail_exact",
                    "_centroid_tail_compressed",
                    "_sorted_block_means",
                    "_block_lse",
                    "_sparse_attention",
                }
            )
        )

    def _walk(node: ast.AST, in_ctx: bool) -> None:
        if isinstance(node, ast.With):
            ctx_here = in_ctx or any(_is_cuda_device_ctx(it) for it in node.items)
            for stmt in node.body:
                _walk(stmt, ctx_here)
            return
        if _is_kernel_launch(node) and not in_ctx:
            bad.append(node.lineno)
        for child in ast.iter_child_nodes(node):
            _walk(child, in_ctx)

    _walk(tree, False)
    return bad


def test_new_triton_launchers_pin_cuda_device():
    """All branch Triton launcher modules execute inside ``with torch.cuda.device(...)``."""
    rel_paths = [
        "src/epo/triton_dev/wrapper/vggt_omega_fused.py",
        "src/epo/triton_dev/wrapper/vggt_omega_wrapper.py",
        "src/epo/triton_dev/sparse_attention.py",
        "src/epo/triton_dev/lm_helpers/solve.py",
        "src/epo/triton_dev/lm_helpers/dense_features.py",
        "src/epo/triton_dev/lm_helpers/system/common.py",
        "src/epo/triton_dev/lm_helpers/system/photo.py",
        "src/epo/triton_dev/lm_helpers/system/cost.py",
        "src/epo/triton_dev/lm_helpers/system/blocks.py",
    ]
    for rel in rel_paths:
        assert _launches_outside_device_ctx(ROOT / rel) == [], rel


def test_fallback_dot64_allowlist(monkeypatch):
    """Only verified consumer GPUs use FP64 ``tl.dot``; datacenter/future default False."""
    from epo.triton_dev.lm_helpers.system import blocks as tblocks

    for cc, expected in (
        ((7, 5), True),
        ((8, 0), False),
        ((8, 6), True),
        ((8, 9), True),
        ((9, 0), False),
        ((10, 0), False),
        ((10, 3), False),
        ((12, 0), True),
        ((13, 0), False),
    ):
        monkeypatch.setattr(
            torch.cuda, "get_device_capability", lambda dev=None, c=cc: c
        )
        assert tblocks._fallback_dot64(torch.device("cpu")) is expected


def test_cost_csr_tile_plan_identity_version_single_slot():
    """``_cost_csr_tile_plan`` invalidates on replaced/mutated ``order`` without growing."""
    from epo.triton_dev.lm_helpers.system.cost import _cost_csr_tile_plan

    lst = {"nidx": torch.tensor([10, 200, 30, 0], dtype=torch.int32)}
    ord_nc_a = torch.tensor([0, 99, 1, 99, 2, 99, 3, 99], dtype=torch.int32)[::2]
    p_a = _cost_csr_tile_plan(lst, ord_nc_a, ord_nc_a.contiguous(), 4, 128)
    assert torch.equal(p_a[0], torch.tensor([0, 1, 1, 2], dtype=torch.int32))
    assert len(lst["tile_cache"]) == 1

    # Replaced non-contiguous tensor with different contents -> must rebuild, single slot.
    ord_nc_b = torch.tensor([2, 99, 0, 99, 3, 99, 1, 99], dtype=torch.int32)[::2]
    del ord_nc_a
    p_b = _cost_csr_tile_plan(lst, ord_nc_b, ord_nc_b.contiguous(), 4, 128)
    assert torch.equal(p_b[0], torch.tensor([2, 0, 1, 1], dtype=torch.int32))
    assert len(lst["tile_cache"]) == 1

    # In-place mutation increments _version -> must rebuild.
    ord_c = torch.tensor([0, 1, 2, 3], dtype=torch.int32)
    p_c1 = _cost_csr_tile_plan(lst, ord_c, ord_c, 4, 128)
    assert torch.equal(p_c1[0], torch.tensor([0, 1, 1, 2], dtype=torch.int32))
    ord_c.copy_(torch.tensor([1, 2, 0, 3], dtype=torch.int32))
    p_c2 = _cost_csr_tile_plan(lst, ord_c, ord_c, 4, 128)
    assert torch.equal(p_c2[0], torch.tensor([1, 1, 2, 0], dtype=torch.int32))
    assert len(lst["tile_cache"]) == 1

    # order=None caches separately in the same single slot.
    p_n = _cost_csr_tile_plan(lst, None, torch.arange(4, dtype=torch.int32), 4, 128)
    assert torch.equal(p_n[0], torch.tensor([0, 1, 1, 2], dtype=torch.int32))
    assert len(lst["tile_cache"]) == 1


def test_mutual_vote_sums_plan_cache_rebuilds_on_src_replace(monkeypatch):
    """``mutual._vote_sums`` retains ``rows['src']`` + ``_version`` in a single slot."""
    from epo.lm_helpers import mutual

    calls = []
    orig_plan = mutual.scatter_plan

    def spy_plan(x):
        calls.append(x.clone())
        return orig_plan(x)

    monkeypatch.setattr(mutual, "scatter_plan", spy_plan)
    N, P, M = 3, 4, 2
    params = {
        "q": torch.tensor([[1.0, 0.0, 0.0, 0.0]] * N),
        "t": torch.zeros(N, 3),
        "alpha": torch.zeros(1),
        "a": torch.zeros(N, P),
    }
    geo = {
        "k_params": torch.tensor([[10.0, 2.0, 2.0]]),
        "edges": torch.zeros(N, P, 2),
        "depth": torch.ones(N, P),
        "pad": torch.zeros(N, P, dtype=torch.bool),
        "hw": torch.tensor([[8.0, 8.0]] * N),
        "dt_fields": torch.zeros(N, 1, 8, 8),
    }
    depth_maps = [torch.ones(8, 8) for _ in range(N)]
    rows = {
        "src": torch.tensor([0, 1], dtype=torch.long),
        "tgt": torch.tensor([1, 2], dtype=torch.long),
        "cam_s": torch.zeros(M, dtype=torch.long),
        "cam_t": torch.zeros(M, dtype=torch.long),
        "ext": False,
        "free_depth": [True] * N,
        "groups": [(slice(0, M), 0, N, True)],
    }
    mutual._vote_sums(params, geo, rows, depth_maps, 1e-3, chunk=128)
    assert len(calls) == 1 and len(rows["mutual_plans"]) == 1
    # Same tensor, unchanged version -> cache hit.
    mutual._vote_sums(params, geo, rows, depth_maps, 1e-3, chunk=128)
    assert len(calls) == 1
    # Replace rows["src"] -> must rebuild and stay single-slot.
    rows["src"] = torch.tensor([2, 0], dtype=torch.long)
    mutual._vote_sums(params, geo, rows, depth_maps, 1e-3, chunk=128)
    assert len(calls) == 2 and len(rows["mutual_plans"]) == 1
    assert torch.equal(calls[-1], torch.tensor([2, 0], dtype=torch.long))
    # In-place mutation -> must rebuild and stay single-slot.
    rows["src"].copy_(torch.tensor([1, 2], dtype=torch.long))
    mutual._vote_sums(params, geo, rows, depth_maps, 1e-3, chunk=128)
    assert len(calls) == 3 and len(rows["mutual_plans"]) == 1


def test_csr_only_list_raises_value_error_on_unsupported_paths():
    """Unsupported entry points fail loudly with ``ValueError`` on ``csr_only`` lists."""
    from epo.lm_helpers import system as lms
    from epo.triton_dev.lm_helpers.system import blocks as tblocks
    from epo.triton_dev.lm_helpers.system import cost as tcost

    csr_lst = {
        "csr_p": torch.empty(0, dtype=torch.int32),
        "csr_off": torch.zeros(2, dtype=torch.int32),
        "nidx": torch.zeros(1, dtype=torch.int32),
        "n_off": torch.zeros(1, dtype=torch.int32),
    }
    feat = {
        "maps": torch.zeros(1, 4, 4, 8),
        "src": torch.zeros(1, 4, 8),
        "tgt": torch.zeros(1, dtype=torch.int32),
        "scale": torch.ones(1, 2),
        "cutoff": 1.0,
        "list": csr_lst,
    }
    z = torch.zeros(1)
    common_args = (
        torch.zeros(1, 4, 2),
        torch.ones(1, 4),
        torch.zeros(1, 4),
        torch.zeros(1, 4, dtype=torch.bool),
        torch.zeros(1, dtype=torch.long),
        torch.zeros(1, dtype=torch.long),
        torch.ones(1, 3),
        z,
        torch.ones(1, 3),
        z,
        torch.eye(3).unsqueeze(0),
        torch.zeros(1, 3),
        torch.full((1, 2), 4.0),
        torch.zeros(1, 1, 4, 4),
    )

    with pytest.raises(ValueError, match="csr_only"):
        lms._row_feat_triton(
            {"feat": feat},
            {"tgt": torch.zeros(1, dtype=torch.long)},
            slice(0, 1),
        )
    with pytest.raises(ValueError, match="csr_only"):
        tcost.lm_rows_cost_triton(*common_args, feat=feat, partials=True)
    with pytest.raises(ValueError, match="csr_only"):
        tcost.lm_feat_norms_triton(*common_args, feat=feat)
    with pytest.raises(ValueError, match="csr_only"):
        tblocks.lm_rows_blocks_triton(*common_args, z, feat=feat)


def test_uncalibrated_wrappers_default_to_exact_triton():
    """The 5 uncalibrated wrappers default to exact ``triton``; VGGT-Omega keeps ``triton_fast``."""

    def _init_inference_default(rel_path: str) -> str:
        tree = ast.parse((ROOT / rel_path).read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == "__init__":
                args = node.args.args
                defaults = node.args.defaults
                offset = len(args) - len(defaults)
                for i, a in enumerate(args):
                    if a.arg == "inference" and i >= offset:
                        return ast.literal_eval(defaults[i - offset])
        raise AssertionError(f"no inference default in {rel_path}")

    for rel in (
        "src/epo/wrapper/da3_wrapper.py",
        "src/epo/wrapper/dvlt_wrapper.py",
        "src/epo/wrapper/mapanything_wrapper.py",
        "src/epo/wrapper/pi3x_wrapper.py",
        "src/epo/wrapper/vggt_wrapper.py",
    ):
        assert _init_inference_default(rel) == "triton", rel
    assert (
        _init_inference_default("src/epo/wrapper/vggt_omega_wrapper.py")
        == "triton_fast"
    )


def test_vggt_omega_sm75_skips_bf16_weight_cast(monkeypatch):
    """SM75 devices do not cast VGGT-Omega block linears to bfloat16."""
    import sys

    from epo.wrapper import vggt_omega_wrapper as vw

    lin = torch.nn.Linear(4, 4)
    blk = SimpleNamespace(
        attn=SimpleNamespace(qkv=lin, proj=lin, use_qk_norm=False),
        mlp=SimpleNamespace(fc1=lin, fc2=lin),
        norm1=torch.nn.LayerNorm(4),
        norm2=torch.nn.LayerNorm(4),
        ls1=torch.nn.Identity(),
        ls2=torch.nn.Identity(),
        _forward_list=lambda x, rope_list=None: x,
    )
    fake_pkg = SimpleNamespace(
        attention=SimpleNamespace(SelfAttention=type(blk.attn)),
        block=SimpleNamespace(SelfAttentionBlock=type(blk)),
        layer_scale=SimpleNamespace(LayerScale=torch.nn.Module),
    )
    monkeypatch.setitem(sys.modules, "fake_layers", fake_pkg)
    monkeypatch.setitem(sys.modules, "fake_layers.attention", fake_pkg.attention)
    monkeypatch.setitem(sys.modules, "fake_layers.block", fake_pkg.block)
    monkeypatch.setitem(sys.modules, "fake_layers.layer_scale", fake_pkg.layer_scale)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev=None: (7, 5))
    model = SimpleNamespace(
        aggregator=SimpleNamespace(
            patch_embed=SimpleNamespace(blocks=()),
            frame_blocks=(blk,),
            inter_frame_blocks=(),
        )
    )
    vw._use_fused_blocks(
        model,
        sage=False,
        layers_pkg="fake_layers",
        fast=True,
        in_place_register_blocks=False,
    )
    assert lin.weight.dtype == torch.float32


def test_reloc_encode_joins_warmup_before_patch_embed():
    """``reloc.encoding.encode`` joins the warmup thread before touching the model."""
    from epo.reloc import encoding

    order = []

    def join_warm_up():
        order.append("join")

    def patch_embed(x):
        order.append("encode")
        return {"x_norm_patchtokens": x}

    one = torch.ones(1, 3, 1, 1)
    aggregator = SimpleNamespace(
        _resnet_mean=one, _resnet_std=one, patch_embed=patch_embed
    )
    network = SimpleNamespace(
        model=SimpleNamespace(aggregator=aggregator), _join_warm_up=join_warm_up
    )
    encoding.encode(network, torch.zeros(2, 3, 4, 4))
    assert order == ["join", "encode"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_fast_bf16_casts_linear_k_masked_bias_and_skips_quantized(monkeypatch):
    """``fast=True`` casts ``LinearKMaskedBias`` to bf16 but skips quantized subclasses."""
    import sys

    from epo.wrapper import vggt_omega_wrapper as vw

    class FakeMaskedQKV(torch.nn.Linear):
        pass

    class FakeQuantizedLinear(FakeMaskedQKV):
        pass

    qkv = FakeMaskedQKV(1024, 3072).cuda()
    proj = FakeQuantizedLinear(1024, 1024).cuda()
    fc1 = torch.nn.Linear(1024, 4096).cuda()
    fc2 = torch.nn.Linear(4096, 1024).cuda()
    blk = SimpleNamespace(
        attn=SimpleNamespace(
            qkv=qkv,
            proj=proj,
            use_qk_norm=False,
            num_heads=16,
            compute_attention=lambda qkv, attn_bias=None, rope=None: qkv,
        ),
        mlp=SimpleNamespace(fc1=fc1, fc2=fc2),
        norm1=torch.nn.LayerNorm(1024).cuda(),
        norm2=torch.nn.LayerNorm(1024).cuda(),
        ls1=torch.nn.Identity(),
        ls2=torch.nn.Identity(),
        _forward_list=lambda x, rope_list=None: x,
    )
    fake_pkg = SimpleNamespace(
        attention=SimpleNamespace(
            SelfAttention=type(blk.attn), LinearKMaskedBias=FakeMaskedQKV
        ),
        block=SimpleNamespace(SelfAttentionBlock=type(blk)),
        layer_scale=SimpleNamespace(LayerScale=torch.nn.Module),
    )
    monkeypatch.setitem(sys.modules, "fake_layers_qkv", fake_pkg)
    monkeypatch.setitem(sys.modules, "fake_layers_qkv.attention", fake_pkg.attention)
    monkeypatch.setitem(sys.modules, "fake_layers_qkv.block", fake_pkg.block)
    monkeypatch.setitem(
        sys.modules, "fake_layers_qkv.layer_scale", fake_pkg.layer_scale
    )
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev=None: (8, 9))
    model = SimpleNamespace(
        aggregator=SimpleNamespace(
            patch_embed=SimpleNamespace(blocks=()),
            frame_blocks=(blk,),
            inter_frame_blocks=(),
        )
    )
    vw._use_fused_blocks(
        model,
        sage=False,
        layers_pkg="fake_layers_qkv",
        fast=True,
        in_place_register_blocks=False,
    )
    assert qkv.weight.dtype == torch.bfloat16
    assert fc1.weight.dtype == torch.bfloat16
    assert fc2.weight.dtype == torch.bfloat16
    assert proj.weight.dtype == torch.float32
