import pytest
import torch
import deep_gemm as dg
from dense_gemm_case import check_case, check_norm_graph_replay


SHAPES = [
    ('add_norm', 1024, 2816, False, False),
]


@pytest.mark.parametrize("m", [1, 17, 3364])
@pytest.mark.parametrize("kind,n,k,a4,b4", SHAPES)
def test_contract(kind, n, k, a4, b4, m):
    """Checks the projection, residual update, and RMS-normalized result.

    Args:
        kind: Operator variant selected by the case list.
        n: Number of columns in the projection (rows of the weight matrix).
        k: Logical reduction length in elements.
        a4: Whether A uses packed E2M1 instead of E4M3.
        b4: Whether B uses packed E2M1 instead of E4M3.
        m: Number of output rows.
    """
    torch.backends.cuda.matmul.allow_tf32 = False
    check_case(kind, m, n, k, a4, b4)


@pytest.mark.parametrize("kind,n,k,a4,b4", SHAPES)
def test_partial_tile_after_full_tiles(kind, n, k, a4, b4):
    """Checks the trailing row after a full 64-row tile against the reference.

    Args:
        kind: Operator variant selected by the case list.
        n: Number of columns in the projection (rows of the weight matrix).
        k: Logical reduction length in elements.
        a4: Whether A uses packed E2M1 instead of E4M3.
        b4: Whether B uses packed E2M1 instead of E4M3.
    """
    torch.backends.cuda.matmul.allow_tf32 = False
    check_case(kind, 65, n, k, a4, b4)


@pytest.mark.parametrize("m,offset", [(1, 0), (2, 0), (65, 0), (17, 1), (3364, 8)])
@pytest.mark.parametrize("with_bias", [False])
def test_normalize_rounded_residual(m, offset, with_bias):
    """Checks both the updated BF16 residual and RMSNorm of that rounded value.

    Args:
        m: Number of output rows.
        offset: Storage offset in elements used to exercise alignment.
        with_bias: Whether to supply a bias tensor.
    """
    n, k = 1024, 1024 if with_bias else 2816
    opts = dict(device="cuda", dtype=torch.bfloat16)
    a = torch.zeros(m, k, **opts)
    b = torch.zeros(n, k, **opts)
    a[:, :2] = 1
    b[:, 0] = 256
    b[:, 1] = (torch.arange(n, device="cuda") % 4 + 1) * .25
    gamma = torch.ones(n, **opts)
    # A nonzero storage offset keeps the view contiguous but disables BF16x4 loads.
    residual = torch.empty(m * n + offset, **opts)[offset:].view(m, n)
    out = torch.empty_like(residual)
    versions = residual._version, out._version
    if with_bias:
        residual.fill_(.5)
        bias = torch.full((n,), -256, **opts)
        dg.experimental.bf16_gemm_nt_with_bias_add_norm(a, b, bias, gamma, residual, out)
        expected = b[:, 1].float() + .5
    else:
        residual.fill_(-256)
        dg.experimental.bf16_gemm_nt_with_add_norm(a, b, gamma, residual, out)
        expected = b[:, 1].float()
    assert (residual._version, out._version) == (versions[0] + 2, versions[1] + 1)  # fill_ and kernel
    assert torch.equal(residual, expected.bfloat16().expand_as(residual))
    reference = expected * torch.rsqrt(expected.square().mean() + 1e-6)
    torch.testing.assert_close(out, reference.bfloat16().expand_as(out), rtol=.008, atol=0)


def test_graph_replay_updates_inputs():
    check_norm_graph_replay(with_bias=False)


@pytest.mark.parametrize("index", range(5))
def test_reject_lazy_negative_views(index):
    """Raw device loads and stores cannot apply a lazy sign bit."""
    shapes = [(1, 2816), (1024, 2816), (1024,), (1, 1024), (1, 1024)]
    args = [torch.ones(shape, device="cuda", dtype=torch.bfloat16) for shape in shapes]
    args[index] = torch._neg_view(args[index])
    with pytest.raises(RuntimeError, match="lazy negative"):
        dg.experimental.bf16_gemm_nt_with_add_norm(*args)


def test_norm_compile_only_preserves_versions():
    opts = dict(device="cuda", dtype=torch.bfloat16)
    a, b = torch.ones(1, 2816, **opts), torch.ones(1024, 2816, **opts)
    gamma = torch.ones(1024, **opts)
    residual, out = torch.zeros(1, 1024, **opts), torch.zeros(1, 1024, **opts)
    versions = residual._version, out._version
    mode = dg.get_compile_mode()
    try:
        dg.set_compile_mode(1)
        dg.experimental.bf16_gemm_nt_with_add_norm(a, b, gamma, residual, out)
    finally:
        dg.set_compile_mode(mode)
    assert (residual._version, out._version) == versions
    assert not residual.count_nonzero() and not out.count_nonzero()
