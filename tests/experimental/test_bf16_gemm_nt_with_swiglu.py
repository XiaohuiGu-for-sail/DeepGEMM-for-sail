import pytest
import torch
import deep_gemm as dg
from dense_gemm_case import check_case


SHAPES = [
    ('swiglu', 5632, 1024, False, False),
]


@pytest.mark.parametrize("m", [1, 17])
@pytest.mark.parametrize("kind,n,k,a4,b4", SHAPES)
def test_contract(kind, n, k, a4, b4, m):
    """Checks the gate/up projection and the BF16 SwiGLU result.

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


@pytest.mark.parametrize("offset_operand", ["a", "b", "d"])
def test_contiguous_storage_offset(offset_operand):
    m, n, k = 17, 5632, 1024
    options = dict(device="cuda", dtype=torch.bfloat16)

    def allocate(name, rows, cols):
        offset = int(name == offset_operand)
        return torch.empty(rows * cols + offset, **options)[offset:].view(rows, cols)

    a = allocate("a", m, k).zero_()
    b = allocate("b", n, k).zero_()
    d = allocate("d", m, n // 2)
    a[:, 0] = torch.arange(m, device=a.device) % 3
    b[:, 0] = torch.arange(n, device=a.device) % 7
    projection = a[:, :1].float() * b[:, 0].float()
    gate, up = projection.chunk(2, dim=1)
    version = d._version
    dg.experimental.bf16_gemm_nt_with_swiglu(a, b, d)
    assert d._version == version + 1
    reference = (torch.nn.functional.silu(gate) * up).bfloat16()
    assert dg.testing.calc_diff(d, reference) < 1e-5


def test_wide_swiglu_partial_tile():
    """Exercise both projections on a multi-wave grid with a partial final M tile."""
    m = 13457
    opts = dict(device="cuda", dtype=torch.bfloat16)
    a = torch.zeros(m, 1024, **opts)
    b = torch.zeros(5632, 1024, **opts)
    d = torch.empty(m, 2816, **opts)
    rows = torch.arange(m, device=a.device)
    cols = torch.arange(2816, device=a.device)
    a[:, 0] = rows % 5 - 2
    a[:, -1] = rows % 7 - 3
    b[:2816, 0] = cols % 3 - 1
    b[2816:, -1] = cols % 4 - 2
    version = d._version
    dg.experimental.bf16_gemm_nt_with_swiglu(a, b, d)
    assert d._version == version + 1
    gate = a[:, :1].float() * b[:2816, 0].float()
    up = a[:, -1:].float() * b[2816:, -1].float()
    torch.testing.assert_close(d, (torch.nn.functional.silu(gate) * up).bfloat16(), rtol=.008, atol=0)
    with pytest.raises(RuntimeError, match="lazy negative"):
        dg.experimental.bf16_gemm_nt_with_swiglu(a, b, torch._neg_view(d))
