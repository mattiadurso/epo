"""Fused Triton kernels for the Levenberg-Marquardt row pass of EPO.

One "row" is one direction of a viewgraph pair: the source image's edge
pixels are unprojected with its pose, intrinsics and depth, reprojected into
the target image and scored against the target's distance field. The
PyTorch/``torch.compile`` version (``lm_helpers.residuals.lm_row_blocks``) has to
keep roughly thirty ``(rows, edges)`` intermediates live and materialises the
``(rows, edges, 16)`` Jacobian, which is 2 GB on a 150-image scene. These
kernels keep the whole chain in registers and emit only the reduced normal
equations plus the per-edge depth terms.

Two kernels share the same geometry (:mod:`.common`):

* :func:`.cost.lm_rows_cost_triton` -- residual only, used by the line search and
  to get ``n_valid`` (the per-row normaliser) before the Jacobian pass.
* :func:`.blocks.lm_rows_blocks_triton` -- residual, analytic Jacobian, the per-row
  ``16 x 16`` Gauss-Newton block and the per-edge depth diagonal, gradient
  and camera coupling.

Only the per-pixel depth parametrization is supported; per-image ``(a, b)``
depth keeps the PyTorch path.
"""
