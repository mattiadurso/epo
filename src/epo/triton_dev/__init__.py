"""EPO's Triton kernels, laid out like the code that calls them.

The kernels used by ``X/Y.py`` live in ``triton_dev/X/Y.py``, or in the
package ``triton_dev/X/Y/`` when they are several ops:

:mod:`~triton_dev.helpers.reprojection`  project + DT sample (also the GD loss
                                         of ``epo.py``), unproject, 2D-2D
                                         reprojection, the pair re-test's
                                         camera round trip
:mod:`~triton_dev.losses.dt_loss`        exact L2 distance transform
:mod:`~triton_dev.extractors.canny`      Canny hysteresis
:mod:`~triton_dev.lm_helpers.system`     the LM row pass: cost and Jacobian
                                         kernels, their shared geometry
:mod:`~triton_dev.lm_helpers.rotations`  quaternion to rotation matrix
:mod:`~triton_dev.lm_helpers.mutual`     the mutual nearest-edge check
:mod:`~triton_dev.lm_helpers.oriented`   the transported normal (oriented bins)
:mod:`~triton_dev.lm_helpers.residuals`  projection helpers of the two above
:mod:`~triton_dev.epo_lm`                the LM retraction

(``triton/`` would shadow the ``triton`` library itself.) Nothing is
imported here: each caller imports the module it needs, so loading one
kernel never imports the others.

The LM kernels (``lm_helpers/``: rotations, residuals, mutual, oriented;
``epo_lm.py``) return their PyTorch chain's values to the last bit, not
merely close values: the LM's accept / stop decisions turn last-bit
differences into different trajectories. Each rule below comes from a
mismatch against PyTorch on the LM's own tensors (``tests/test_lm_glue_triton.py``,
``tests/test_lm_mutual_fused.py``, ``tests/test_lm_oriented.py``):

* no ``a * b + c`` contracted into one FMA (``enable_fp_fusion=False``);
* IEEE-rounded division and square root (``div_rn``, ``sqrt_rn``): Triton's
  ``/`` on float32 is an approximate division;
* negation as ``x * -1.0``: Triton's ``-x`` is ``0 - x``, which maps ``+0``
  to ``+0`` where PyTorch gives ``-0`` (and ``atan2`` tells them apart);
* PyTorch's summation order inside ``norm(dim=-1)``: two interleaved
  accumulators, ``sqrt((x0^2 + x2^2) + (x1^2 + x3^2))`` (``x3`` absent for 3
  entries), and its division by a Python scalar as a product with the
  float32 reciprocal;
* left in PyTorch: matrix products (cuBLAS picks its kernel, and with it the
  rounding, by batch size), ``hypot`` and ``atan2`` (PyTorch's float32 ones
  differ from libdevice's on ~17 % / ~30 % of inputs).
"""
