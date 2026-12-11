"""Packing constants for 16-bit oriented distance fields.

Zero-import leaf module shared by :mod:`epo.lm_helpers` and
:mod:`epo.triton_dev.lm_helpers` so neither pulls in the other (or
``torch`` / ``triton``) on import.

Oriented distance fields store biased ``int16`` squared distances
(``k - 32768``): ``0..65533`` are exact integer squared distances through
``255.99 px``, ``65534`` (``32766``) marks saturated non-empty pixels
(``>= 256 px``), and ``65535`` (``32767``) marks an empty orientation bin
(decoded to ``1e4`` px with zero gradient).
"""

DT_PACK_BIAS = 32768
DT_PACK_SAT = 65534
DT_PACK_EMPTY = 65535
DT_PACK_SAT_I16 = DT_PACK_SAT - DT_PACK_BIAS
DT_PACK_EMPTY_I16 = DT_PACK_EMPTY - DT_PACK_BIAS
DT_EMPTY_DIST = 1e4
