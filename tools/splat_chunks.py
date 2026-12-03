#!/usr/bin/env python3
"""The chunked splat stream now lives in gaussian_splatting_transport.chunks.

This file stays so that the tools and tests that import splat_chunks keep
working, and so that it still probes a chunked topic:

    python3 splat_chunks.py --topic /gaussian_splats --transport compressed
"""

import sys

from gaussian_splatting_transport import chunks as _chunks

if __name__ == "__main__":
    _chunks.main()
else:
    sys.modules[__name__] = _chunks
