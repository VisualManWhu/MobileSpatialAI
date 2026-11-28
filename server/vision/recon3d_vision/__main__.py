"""Entry point: `python -m recon3d_vision` (or the `recon3d-vision` script).

stdout is reserved for protocol responses, so the real stdout is handed to the protocol loop and
sys.stdout is redirected to stderr for everything the model libraries print.
"""
from __future__ import annotations

import os
import sys

from recon3d_vision.protocol import serve


def main() -> int:
    # Keep CUDA quiet and deterministic enough; the main server passes CUDA_VISIBLE_DEVICES through.
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    proto_out = sys.stdout
    sys.stdout = sys.stderr
    from recon3d_vision.runners import ModelRunners

    return serve(sys.stdin, proto_out, ModelRunners())


if __name__ == "__main__":
    sys.exit(main())
