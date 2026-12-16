"""The aasm GPU worker: trusted referee, physics model, claim signing and HTTP server.

Modules:

* ``physics``        host and GPU layer, probed ceilings, speed-of-light model
* ``referee``        per-stage evaluation pipeline, batch judge, selftest
* ``baseline``       interleaved A/B timing with bootstrap confidence intervals
* ``sign``           the only code that touches the worker's signing key
* ``worker_server``  HTTP router (``python -m anything_assembly.worker.worker_server``)
* ``sass_tools``     SASS disassembly and profiling helpers
"""

WORKER_VERSION = "0.4.0"

__all__ = ["WORKER_VERSION"]
