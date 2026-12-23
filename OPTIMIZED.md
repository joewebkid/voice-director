# Experimental serial worker pool

Use a separate project. Keep the existing installation and profile for rollback.
Add an `optimized` object to the experimental project's local.json with
`threads` (1, 2, 4 or 6), `idle` (seconds) and an absolute `gpu_lock` path.
The Windows GPU lock uses a nonblocking one-byte lock at offset zero.
Optional `stop_files` and `busy_flags` are lists of paths. A stop file
prevents starting the next take. A busy flag rejects a stage.
Managed projects use the existing resource supervisor in their reuse directory.
The controller requires psutil and filelock.

Run the usual plan and run commands with this checkout's scripts/director.py.
Only one stage runs at a time. CPU models can stay loaded between cues.
GPU models are released before releasing the GPU lock. A dead worker is
replaced on the next job. Inspect failed takes and change the revision before
retrying. Store the generated .voice-cache outside version control.
Per-stage timing files contain wall times, sampled process-tree RSS and
system-wide GPU memory for the 4 GiB test device. These are sampled estimates.

The optional pipe flag requires a compatible local build of the Fish CLI.
Standard binaries must leave this flag disabled. Quality, speed and compatibility
of experimental settings need paired tests before production use.
