# Upstream implementations

- BFCL V4 official source/checkers are reused from the existing `rlvr_verifier` installation, pinned to `6ea57973c7a6097fd7c5915698c54c17c5b1b6c8`. Its vendored LICENSE/NOTICE/MANIFEST remain authoritative.
- tau2-bench v1.0.1 is checked out under vendor/tau2-bench at `fc0055dc4e0a316c3f83133267fbd6faaa770992`. Original source and data files are unmodified; its MIT license remains in that checkout. The Python wheel does not duplicate that checkout; provisioning fetches the pinned upstream.
- Anthropic sandbox-runtime 0.0.23 and transitive dependencies are installed using configs/node-package-lock.json. Original package licenses remain under runtime/node/node_modules.
- System binary versions, package hashes and platform are recorded in configs/system-dependencies.lock.json. They are locally extracted, not substituted into the host system.

- Agentic adds exact upstream memory_api_metaclass, memory_kv, memory_vector, memory_rec_sum and web_search files to the same BFCL manifest. Original definitions are unchanged; only web transport is replaced by a bounded host broker.
- CPU encoder: sentence-transformers/all-MiniLM-L6-v2, revision 1110a243fdf4706b3f48f1d95db1a4f5529b4d41 (Apache-2.0). File hashes are in rollout_environment/agentic-assets.lock.json. Python versions are in requirements-agentic.lock; enforced tool/encoder versions are in rollout_environment/agentic-dependencies.lock.json.
