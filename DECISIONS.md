# Decision log

Design decisions worth keeping lineage for, in plain language. Code comments
state what the code does; this file records why it became that.

- 2026-10-07: Added RMS-based quiet-audio boost. Quiet takes made Whisper
  return empty text.
- 2026-10-08: Daemon-first architecture. Per-process pipeline compile took
  90+ seconds on NPU, so a resident daemon pays it once per boot.
- 2026-10-08: Boot-time config validation. A bad config must exit with the
  name of the file or key it rejected.
- 2026-10-08: Per-user autostart through the HKCU Run key. Task Scheduler
  logon tasks require admin rights; a shipped tool should not.
- 2026-10-09: Emotion classifier input normalized to zero mean and unit
  variance, matching the wav2vec2 training convention.
- 2026-10-09: Boot warmup. Lazy model loads settle after the socket is up.
- 2026-10-10: Punctuation reduced to one symbol. VAD-measured silences over
  a threshold become "...". Grammar restoration (neural period/capital
  insertion) was removed: a period claims a sentence boundary and can be
  wrong; "..." only claims the speaker paused.
- 2026-10-10: Noise reduction shipped as a three-way dial, default off.
  Live comparison on a clean recording: rnnoise left transcript and emotion
  unchanged; afftdn shifted a vowel reading and flipped the emotion label.
- 2026-10-10: Device auto-detection (NPU, then GPU, then CPU) so users
  without an NPU get a working daemon without editing config.
- 2026-10-10: Compile cache through the OpenVINO CACHE_DIR property,
  measured at 2.1s blob load versus 39-70s compile. Blobs are
  driver-specific, so the loader rebuilds the cache when a blob fails to
  load (one cold boot after each driver update).
- 2026-10-10: Config parser strips trailing comments from quoted values.
  Found by the boot gate: `key: "" # comment` parsed as a garbage path.
- 2026-10-10: One control entry point. `main.py start/window/stop/restart/
  status/log` runs everything; headless is the default and `window` keeps
  the live log for people who want to see the daemon work.
- 2026-10-10: Silence returns without emotion. A zero-energy take skips the
  emotion head too: the tag would be a model artifact, not a reading.
- 2026-10-27: Autostart glue repaired and installed on the production
  machine. The seeded `start_daemon.bat`/`run_daemon_silent.vbs` still
  pointed at the retired experimental path (`C:/npu_lab/whisper_stt`) —
  the installer's launcher-regeneration now rewrites both at install
  time, so seeding drift cannot survive an install again. Found while
  flipping the machine's logon daemon: `udito_daemon` (HKCU Run) was
  installed, `whisper_stt_daemon` removed.
- 2026-10-27: `_venv_python` gained the interpreter-that-brought-us-here
  as a final candidate: an operator running the install inside their
  venv (e.g. the npu_lab venv) gets the right daemon python instead of
  a bare-system python that cannot import openvino. Fail-visible
  warning kept as the last resort.
- 2026-10-27: `pause_ms` calibration measured on the engineered-gap
  test take (11.12s): 600ms produced 5 ellipses, 900ms produced 4,
  1200ms produced 2 (only the genuinely long engineered silences kept
  their mark). Production machine runs 1200; the shipped example keeps
  600 until the owner calls the product's ear. One line to tune.
- 2026-10-27: OPEN FINDING — the engineered-gap clip transcribed with
  its final sentence duplicated on both calibration runs (600 and
  1200). Could be the test take itself; needs a real-voice note to
  confirm before touching the chunker.
- 2026-10-28: Emotion is now config-governed. Previously the emotion head
  ran only when a REQUEST asked for it (`emotion` field) — the desktop
  composer path never did, so config `emotion_in_text: true` existed while
  no take ever got tagged (found by Vihaan's own dictated take arriving
  tag-less). New key `emotion_enabled: true` (both configs): an absent
  request field follows config; an explicit request true/false still
  overrides. Loading stays lazy (first use), silence still returns without
  emotion. Ruling by Vihaan: "if it's ON in the config, it should always
  be on for whatever uses udito."
- 2026-12-25: License moved from MIT to MIT-NoClaude-OpenAI-1.0 (SPDX
  LicenseRef-MIT-NoClaude-OpenAI-1.0). Why: the public repos drew 36 machine
  clones and 17 unique cloners in 14 days with zero human visits, and the
  owner's ruling is that named AI labs hold no rights to train on this work.
  Closed list of two Excluded Parties (Anthropic, PBC and the OpenAI
  entities), adapted from the MITNC/NOCO template family; every other
  developer and every AI-tool user stays fully licensed, including
  assistive use (LICENSE Section 2(c) and 2(d)). v1.0 and everything
  published earlier stay MIT forever (grants are irrevocable); the new
  terms govern later commits only. Third-party components keep their own
  licenses and the exclusion runs one way: Whisper (OpenAI, MIT) stays in
  the stack on its own terms. Text and data mining reserved against the
  Excluded Parties, incl. EU 2019/790 Art. 4(3); ai.txt added as the
  machine-readable companion.
