# Changes from upstream Robust Video Matting

Navbea RVM 1.1.4-local uses the unmodified official
`rvm_mobilenetv3_fp32.onnx` model published with Robust Video Matting v1.0.0.
The model SHA-256 is recorded in `models/manifest.json`.

The following independently maintained components were added around the
upstream model:

- a hermetic Python inference worker that reads versioned NVF1 frames from
  standard input and writes sequence-aligned GRAY8 masks to standard output;
- a Node supervisor with local-only control and stream sockets, bounded queues,
  capability tokens, worker restart handling and native-resolution still matte;
- CPU, CUDA and DirectML execution-provider selection with safe CPU fallback;
- an Electron diagnostics application and Windows/Linux service definitions;
- release verification, model checksum validation and corresponding-source
  packaging.
- optional official FP16 and ResNet50 model downloads with checksum validation,
  explicit activation, live/native inference checks and rollback;
- FP16-aware tensor input handling and actual execution-provider reporting;
- a model-management interface with hardware memory guidance and a separate
  administrator-only mutation channel. The bundled FP32 default is unchanged.
- concurrent, demand-only camera and model initialization, stream handshake
  validation and startup timings, with cleanup of failed or abandoned sessions;
- explicit camera-source retry eligibility, current-worker callback ownership
  and preservation of worker failures when late masks arrive;
- an opt-in background-removed camera preview using sequence/timestamp-matched
  JPEG and alpha frames, expiring viewer leases and no extra inference pass;
- a still matte requested right after the last live stream closed waits for
  the pipeline reset instead of failing as busy;
- a development Camera Service stand-in, an end-to-end guest-flow check
  (`npm run flow:check`) and the documented integration contract in
  `docs/INTEGRATION.md`;
- fairer guest scores: children and friends whose legs are hidden are not
  penalized for height, a turned head is not worse than an unseen face, and a
  face only counts for the person it is on;
- guests kept in the live view stay in the photo when their score moves
  slightly, and people clearly behind a selected group are cut out instead of
  blocking the photo as an occlusion.

The upstream model architecture, training code and official weights are not
represented as original Navbea work. Their authors and source are identified in
`THIRD_PARTY_NOTICES.md`.
