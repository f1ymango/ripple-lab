# Provenance: commit map

Ripple Lab was developed in `lab/` of [f1ymango/ripple](https://github.com/f1ymango/ripple)
and moved here with its history on 2 Dec 2026 (`git subtree split`). Moving
rewrote every commit ID. Result files written before the move record the
original repository's commit in `code.commit`; this table maps it to the
same commit here. The `source_sha256` recorded with each result is
unchanged by the move.

| Original commit (f1ymango/ripple) | This repository | Subject |
|---|---|---|
| `c06eaa63121c` | `d8bc6dc63f06` | Open Ripple Lab phase 0: scope, ripple scan and E0 |
| `980121ce98b9` | `422e5b72fc31` | Add E1: corridor engine, ALINEA metering and visual report |
| `786f4ac3880c` | `d868365a9bbc` | Add E1b: optimal-control bound and speed-limit control |
| `822b092d4769` | `fa7c76ab9958` | Close Ripple Lab phase 0: tool survey and scenario specification |
| `80569fd0fcb4` | `5bf58366fedd` | Open Ripple Lab phase 1: UNsim engine spike and adapter |
| `5e4c0a865d37` | `24cc18e1f4ff` | Add S2: capacity drop in the link transmission model |
| `63e669287495` | `9ef7c096e51b` | Add S3: metering optimiser that sees capacity-drop breakdowns |
| `313a2cc0e3b3` | `36e5cbe7842f` | Add S4: closed-loop metering with the capacity drop under demand noise |
| `ab7cd4fb81d3` | `1edfa8c14324` | Add S5: ramp-storage guardrail and metering rerun; add lab compass |
| `78222c67af4b` | `8765446b87df` | Add R1 and R2: dynamic route choice in the UNsim engine |
| `392b2a6485b7` | `05ca7556d16b` | Add speed-limit levers to the UNsim engine |
| `f617a6c5aaa2` | `2cb17559a6dc` | Add a SUMO adapter, E2 (UNsim vs SUMO) and the E2b drop screening |
| `020b217cbc72` | `29bceade0cfd` | Add benchmark environments, leaderboard format and baseline rows |
| `3a06cee902ac` | `56aede29d5fb` | Update the lab compass, tracker and update log |
| `2aab62aa2238` | `f1d01c5abec3` | SUMO adapter: record and replay routes; lane closures never cut a connection |
| `e6a958c0967f` | `70186ac96964` | E2b: rerun E1 with the SUMO memory-effect drop; diagnose ALINEA |
| `59d807a95d7b` | `52517af72a1b` | Benchmark: queue-override baseline rows; count all ramp overflow |
| `e23ad84fc4c4` | `f2533e764e8b` | Add ripple map v1 (instant vs adapted) and its SUMO check |
| `ff5cb6fd966f` | `494902f1c3a0` | Update the lab compass, tracker and update log |
| `8ba28ace2e28` | `7fd7e58baed3` | Add ripple map v1.1 (closure capacity, drop, verify flag) and its run |
| `add4b029087b` | `5ba7be15e585` | Signals and reference baselines: literature and plan |
| `454febfa25c1` | `6ba1aed2243c` | Add signals and literature baselines (Phase 1 exit criterion) |
| `48e542ebace1` | `7ee7e37532ed` | Close Phase 1 exit criteria; add landscape re-check and release plan |
| `c9157fa43365` | `5b12c77e2a2d` | Move the roadmap into lab/docs; point lab links away from the parent repo |
| `6389f04097da` | `04c23fd07f21` | Prepare Ripple Lab v0.1.0 for release as its own repository |
