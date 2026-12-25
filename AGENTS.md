# AGENTS.md: repository guidance

Ripple Lab: research code for network-wide, behaviour-aware traffic control.
Everything here is simulation; it makes no claim about real roads.

**What it is for:** improving traffic *because* the system understands how it
flows. Learning is judged by the flow it improves, not by prediction error
alone, and a gain that comes from a reflex rule is reported as one
([roadmap](docs/roadmap.md#what-the-learning-is-for-24-dec-2026)).

Before choosing a next step, read [COMPASS.md](COMPASS.md): it holds the
current phase, its checklist, and the rules before every step. Scope, method
and roadmap: [docs/roadmap.md](docs/roadmap.md). Experiments in order:
[docs/research-log.md](docs/research-log.md).

## Rules

1. **Never invent data.** Numbers come from experiments and land in
   `results/`; if a source is unavailable, say so.
2. **Declare before running.** Known answers, tolerances and expected
   directions go into the experiment's write-up in `docs/` before it runs.
   Tests that are not met stay in the record.
3. **Never hand-edit `results/`.** Every result records its code version
   (`ripple_lab/provenance.py`).
4. **Ask before starting work that is not on the current phase's checklist**
   in `COMPASS.md`.
5. **When a step closes,** update `COMPASS.md`, the tracker and the update log
   in `docs/research-log.md`.
6. Scenarios are JSON files following [docs/scenario-spec.md](docs/scenario-spec.md);
   load them with `ripple_lab.scenario` rather than hard-coding networks.
7. Small, readable code; tests for every engine feature (known answers first).

## Commands

```bash
pip install -e ".[dev,env,uxsim]"
python -m pytest              # about 5 minutes; SUMO tests skip without SUMO
python -m experiments.<name>  # writes results/<name>/
```
