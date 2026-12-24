# E7: does understanding a city, learned by watching it, improve its flow?

**Date:** 24 Dec 2026. **Status: proposed, not approved, nothing has run.**
**Place:** L2 (world model) and L4 (supervisor); proposed as the step before
Phase 3 opens. **Why:** the project's purpose as refined on 24 Dec 2026
([roadmap, section 3](roadmap.md#what-the-learning-is-for-24-dec-2026)).

## 1. Where we are

| The purpose asks for | What there is | Verdict |
|---|---|---|
| Physics we are sure of, built in | A conserving model of the network, within 15% of UNsim's total time in 99.6% of runs on unseen cities ([E3](e3-world-model.md)) | **There** |
| A way to foresee what an action does | Every lever screened in milliseconds; perturbing the model ranks levers correctly on unseen cities ([ripple map](ripple-map-gradient.md)) | **There**, in simulation |
| Behaviour **learned** by watching | Nothing. Drivers' behaviour is written by hand. A trained network improved no prediction, but UNsim shares the model's rules and the median error was already 0.07%: there was nothing to find | **Not tested yet** |
| Understanding that **improves the flow** | Planning works on its own: with route advice only, plans gain as much as the learned rule (−23.7% each, 72 days on UNsim, [E4](e4-supervisor.md)). Over that rule they add no clear gain on any held-out set | **Not shown** |
| Learning that improves the flow | A rule of 194 weights, −16 to −28% on UNsim with E4's drivers, −8% on UXsim ([rule study](rule-study.md)) | **Shown in simulation, by reflex** |

Two clues, and they disagree:

- **For.** With 30% of the drivers looking again, the planner still believed that
  all do, and gained nothing over its rule on held-out cities. Its
  understanding was wrong. A planner told the truth about such drivers has never
  been run. (Giving it *doubt* instead was tried on validation cities and did not help.)
- **Against.** In E4 on UNsim all drivers did look again, so the planner's belief
  was right, and its plans still added only 1.1% to the rule, which cannot be told
  from zero. But the rule had been trained for exactly those drivers.

A reflex can be tuned to one kind of city. Where cities differ in ways it cannot
see, it has to compromise, and there understanding should pay. That is a
hypothesis, and step 1 below tests it first.

**Phase 2's exit does not ask the question that matters here.** It asks for
accuracy and speed on unseen networks, which hand-written physics can meet, and nearly did
in full. Closing the phase on it would leave the learned part untested.

## 2. What others have found

Read as search summaries only; to be read in full before section 4 is fixed.

- **Better prediction need not mean better control.** Lambert et al. (2020,
  [arXiv 2002.04523](https://arxiv.org/abs/2002.04523)) named this objective
  mismatch; Wei et al. (2023, [arXiv 2310.06253](https://arxiv.org/abs/2310.06253))
  survey ways to train a model for the decisions it serves. Reason for step 3,
  and for judging by flow.
- **A model trained on a whole class of systems can identify a new one from
  its recent record**, without retraining: Forgione et al. (2023,
  [arXiv 2308.13380](https://arxiv.org/abs/2308.13380)); used to
  tune a simulator to its surroundings on the fly by CAPTURE (2024,
  [arXiv 2410.20357](https://arxiv.org/abs/2410.20357)). Reason for step 2's form.
- **Re-routing has been estimated from observed flows** (Kucharski and Gentile's
  information comply model, a Warsaw bridge closure). So fitting behaviour without a neural network is a
  serious rival, not a straw man.

No paper was found that carries this through to network-wide control with several
levers on unseen cities. Three searches do not show that none exists.

## 3. The idea

Make many worlds that behave differently, tell nobody how, and see whether
Ripple finds out by watching and does better for it.

**What a world may hide:**

| Hidden behaviour | Can the predictor express it today? |
|---|---|
| Share of drivers who look again at each update (10 to 100%) | yes |
| How much of the shown advice drivers take into account (0 to 100%) | yes, after a small change |
| How much a queue lowers a road's discharge | yes |
| Which road goes first where two meet | **no: it has no dial for this** |

The first three can be recovered as numbers. The fourth is the real test of
learning: something the physics leaves out, which a model can only
make up for by correcting its own predictions.

## 4. Three steps, each able to stop the next

Pass marks are proposals. They are fixed in this document, with the exact runs,
after approval and before each step runs.

### Step 1. Would the truth help? (no learning)

For each hidden behaviour: the same planner told the truth, told the usual
wrong belief, and the reflex rule alone. Training and validation cities; no
held-out city. No link closures, because drivers who keep their way would wait at a closed
street.

- **Pass:** for at least one behaviour, the truth gives at least 3% less total
  time than the wrong belief, with an interval excluding zero, and is not worse than
  the reflex.
- **If not:** no model, however good, can help this planner. Then the planner
  is what needs work, and steps 2 and 3 wait.

It comes first because it is cheap: the pieces exist, and
a run of 144 days with the rule and one planner took 5 to 7 minutes on this machine.

### Step 2. Can it be learned by watching?

Random worlds on the training cities, with random actions in them, because a
city nobody touches does not show how it reacts. From 30 minutes of noisy
measurements and the actions taken, foresee the next 30. Four candidates:

| | Candidate | Learns |
|---|---|---|
| a | The usual belief | nothing |
| b | Try many values and keep what best replays the last half hour | nothing in advance; needs a dial |
| c | A network that reads the record and names the dials | from worlds whose answers are known |
| d | A network that reads the record and forms its own belief, which corrects the predictor | **only from its prediction errors; it is never told what was hidden** |

**d** is the idea of the project; **b** is the rival it has to respect.

- **Pass, on cities and combinations of behaviour never seen:** d foresees the
  next 30 minutes better than a, and at least as well as b where b has a dial, and better where it has
  none. And what was hidden can be read back from its belief (rank correlation
  at least 0.8 for the behaviours that passed step 1).
- **If only b passes:** understanding by calibration works and a neural network is not
  needed for it. Reported as that.

### Step 3. Does the flow get better for it?

The same planner with (1) the usual belief, (2) the learned belief, (3) the
truth, (4) **the learned belief of a different world**, and the reflex rule alone.
Cities never seen.

| # | Test | Pass |
|---|---|---|
| U1 | Understanding helps | (2) below (1), interval excluding zero |
| U2 | It is most of what there is to know | (2) closes at least half the gap between (1) and (3) |
| U3 | It beats the reflex | (2) below the rule alone, interval excluding zero, and no more days made worse |
| U4 | It is the understanding that helps | with (4), the gain over (1) is gone |

U4 guards against a gain that comes from somewhere else, for instance from
planning more cautiously.

**All four together are the proof.** U1 alone would show that learning helps the
planner, but not yet that understanding beats reflex.

## 5. What waits

Other simulators (UXsim, SUMO), measured traffic, traffic lights on city maps,
adapting on duty, and the size of the final model. E7 is about the method on one engine.
A pass would be a result **about UNsim's worlds**, and the write-up has to say so. The
first thing to follow it is a world whose rules we did not write, UXsim or SUMO.

## 6. Decisions for the project lead

1. **E7 before Phase 3?** Proposed: yes. Phase 3 is about the supervisor, and
   E7 decides what the supervisor should be built on.
2. **A third exit for Phase 2:** "a belief learned by watching improves control on
   unseen cities (E7)". Proposed: yes, so that the phase cannot close without testing its
   purpose. The speed exit is then no longer what holds the phase open, but
   still needs its answer.
3. **Which unseen cities for step 3?** Hong Kong, Utrecht and Rome have been
   used for several experiments. The reserve (Rotterdam, Lisbon, Taipei) has
   never been run. Proposed: use the reserve, once, for step 3 only.
4. **Step 1 now?** It needs none of the other answers.
