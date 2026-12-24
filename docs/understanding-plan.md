# E7: does understanding a city, learned by watching it, improve its flow?

**Date:** 24 Dec 2026. **Status:** step 1 approved by the project lead the same
day; its runs and pass marks are in [section 7](#7-step-1-exact-runs-and-pass-marks),
fixed before it ran. Steps 2 and 3 are proposals.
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

Read as search summaries only; to be read in full before steps 2 and 3 are
fixed. Step 1 contains no learning and does not lean on them.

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
4. **Step 1 now?** It needs none of the other answers. *Yes (24 Dec 2026).*

## 7. Step 1: exact runs and pass marks

*Written 24 Dec 2026, before the code for it existed and before any run.*

**Question.** If the planner simply knew how this city behaves, would traffic be
better for it?

**Four cities**, each unusual in one way only. The value is at the far end of
the range step 2 would draw from: if knowing does not help where the usual belief
is most wrong, it is unlikely to help closer in.

| City | Hidden behaviour | In the city | Usual belief |
|---|---|---|---|
| A | share of drivers who look again every five minutes | 10% | all |
| B | how much of the shown advice drivers take into account | 20% | all of it |
| C | how much a queue lowers a road's discharge | 30% | 10%, in doubt between 0 and 20% |
| D | priority of the largest road into a junction | 0.95 | equal shares |

- D needs a dial the predictor does not have. It gets one for this step, so that there is
  a truth to tell. Step 2's candidates would not have it.
- In C a jam's edge moves faster, and 357 of the 5,421 streets are too short
  for the engine's step of 5 s. They are made longer, by 11 m (median) and at
  most 24 m, in the city and in the planner's map alike. Measured drops reach
  about 20% ([E2b](e2b-sumo-capacity-drop.md)), so 30% exaggerates on purpose: a pass by C
  alone would have to be repeated at 20% before it counts.

**Controllers**, all on the same days with the same measurement noise:

1. doing nothing;
2. the reflex: the mixed rule of the [rule study](rule-study.md);
3. *usual belief*: the planner over that rule, without link closures (*open roads* there);
4. *truth*: the same planner with the city's value in all twelve of its guesses. Demand,
   incidents and all else stay as uncertain as for 3;
5. and 6., reported only: 3 and 4 without the rule underneath, to see
   whether the rule hides what the planner knows.

**Days.** All 27 training and 6 validation districts, 4 days each that no run has
used (days 64 to 67): 132 days per city, on UNsim. No held-out or reserve city. The
mixed rule was trained on 27 of these districts, which favours the reflex.

**First, is the truth true?** Told the whole day and the city's value, the predictor must foresee
UNsim's total time for *doing nothing* and for *the reflex* with a median error of
at most 2% each, and miss by less than the usual belief over both together (in B the two
beliefs agree on *doing nothing*, where no advice is shown). A city that fails
this is not judged: its planner was not told the truth.

**Pass**, per city; all four conditions:

| # | Condition |
|---|---|
| P1 | *truth* has at least 3% less total time than *usual belief* |
| P2 | the interval of that difference excludes zero. Four cities are four chances, so the interval is 98.75%, not 95% (districts and days resampled) |
| P3 | *truth* has no more total time than *the reflex* |
| P4 | leaving out any one district, *truth* still has less total time than *usual belief*. In the rule study one district made a gain that did not come back |

**Step 1 passes if at least one city passes.** If none does, understanding
cannot help this planner as it is, and steps 2 and 3 wait for a better one.

Expected: A passes, because advice pushes far fewer drivers than the planner thinks. B
is similar but weaker, since advice is then a poor lever for anybody. C and D
open: they change where queues grow, not what the levers do.
