# E7: does understanding a city, learned by watching it, improve its flow?

**Date:** 24 Dec 2026. **Status:** step 1 approved by the project lead the same
day; its runs and pass marks are in [section 7](#7-step-1-exact-runs-and-pass-marks),
fixed before it ran. **Step 1 ran the same day and is not passed**: no city met all
four conditions ([section 8](#8-step-1-results-24-dec-2026)). The question
was asked again on new days, over all cities together, and is **not passed** either
([section 10](#10-step-1b-results-25-dec-2026)). The planner was then repaired on used days
([section 11](#11-repairing-the-planner)) and asked a third time, on 680 unused days near
a jam: **passed**, told the truth it has 15.3% less total time than with its usual belief
([section 13](#13-the-test-near-a-jam-result-25-dec-2026)). **Step 2**, learning a city's behaviour by
watching it, was examined on 108 unseen cities and is **not passed**: it halves the error of foresight and meets
three of four conditions, but how firmly the largest road goes first can only be read back coarsely
([section 14](#14-step-2-learning-it-by-watching)). An exploration of **step 3** on used days: acting on what it
learned, the planner has 14.0% less total time than with the usual belief, 92% of the way to the truth
([section 15](#15-step-3-rehearsed-on-used-days-an-exploration)). Step 3's own exam, on sealed cities, has not run.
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

Read as search summaries when this was written; the main ones have since been read in full
([notes, 25 Dec 2026](understanding-literature.md)). Step 1 contains no learning and does not lean on them.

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

## 8. Step 1: results (24 Dec 2026)

Run once, as declared: 132 days per city, 792 runs each
([results](../results/understanding/), [script](../experiments/understanding.py)). All four
files come from the same source; three are marked "dirty" only because
the earlier cities' result files were not committed yet.

**Step 1 is not passed.** The truth was told in all four cities (median errors 0.1 to 0.8%),
so all four are judged, and none meets all four conditions.

| City | *Truth* against *usual belief* | 98.75% interval | *Truth* against *the reflex* | Least gain without one district | P1 | P2 | P3 | P4 |
|---|---|---|---|---|---|---|---|---|
| A, few look again | −19.6% | −40.4 to +1.9% | −15.7% | −11.7% | met | **not** | met | met |
| B, advice hardly followed | +0.1% | −3.2 to +4.0% | −8.9% | +0.8% | **not** | **not** | met | **not** |
| C, strong capacity drop | −1.2% | −7.6 to +5.7% | −11.1% | +0.3% | **not** | **not** | met | **not** |
| D, largest road goes first | −10.0% | −24.7 to +0.9% | −4.2% | −4.8% | met | **not** | met | met |

Total time against doing nothing, 95% intervals:

| City | Reflex | Usual belief | Truth | Usual belief, no rule | Truth, no rule |
|---|---|---|---|---|---|
| A | −0.0% [−14.9, +21.6] | +4.8% [−12.1, +34.5] | −15.8% [−26.6, −6.0] | −2.0% [−10.8, +8.5] | −7.1% [−13.7, −1.9] |
| B | −15.1% [−28.2, −3.8] | −22.7% [−34.8, −10.0] | −22.6% [−34.5, −10.1] | −16.4% [−25.3, −6.1] | −19.0% [−30.8, −7.2] |
| C | −16.1% [−29.6, −2.0] | −24.5% [−36.3, −13.2] | −25.4% [−36.7, −14.3] | −18.4% [−30.1, −8.5] | −22.1% [−33.0, −12.2] |
| D | −9.5% [−18.9, −1.0] | −3.6% [−11.8, +4.8] | −13.3% [−21.4, −6.0] | −7.0% [−13.1, −0.6] | −10.8% [−19.1, −4.1] |

Without the rule underneath (reported only), the truth has 3 to 5% less total time than the
usual belief in every city; none of the four intervals excludes zero. The rule does not
hide a larger gain.

**Against what was expected.** A was expected to pass and misses P2. B was
expected to be a weaker A and shows nothing. C and D were open.

### Seen afterwards, not declared

These describe the same days that suggested them, so they are clues, not results.

- **Knowing helps by avoiding the planner's own disasters.** The median day differs
  by nothing in any city. In A and D the usual belief sometimes makes a day far worse
  than no control at all (one day in Berlin-Charlottenburg: 984 veh-h without control,
  4,816 with the usual belief, 964 with the truth). Days more than 10% worse than no control: A 7
  with the usual belief and 3 with the truth, D 5 and 2, B 0 and 1, C 1 and 2.
- **It rests on few days.** Without the five days that differ most, the gain is 5.4% in A
  and gone in D (+0.4%).
- **A wrong belief is not always a costly one.** In C the usual belief misses
  the total time by about 20% (median), and its plans are as good as those made with the truth.
- **All four cities together:** −8.5%, 95% interval −17.0 to −1.7%. This was not the
  declared test and does not change the verdict.
- **The test was weak for gains of this kind.** If A's gain is as large as measured, a repeat of the
  same size (at 97.5%) would find it about one time in three, and D's less than one time in ten.

### What follows

By the declared rule, steps 2 and 3 wait. What the numbers cannot say is whether
understanding does not help this planner, or helps on rare bad days that 132 days are
too few to show. Two ways on, both for the project lead to decide:

1. **Ask again on new days**, one question over all four cities together, with the pass
   marks fixed first. A pass would be new evidence; this run would stay on record as
   not passed. If the joint gain is as large as measured here, eight new days per district
   and city would show it in about 97% of repeats; it is probably smaller, since the
   question was picked after seeing these numbers.
2. **Rework the planner first**, starting from the days it makes far worse than no control.

## 9. Step 1b: the question asked again on new days

*Written 24 Dec 2026 after step 1 and before its code and any run of it. Approved by the
project lead the same day. Step 1 stays on record as not passed, whatever comes out here.*

**Question.** Over the four cities together, does a planner that knows how each one
behaves make better traffic than the same planner with its usual belief? Step 1
suggested this question, so its days are not used again and are not pooled
with the new ones.

**The same as in step 1:** the four cities and their values, the 33 training and validation
districts, UNsim, the planner, its rule, the noise. Nothing in the planner or the
predictor is changed in between.

**Different:**

- **Days 68 to 75**, eight per district instead of four, which no run has used:
  264 days per city, 1,056 in all.
- **Four controllers:** nothing, the reflex, *usual belief*, *truth*. The two without
  the rule are dropped; they gave their answer, and it halves the time.
- **One verdict**, not four, so the interval is the ordinary 95%. The total time is added up over
  the cities. Districts are resampled, then their days, and a drawn
  day counts in all four cities at once, because the same district and the
  same demand are not independent evidence.

**Is the truth true?** As in step 1, per city. A city that fails is left out of the sums; with
fewer than three left there is no verdict.

**Pass**; all four conditions, over the cities together:

| # | Condition |
|---|---|
| Q1 | *truth* has at least 3% less total time than *usual belief* |
| Q2 | the 95% interval of that difference excludes zero |
| Q3 | *truth* has no more total time than *the reflex* |
| Q4 | leaving out any one district, and leaving out any one city, *truth* still has less total time than *usual belief* |

Reported as well, without a mark: each city by itself, the three cities without C (whose
drop of 30% is stronger than measured ones), the median day, and the days made more than 10%
worse than no control.

**What each answer means, fixed now:**

- **Pass:** knowing how a city behaves improves its flow, for this planner in UNsim's
  worlds of these four kinds. Step 2, learning it by watching, is then worth proposing in detail.
- **Not passed:** the planner is reworked before any learning. The question is not put a
  third time to this planner.

Expected: a pass with a smaller gain than step 1's −8.5%, perhaps −4 to −6%, since the
question was picked for looking good there. Q4 is the likeliest to fail, because A carried most of it.

## 10. Step 1b: results (25 Dec 2026)

Run once, as declared: 264 days per city, 1,056 in all, 4,224 runs from one code version
([results](../results/understanding/step1b.json)). The truth was true in all four
cities (median errors 0.1 to 0.4%), so all four count.

**Step 1b is not passed.** Three of the four conditions are met, Q2 is not.

| # | Condition | Result | |
|---|---|---|---|
| Q1 | at least 3% less total time than *usual belief* | −3.6% | met |
| Q2 | 95% interval excludes zero | −7.8 to +0.7% | **not met** |
| Q3 | no more than *the reflex* | −5.8% [−10.7, −0.8] | met |
| Q4 | holds without any one district, any one city | −2.8% without Chicago Loop; −1.2% without A | met |

Per city, reported without a mark (98.75% intervals), beside step 1:

| City | Step 1 | Step 1b |
|---|---|---|
| A, few look again | −19.6% [−40.4, +1.9] | −9.4% [−26.2, +8.3] |
| B, advice hardly followed | +0.1% [−3.2, +4.0] | −3.9% [−13.3, −0.4] |
| C, strong capacity drop | −1.2% [−7.6, +5.7] | −0.1% [−2.4, +2.2] |
| D, largest road goes first | −10.0% [−24.7, +0.9] | +0.2% [−2.2, +2.8] |

- Against no control, all cities together: reflex −10.8%, usual belief −12.9%, truth −16.0%.
- Without C: −4.8% [−10.5, +0.9]. The median day differs by nothing in every city.
- Days more than 10% worse than no control, usual belief and truth: A 8 and 0, B 0 and 0,
  C 1 and 8, D 1 and 0. The reflex alone has 69 over all cities.

**What came back and what did not.** In A the planner with the wrong belief again ruins some days
(one takes 5.5 times as long as without control) and the truth prevents it: its worst day is 2% over.
D's gain did not come back; in step 1 it was chance or a few odd days. In C the truth
even has more bad days than the wrong belief.

**Against what was expected:** a pass at −4 to −6% was expected. The gain is a little smaller
and the days vary more than step 1 suggested.

### Seen afterwards, not declared

- **There is something left to win.** Taking, with hindsight, the best of the four controllers each
  day gives −19.0% against no control; the truth reaches −16.0%. On 58 of the 1,056 days
  the truth is more than 10% above that best, and these hold most of the gap in A, C and D.
- **The truth sometimes loses days that the wrong belief wins.** One day in Toronto-Downtown,
  city A: 6,548 veh-h without control, 1,319 with the usual belief, 3,334 with the truth, and 897 with
  the reflex. *Corrected 25 Dec 2026: this said that the predictor is nearly exact on that day. It is for no
  control (6,497 foreseen), not for the reflex (3,430 foreseen, 897 real).*
- **It hesitates at the edge.** Six bad days were replayed with the planner's own estimates written out
  (`Supervisor.decide`), four of them with the truth. In Toronto it foresaw a median 5,638 veh-h without control ten
  minutes in, and had a plan that saves 3,116 on average over its twelve guessed
  days. It held, because a plan must also gain in its worst quarter of guesses, and there this one lost
  785. Four such holds in a row later, the best plan was worth 205. Days in London City (A)
  and Tokyo-Shibuya (D) went the same way; one in London City (C) did not: there it acted.
- **Holding goes with losing.** The planner with the truth held in at least three of its first six
  decisions on 37 of the 58 lost days, and on 26 of the 192 days where control mattered and it did not
  lose. This is a link, not yet a cause: hard days may bring both.
- **The wrong belief fails the other way, by confidence.** On its two worst days in A, all or nearly all guesses
  agreed that the plans help, and it went on for over an hour while the promised gains did not come. It never
  compares what it promised with what happened.

### What follows

As fixed before the run: the planner is reworked before any learning, and this
question is not put to it a third time. The two runs do not show that understanding is
useless. They show that this planner turns it into flow too weakly and too
unevenly to be the judge of what a learned belief is worth. How it should be reworked needs its own plan, and the
project lead's word.

## 11. Repairing the planner

*Written 25 Dec 2026, before any repair below was run. The project lead asked for a look at the days that
tell most, for engineering traps, for their repair, and for a next test on abnormal days first.*

**Days at the edge.** Almost all differences between controllers fall on days near a jam. Such a day is
found before any planner drives it: the predictor, told all, is run without control and with the reflex, with 0, 10 and 20%
more demand, and the day counts if the largest of the six total times is more than twice the free-flow
time. Of the 1,584 days of steps 1 and 1b this keeps 697 (44%). They hold 97% of all difference between
*truth* and *usual belief*, and 22 of the 23 days that the planner with the usual belief made more
than 10% worse than no control. Jammed days alone would miss some of those: several were calm until the planner
acted. The threshold was chosen on these used days.

**Traps found by reading the code:**

1. **A bug: the rule's memory.** The reflex remembers the advice it showed last. At each decision the predictor
   started it with none, so the planner compared plans with a reflex that was not the one running.
   Repaired in `world_fast.c`, with a test that fails without the repair. It is in every run of E4, the
   rule study and steps 1 and 1b that plans over the rule.
2. **Waiting was free.** A plan had to gain, against doing nothing, also in its worst quarter
   of guesses; doing nothing had to prove nothing. Near a jam it is the dangerous choice. Requiring
   improvement over a baseline in the worst case is known to keep the baseline too often
   ([Petrik et al., 2016](https://arxiv.org/abs/1607.03842), read as a search summary). Repair to try: every plan, nothing included, is
   judged by its own cost, half mean, half worst quarter, and what runs now goes on unless another
   is better by the margin.
3. **The truth was told with much doubt around it.** Eleven of the twelve guesses put street capacities off by
   20% and drivers' view of travel times off by 40%, at random per street. The city has
   neither error. It was meant for other simulators. Repair to try: no such doubt, for both beliefs.
4. **The search and the decision ask different things.** The search looks at three guesses, the decision at
   twelve. Repair to try: six in the search.

**How one is chosen.** 100 used edge days, 25 per city, drawn at random and not by result. The repair with
the least total time **with the truth** is taken; a simpler one is preferred within 0.5%. The planner with the usual belief is
not run until the choice is made, so that the choice cannot favour the gap that the next test
measures. The chosen one is then checked on 100 used days that are not at the edge: it may
not have more than 1% more total time than the planner before.

These are days already seen, so nothing here is a result about understanding.

### What the repairs do (25 Dec 2026)

100 used days near a jam, total time against no control
([truth](../results/understanding/edge_traps.json), [usual belief](../results/understanding/edge_traps_usual_belief.json)).
Before the repairs: truth −23.9%, usual belief −10.4%, reflex −5.0%.

| Repair | Truth | Usual belief |
|---|---|---|
| the rule's memory (in all below) | −23.9% | −9.6% |
| waiting counts as a risk | −25.7% | **−10.7%** |
| no doubt about the physics | −28.1% | −4.3% |
| both | **−28.5%** | −7.1% |
| waiting counts, six guesses in the search | −25.5% | not run |

- **For the truth: both.** 6.1% [2.7, 9.6] less total time than before. On 100 calm used days it has 1.8%
  less, so it does no harm there ([results](../results/understanding/edge_calm.json)).
- **For the usual belief: waiting counts, doubt stays.** Doubt helps who is wrong and hampers who is
  right. The choice for the truth was made before the usual belief was run.
- The bug in the rule's memory was real and cost nothing measurable.

## 12. The test near a jam

*Written 25 Dec 2026, about 02:50, before its run; approved by the project lead the same night.*

**Question.** On days near a jam, does a planner that knows how the city behaves make better traffic
than the same planner with its usual belief?

This is the third time a question of this kind is asked (sections 7 and 9). What is new is the planner,
repaired on used days, and the choice of days. Whatever comes out, the first two answers stay.

- **Days:** the screened ones (section 11) among days 76 to 87, which no planner has driven: 157, 145, 238 and 140
  in cities A to D, 680 in all. The screened ones among days 88 to 99, 725, stay sealed for one last
  run, should this one not pass.
- **Controllers:** nothing, the reflex, and the planner over the reflex with *the truth* and with *the usual belief*,
  each in the version that is best for it.
- **Everything else as in section 9:** cities, districts, UNsim, noise, levers. Is the truth true?
  Judged per city on these days, with the same limits; at least three cities must remain.
- **Interval:** districts are resampled, then their days; a drawn day counts in every city where it is near a
  jam. 95%.

**Pass**, all four, over the cities together: Q1 to Q4 as in section 9 (at least 3% less total time
than *usual belief*; interval excludes zero; no more than *the reflex*; holds without any one district and without
any one city).

**What a pass would and would not say.** It would say that knowing a city's behaviour improves its flow when a jam is
near, in UNsim's worlds, for this planner. It says nothing of ordinary days, on which section 10 found no
difference, nor of learning: the planner is told. Calm days are run afterwards as a check for harm.

Expected: a pass, with a gain between 8 and 20%. City A will show the most.

## 13. The test near a jam: result (25 Dec 2026)

Run once, as declared: 680 days, 2,720 runs, one code version ([results](../results/understanding/real_half1.json),
[script](../experiments/understanding_real.py)). The truth was true in all four cities (median errors 0.2 to 1.4%).

**Passed**, all four conditions.

| # | Condition | Result | |
|---|---|---|---|
| Q1 | at least 3% less total time than *usual belief* | **−15.3%** | met |
| Q2 | 95% interval excludes zero | −23.5 to −7.4% | met |
| Q3 | no more than *the reflex* | −19.6% [−26.1, −12.8] | met |
| Q4 | holds without any one district, any one city | −12.3% without Berlin-Charlottenburg; −7.7% without A | met |

| City | Days | Reflex | Usual belief | Truth | Truth against usual belief |
|---|---|---|---|---|---|
| A, few look again | 157 | −7.6% | −1.0% | −33.5% | −32.8% |
| B, advice hardly followed | 145 | −27.0% | −34.0% | −36.6% | −4.0% |
| C, strong capacity drop | 238 | −20.2% | −28.7% | −36.4% | −10.7% |
| D, largest road goes first | 140 | −8.2% | −14.9% | −19.8% | −5.7% |
| **All** (against no control) | 680 | −16.5% | −20.8% | **−32.9%** | **−15.3%** |

- Days made more than 10% worse than no control: reflex 70, usual belief 44, truth 8.
- Recomputed from the stored rows with separate code: the same total; no day was used before. 32 of 33 districts
  gain; Toronto-Downtown loses (+22%), mostly by one day on which the truth drove 3,098 veh-h, the usual belief 958
  and no control 5,663.
- **The gain is no longer in a few days only.** The median day gains 2.5%, and the truth is better by over 1% on
  423 days and worse on 95. Without the five largest differences the gain is 11.5%, without the hundred
  largest 3.7%.

**What it says.** Near a jam, knowing how a city behaves improves its flow, for this planner, in UNsim's worlds of these four
kinds. It is the third time the question was asked. The first two planners could not show it, and these answers
stand. The change came from repairs settled on used days, and the pass from days nobody had driven.

**What it does not say.** Nothing of ordinary days, of other simulators, of real roads, or of learning: here the planner is *told*.

### Two checks, fixed before they ran

1. **Is it the knowledge or the settings?** The two planners differ also in their version (doubt or not). On 200 of the
   680 days, 50 per city drawn at random, each belief is driven with the other's version. If it is the
   knowledge, the truth beats the usual belief also **with equal settings, both ways round**: at least 3% less total time
   each. If only one way round holds, the result is one of knowledge and settings together and is reported so.
2. **Calm days.** 200 of the screened days of the same dates that are *not* near a jam, 50 per city. No harm: the
   truth has at most 0.5% more total time than no control and at most 1% more than the usual belief.

**Result of check 1: it is the knowledge** ([record](../results/understanding/real_crossed.json)). On the 200 days, truth against usual
belief:

| Both planners with | Total time | 95% interval |
|---|---|---|
| the version of the usual belief (with doubt) | **−9.1%** | −17.9 to −1.5% |
| the version of the truth (without doubt) | **−12.0%** | −21.1 to −3.3% |
| each its own, as in the test | −12.4% | −22.8 to −2.1% |

The versions themselves make no clear difference: dropping the doubt changes the usual belief by −0.5% [−12.5, +10.3], keeping it
changes the truth by +3.8% [−1.7, +10.7].

**Result of check 2: no harm on calm days, and a small gain** ([record](../results/understanding/real_calm.json)). 200 calm days:

| Total time | Against no control | 95% interval | Days over 10% worse than no control |
|---|---|---|---|
| Reflex | −1.5% | −3.8 to +0.8% | 8 |
| Usual belief | −2.5% | −4.6 to −0.4% | 5 |
| **Truth** | **−4.5%** | −6.4 to −2.5% | **0** |

At most +0.5% against no control was asked, and at most +1% against the usual belief (−2.0% [−3.2, −1.0]). The gain was not a condition
set beforehand, so it is an observation, not a passed test.

## 14. Step 2: learning it by watching

*Written and committed before the exam ran (25 Dec 2026). Everything below was settled on imagined cities and on the validation
districts (Prague, Toronto); what was tried on the way is in the [log](overnight-2026-12-25.md), decisions 7 to 16.
Code: [`watching.py`](../ripple_lab/watching.py), [`learned_belief.py`](../ripple_lab/learned_belief.py),
[experiment](../experiments/watching.py).*

**The city.** Four behaviours at once, each the usual one in a quarter of the cities, else drawn from its range: the share of drivers
who look again (0.1 to 1), how much of the advice they count (0 to 1), the capacity drop (0 to 0.3), how firmly the largest road
goes first (0.5, equal, to 0.95). At 55% of the junctions where roads compete, the largest road is a tie that the engine breaks in its own way,
so who goes first there can only be found by watching.

**What is seen.** 24 days with random trials (advice, a gate or a speed limit). Every five minutes, with noise: vehicles on every link (10%),
vehicles that left it and that arrived (5%), vehicles waiting to enter. Not seen: each day's own trip pattern, or anything that is hidden.

**Changed from the draft in section 4,** with the reason:

- *Whole days instead of the last 30 minutes.* Behaviour belongs to a city and stays; and the decisions that matter near a jam fall in
  the first half hour, before 30 minutes have been watched.
- *A fifth candidate, e.* See below.

**Candidates.**

| | Belief | How it is formed |
|---|---|---|
| a | *usual* | nothing learned |
| b | *replayed* | the three dials (share, advice, drop) that replay the watched days best, by search. It has no dial for the junctions |
| c | *named* | networks that read the record and name the dials; they were told the answers in 1,050 imagined cities |
| d | *network* | two small networks choose the dials and, at every junction, who goes first and how firmly: the choice they expect to be least wrong on later days. They learned that in the same imagined cities from their own prediction errors, and were never told what was hidden |
| e | *watched* | the same choices without a network: what foresees the watched days best, 5 and 30 minutes ahead; at a junction, a road goes first if the evidence holds from day to day (mean plus one standard error below zero). Dials, junctions, then both again |
| | *truth* | told |

e learns too, and only from its prediction errors, but it does so in the city itself and without a neural network. On 48 validation cities it was
clearly ahead: 28.7% of the vehicles misplaced, against 34.1% for d, 37.3% for b, 41.1% for c, 56.0% for a and 18.7% for the truth. **So
e is the candidate that goes on to step 3 if it passes; d is judged by the same conditions and reported beside it.** If d fails and e passes, the
answer of section 4 holds: understanding by calibration works, and a neural network is not needed for it.

**Exam.** UNsim, the nine districts of Hong Kong, Utrecht and Rome, 12 cities each with their own hidden behaviours: 108 cities, once. On
six other days of each, starting from the measurements at minutes 10, 20 and 30, every belief foresees the vehicles on every link 30 minutes
later. Demand, trip pattern and actions of these days are told to all alike, so that only the belief differs. Measure: the share of all vehicles
that is misplaced, at most all of them; days with fewer than 50 vehicles at that time do not count. Mean over cities; 95% intervals by
resampling districts, then their cities.

| # | Condition | Pass |
|---|---|---|
| L1 | It foresees better than the usual belief | at least 20% fewer vehicles misplaced than *a*, interval excluding zero |
| L2 | It loses nothing where replaying has all the dials it needs | in cities with equal rights, at most 5% more than *b* |
| L3 | It is better where replaying has no dial | in cities where the largest road goes first with 0.7 or more, fewer than *b*, interval excluding zero |
| L4 | What was hidden can be read back | rank correlation of at least 0.8 with the hidden value, for each of the four. For the right of way: how much more firmly the belief lets the largest roads go first than the others (mean logarithm) |

**All four are needed.** Reported without a condition: *c*, the truth, and e after only 4, 8 and 16 days. Whatever the result, it says nothing yet
about the flow of traffic: that is step 3.

### Result (25 Dec 2026, 07:37)

108 cities, run once from commit 9c50856 ([record](../results/understanding/watching_held-out.json)). **Not passed: three of the four conditions are
met, the fourth is not.** The candidate without networks (e) and the one with them (d) fail at the same place.

| # | Condition | e, *watched* | | d, *network* | |
|---|---|---|---|---|---|
| L1 | at least 20% fewer misplaced than the usual belief | **−50.4%** [−58.6, −42.5] | met | −43.9% [−51.2, −36.5] | met |
| L2 | equal rights (29 cities): at most +5% against *b* | −0.8% | met | −1.5% | met |
| L3 | largest road well first (45 cities): fewer than *b* | −35.6% [−49.6, −21.8] | met | −21.1% [−34.9, −10.9] | met |
| L4 | read back, rank correlation at least 0.8: share, advice, drop, **right of way** | 0.98, 0.86, 0.89, **0.64** | **not met** | 0.97, 0.80, 0.85, **0.60** | **not met** |

| Vehicles misplaced 30 minutes ahead | |
|---|---|
| *a*, usual belief | 47.3% |
| *c*, named by networks that were told the answers | 36.1% |
| *b*, the three dials replayed | 30.9% |
| *d*, networks that learned from their own errors | 26.5% |
| ***e*, watched**: 4, 8, 16, **24 days** | 31.9%, 28.7%, 24.5%, **23.4%** |
| *truth* | 16.2% |

**What it says.** A city's behaviour can be learned by watching it, well enough to halve the error of foresight in cities never seen: better than
the usual belief in 100 of 108. The neural networks are not needed for it (they are 13% worse than e [0, +29]).

**What failed.** From the learned belief one can tell *whether* the largest roads clearly go first (mean lead 0.28 where they do with 0.7 or more, 0.03
where rights are equal), but not *how firmly*; a mild priority, below 0.6, looks like none (0.02). The reading was still
improving with every day watched: 0.19, 0.45, 0.54, 0.64 after 4, 8, 16 and 24 days. (Looked at after the exam.)

By section 4 and the conditions above, step 2 is not passed, and step 3 does not get its exam on this. *Two things to know, added after the exam.* Incidents (a road that loses capacity) are seen, on the watched days and on the others, by every candidate
alike. And a city with a strong capacity drop has its very shortest links made a little longer, because the engine's step needs it; the learner works with
the lengths of the city as it is, and nothing points it to them. Apart from that, what the learner is given is identical whether a city hides something or
not (tested).

Whether to repeat step 2 with more days watched, or to accept a belief
that foresees well but reads one of four behaviours only coarsely, is the project lead's decision.

**For that decision** (looked at afterwards, 48 new cities on the validation districts, not the exam's): rank correlation of the right of way after 12, 24, 48 and
72 days watched 0.71, 0.84, 0.90, 0.88; vehicles misplaced 31.2%, 28.1%, 26.5%, 27.0%. Twice the days help, more do not. The exam's cities
are harder to read (0.64 at 24 days), so 48 days need not be enough for 0.8 there.

## 15. Step 3, rehearsed on used days (an exploration)

*25 Dec 2026, 07:38 to 09:29. Step 2 is not passed, so this is **not** step 3's exam and counts as no pass, whatever it shows. What is compared was
fixed before the run ([log](overnight-2026-12-25.md), decision 19). Records: [validation](../results/understanding/learned_validation.json),
[training](../results/understanding/learned_train.json) districts; [script](../experiments/understanding_learned.py).*

The 680 days near a jam of section 13, whose planner was settled before those days were first driven. Every city (A to D in 33 districts) is
watched for 24 other days, the belief is formed by candidate e, and the planner acts on it. As the wrong understanding, it acts on
the belief learned in the same streets when they hid something else.

| Planner acts on | Total time against no control | 95% interval | Days over 10% worse than no control |
|---|---|---|---|
| the reflex, no planner | −16.5% | | 70 |
| the usual belief | −20.8% | −33.5 to −7.8% | 44 |
| **what it learned by watching** | **−31.9%** | −43.5 to −20.9% | **8** |
| the truth | −32.9% | −44.2 to −21.6% | 8 |
| what it learned where something else was hidden | −3.9% | −16.3 to +11.0% | 111 |

Read by the conditions of section 4:

| # | | Here |
|---|---|---|
| U1 | Learned understanding against the usual belief | **−14.0%** [−22.2, −5.5] |
| U2 | Share of the way from the usual belief to the truth | **92%** [62, 106]; at least half was asked |
| U3 | Against the reflex alone | **−18.4%** [−24.6, −11.1], and 8 ruined days instead of 70 |
| U4 | With the wrong understanding the gain is gone | it is worse than the usual belief: +21.3% [+12.6, +31.4] |

| City | Learned against usual belief | Truth against usual belief | Learned: median belief (hidden value) |
|---|---|---|---|
| A, few look again | −29.2% | −32.8% | share 0.10 (0.10) |
| B, advice hardly followed | −3.5% | −4.0% | advice 0.20 (0.20) |
| C, strong capacity drop | −9.8% | −10.7% | drop 0.29 (0.30) |
| D, largest road goes first | −7.0% | −5.7% | junction by junction |

- **All four would be met.** The planner drives better *because* its understanding is right: the same method with the same confidence, but learned in
  the wrong city, ruins 111 days.
- The condition that step 2 failed, reading *how firmly* the largest road goes first, does not matter for the flow in D: the coarse belief
  serves as well as the truth (−1.4%).
- Without the five largest differences the gain over the usual belief is 12.0%, without the hundred largest 3.5%; the median day gains 2.4%. 31 of 33 districts
  gain. Two lose: London-Brixton (+8%) and Toronto-Downtown (+58%, by two days that lock up;
  on one of them the planner told the truth does badly as well). Both hang on the
  planner's own random guesses: with the same belief and other guesses, six runs of seven go well on the second day (873 to 1,032 veh-h, one
  3,595); on the first, even the truth gives anything from 999 to 3,098. On such days a right understanding does not yet protect from an unlucky plan.
- Recomputed from the stored rows with separate code: the same totals.

**What it does not show.** The days had been driven before, though nothing was tuned on them afterwards. Each city hides one behaviour, not
several (tried at the end of this section). Predictor and engine are of one family, so what is hidden is always something the predictor can express. And there is no claim about other
simulators or real roads. The proof the plan asks for is still the sealed one: Rotterdam, Lisbon, Taipei.

### A check on calm days, fixed before it ran

The 200 calm days of section 13, with the beliefs learned above. No harm: at most 0.5% more total time than no control and at most 1% more than
the usual belief.

**Result: no harm** ([record](../results/understanding/learned_calm.json)). 4.4% less total time than no control [−6.3, −2.5], 2.0% less than the usual belief
[−3.1, −1.0], the same as the truth (+0.04%); no day more than 10% worse than no control.

### Several behaviours hidden at once

24 new cities on the six validation districts, all four behaviours drawn at random, 24 days watched, four new days near a jam in each
([record](../results/understanding/learned_mixed.json); fixed before it ran, log decision 26). 96 days:

| Planner acts on | Against no control | Days over 10% worse than no control |
|---|---|---|
| the reflex, no planner | −18.6% [−31.9, −1.3] | 9 |
| the usual belief | −23.4% [−34.7, −8.5] | 3 |
| **what it learned by watching** | **−31.0%** [−37.8, −20.5] | 1 |
| the truth | −31.9% [−39.8, −20.5] | 3 |

Learned against usual belief: **−10.0%** [−18.7, −2.9], 90% of the way to the truth; the median day gains 2.4%, and 4.8% remains without the five
largest differences. So the exploration above does not hang on cities that hide a single thing. The limits: six districts of two cities, on which the learner was
designed, and still one simulator.
