# Can a city be learned from ordinary days?

**E7, a side question, 25 Dec 2026**, started on the project lead's word. In
[step 2](understanding-plan.md#14-step-2-learning-it-by-watching) Ripple learned a
city's behaviour from 24 days that contained random trials: advice on some links,
now and then a gate or a speed limit. A real city may not allow trials. This
study asks what is lost without them. It uses practice cities only: neither the
cities of the exams nor the reserve (Rotterdam, Lisbon, Taipei).

## 1. What can and cannot show itself

| Hidden behaviour | On a day when nothing is tried |
|---|---|
| Share of drivers who look again | shows whenever queues or incidents change the fastest way |
| Capacity drop | shows at every queue |
| Who goes first at a junction | shows wherever roads compete |
| How much of the advice drivers count | **cannot show: no advice is given.** Beliefs that differ only in this foresee the same, to the last digit (tested) |

So the fourth needs advice from somewhere. A city that uses Ripple gets it as part of
the work: the planner advises because it helps, not in order to learn.

## 2. What others found

Read on 25 Dec 2026; three searches, not a full review.

- **Compliance learned on duty.** Guo, Shen, Jiang and Yang (Nov 2026,
  [arXiv 2611.30719](https://arxiv.org/abs/2611.30719)) let a planner learn how far
  travellers comply from the routes they take after its normal recommendations, with
  no separate exploration; deliberate probing is left as future work. Simulated,
  one instance of 13 links and 12 routes.
- **Acting without exploring can be enough.** Bastani, Bayati and Khosravi (2017,
  [arXiv 1704.09011](https://arxiv.org/abs/1704.09011), abstract read) prove it for
  a simpler problem if what the learner meets varies enough by itself, and note
  that it may be worse in general.
- **Unplanned events as experiments.** Closures have been used to estimate how
  drivers re-route, among them the Warsaw bridge of Kucharski and Gentile
  ([plan, section 2](understanding-plan.md)). Here incidents do that work.
- **The known danger of learning on duty:** the planner acts on its own noisy
  measurements, so action and error go together, and an estimate that ignores this
  can be biased. The record on duty therefore holds the very measurements the
  planner acted on, errors included.

Nothing was found for a whole district with several behaviours hidden at once. Three
searches do not show that nothing exists.

## 3. Design

**Cities.** New ones that hide all four behaviours, drawn as in step 2.

**Three ways to learn,** equally many days each (24), by the learner that went on from
step 2 (*e*, without a neural network):

| | Days watched |
|---|---|
| *trials* | 24 days with random trials, as in step 2 |
| *ordinary* | the same 24 days, the same demand, incidents and measuring errors, but nothing is tried |
| *on duty* | the first 16 of the ordinary days; then 8 further ordinary days on which the planner works with what it has learned so far, and learns from what it did |

**What is unknown stays open.** The learner notices that no advice was shown and answers
"unknown". The planner then holds a different value for each day it guesses, spread over
the whole range, instead of one invented number.

**Referee.** The same planner, with each belief, drives the same new days near a jam, which no
run has used. Beside them: no control, the reflex, the usual belief and the truth.

Usual belief: with the doubt that suits it best, as in
[section 13](understanding-plan.md#13-the-test-near-a-jam-result-25-dec-2026). All learned beliefs and the truth: the planner that is sure of its physics.

## 4. What the design cities showed

Six validation districts (Prague, Toronto), on which the learner itself was designed. Exploration, no claim.

- **Learning on duty is not biased.** In 24 cities how much of the advice drivers count is read with a mean error of +0.01 on duty and
  0.00 with trials; it scatters more (0.08 against 0.04). In three of them, where few drivers look again, it is far off.
- **The record on duty is right:** told the truth, the predictor explains 8 days on duty as well as 8 ordinary ones (20 cities; misfit 20,600
  and 22,600). Measured afresh, with errors the planner did not act on, the reading scatters about half as much (0.06 against 0.11) around the same mean.
- **Foresight** (vehicles misplaced 30 minutes ahead, 24 cities): trials 23.5%, ordinary 25.8%, on duty 28.4%. On duty against trials
  +4.9 points [+1.6, +8.3]; on duty against ordinary +2.6 [−1.4, +6.5].
- **The unknown advice:** spread over the range, set to 1 or set to 0.5, the planner did equally well (12 days). The spread stays,
  because it invents nothing.
- One of the 12 days locked up under some planners and decided every total. So the test needs many days, and a mark that is an interval.

## 5. The test, fixed before it runs

*Written and committed before the run, 25 Dec 2026.* The 27 training districts, two new cities each (54), up to four new days near a jam in each,
found by the same screen as before. The learner was not designed on these districts, though step 3 was rehearsed there on other cities and days. Run once:
`python -m experiments.ordinary_days --split train --each 2 --seed 58 --record`.

Total time over all days; 95% intervals by resampling districts. Judged for **on duty** first, the way a city would use it, and then for **ordinary**.

| # | Condition | Pass |
|---|---|---|
| W1 | The learning still helps | less total time than with the usual belief, interval excluding zero |
| W2 | Little is lost without trials | against *trials*, the upper end of the interval is at most +5%: half of the 10% that learning gained in [mixed cities](understanding-plan.md#several-behaviours-hidden-at-once). Also at most +5% in total without the five largest differences, so that one unlucky day under either decides nothing |
| W3 | No new harm | days over 10% worse than no control: at most as many as with *trials*, plus 2% of the days |

**All three are needed,** for each way by itself. Flow decides, because understanding is judged by the flow it improves. Reading back is reported with the mark of
step 2 (rank correlation 0.8 for the share, the advice and the drop; the right of way at most 0.1 below *trials*) but does not decide.

| Outcome | What follows |
|---|---|
| both pass | trials are not needed; even the advice can stay unknown at first |
| only *on duty* passes | a city can start from ordinary days, but Ripple has to go on learning at work |
| only *ordinary* passes | learning at work does harm; find out why before it is used |
| neither passes | trials stay part of the method, or more days are needed; that would be a new test |

Reported without a condition: the truth, the reflex, foresight and the median day.
**Whatever the result, it is about one simulator** whose rules the predictor shares, not about real roads.

## 6. Result (25 Dec 2026, 17:18)

54 cities, 193 days near a jam in 27 districts, run once from commit a7fad7a, 8,174 s
([record](../results/understanding/ordinary_days_train.json)). **On duty: passed. Ordinary days alone: not passed.** Totals and intervals were
recomputed from the stored rows with separate code and agree.

| # | On duty | | Ordinary | |
|---|---|---|---|---|
| W1, against the usual belief | **−17.6%** [−28.4, −6.6] | met | −9.0% [−21.8, +5.3] | **not met** |
| W2, against *trials* | **−6.4%** [−12.3, −1.0]; −0.5% without the five largest differences | met | +3.4% [−4.6, +13.2]; +4.4% without them | **not met** |
| W3, days over 10% worse than no control (*trials*: 5) | 2 | met | 8 | met |

| Planner acts on | Total time against no control | 95% interval | Days over 10% worse |
|---|---|---|---|
| the reflex, no planner | −13.8% | −21.3 to −4.2% | 9 |
| the usual belief | −17.7% | −23.8 to −10.5% | 7 |
| *ordinary* | −25.1% | −36.0 to −13.2% | 8 |
| *trials* | −27.6% | −37.7 to −16.2% | 5 |
| ***on duty*** | **−32.2%** | −42.5 to −21.6% | **2** |
| the truth | −32.4% | −45.2 to −19.9% | 4 |

By the table of section 5: **a city can start from ordinary days, but Ripple has to go on learning at work.** Deliberate trials are not needed.

**What must not be read into it**

- *Not that duty teaches better than trials.* That lead comes from five days; without them the two are equal (−0.5%), and so is the median day (0.0%).
- *Trials themselves would not have met W1 here:* −12.0% [−23.3, +0.7] against the usual belief. A few days that lock up decide the totals; one of them
  ruins even the planner told the truth (Singapore-Orchard).
- *Not that ordinary days teach nothing:* the point estimate is a gain. It is not certain enough, and the loss against trials may be too large.

**Read back** (rank correlation; mark 0.8, the right of way at most 0.1 below *trials*)

| | Trials | Ordinary | On duty |
|---|---|---|---|
| Share who look again | 0.96 | **0.68**, not met | 0.96 |
| Advice counted | 0.88 | unknown | **0.70**, not met |
| Capacity drop | 0.88 | 0.85 | 0.88 |
| Right of way | 0.76 | 0.65, not met | 0.72 |
| Vehicles misplaced 30 minutes ahead (usual 51.3%, truth 19.5%) | 27.1% | 30.1% | 26.5% |

**Looked at afterwards, no test.** Section 1 expected the share of drivers who look again to show itself on ordinary days. Often it does not: in 14 of 54
cities it is misread by more than a factor of 1.65, against 5 with trials and 4 on duty. A likely reason is that few ordinary events change the fastest way, while
advice does so every day. Whether this misreading causes the loss of flow is not shown: the loss is no larger in those 14 cities.
On duty the advice is read too high by 0.08 on average (trials 0.04; the design cities had shown +0.01), and in some cities it is far off.

**Limits.** One simulator whose rules the predictor shares; every road is measured; 24 days; the planner on duty was already allowed to act. Records of real
traffic hold ordinary days, or days under a city's own control, and never this planner at work. What can be learned from them alone is the weaker case here.
