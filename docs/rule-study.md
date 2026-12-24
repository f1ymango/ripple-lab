# What did the learned local rule learn?

**Phase 3 question (L4), 24 Dec 2026.** Not on the Phase 2 checklist; started
with the project lead's word after E4. [E4](e4-supervisor.md) found that most
of the supervisor's gain comes from one learned rule: 194 weights, shared by
every link of every city, that turn eight measurements at a link into route
advice. This study asks three things:

1. Can a person read what it does? Is there a formula of one or two numbers
   that does the same?
2. Does it hold when drivers behave differently from the simulators' default?
3. Does a rule trained with many kinds of drivers hold better?

Sections 1 to 3 were written before the held-out runs of section 4.

## 1. The drivers were the weak point

In E3 and E4 every driver looks at the present travel times every five minutes
and all of them take the fastest way at that moment, on UNsim and on UXsim
(`duo_update_weight` = 1 there; UXsim's own default is 0.5). Whole streams
then swing together from one street to another.

Field evidence points lower. A 2024 study of navigation apps
([ASCE ICTD 2024](https://ascelibrary.com/doi/10.1061/9780784485521.068)) has
drivers saying they divert 20 to 39% of the time, and a regression putting
actual diversion at 1 to 20%. (Read from the abstract, not the full text.)

New setting in both engines and in the world model: **the share of drivers who
look again** at each update. The others keep their turning shares, junction by
junction, as UXsim defines its weight. At 1 every engine is as before. Known
answers (`tests/test_supervisor.py`): a share of nearly 1 equals the plain
engine; at a share of nearly 0 later advice changes nothing; at 0.3 the world
model is within 2% of UNsim's total time under strong advice.

Drivers still *follow* advice fully when they look. Following less was E4's
"half followed" and "ignored".

## 2. What was found on the training cities (exploratory)

World model, training districts only; `python -m experiments.rule_study
explore` repeats it ([results](../results/rule/explore.json)).

*To be filled from the recorded run.*

## 3. Declared before the held-out runs

**Cities and days.** The nine held-out districts of E4, 16 **new** days each
(144 days). The cities were scored in E4 and nothing here was chosen on them,
but they are no longer unseen. The reserve cities stay unused.

**Runs.** UNsim and UXsim, each with all drivers and with 30% of them looking
again. Measures, intervals and "worse day" as in E4.

**Rules, fixed now:**

| Name | Advice shown for a street, minutes (between 0 and 5, every 5 min) |
|---|---|
| local rule | the 194 weights of E4, trained with all drivers looking again |
| mixed rule | the same form, trained further from there with 10 to 100% of the drivers looking again (`experiments/train_policy.py --share 0.1 --begin models/local_policy.npz --minutes 16 --seed 3 --lr 0.02 --sigma 0.06`); stopped by hand after 10 of the 16 min, when the validation districts had not improved since generation 350, whose weights are kept (total −9.2% there with mixed drivers, against −6.0% for the local rule) |
| look ahead | 0.5 x fullness of the fullest street it leads into |
| look ahead, stay short | 0.5 x fullness of the fullest street it leads into + 1.5 x its own free-flow time |
| same everywhere | 0.5 on every street, whatever happens |

Fullness is vehicles on the street over the most it can hold. Entry streets and
streets out of the district show nothing, as for the learned rule.

| # | Test | Pass |
|---|---|---|
| R1 | Looking ahead helps | on UNsim, all drivers: *look ahead* below doing nothing, interval excluding zero |
| R2 | It does not hang on the drivers | on UNsim, 30%: *look ahead* and *look ahead, stay short* both below doing nothing |
| R3 | The blind penalty does hang on them | on UNsim: *same everywhere* below doing nothing with all drivers, not below it with 30% |
| R4 | E4's headline hangs on them | on UNsim: with 30% the local rule keeps less than half of its gain with all |
| R5 | Training with mixed drivers pays | on UNsim: *mixed rule* below *local rule* with 30%, and not more than 3% above it with all |
| R6 | The two-number formula is most of it | on UNsim, both settings: at least two thirds of the local rule's gain |
| R7 | The other city agrees | on UXsim, both settings: *look ahead, stay short* and *mixed rule* below doing nothing |

Expected: all met. R5 and R7 are the least certain. Whatever fails stays in the
table.

## 4. Results

*Not run yet.*

## 5. Does the supervisor gain from doubting its drivers?

*Written before the run, 24 Dec 2026.* On UXsim E4's plans harmed more days
than the rule they build on. One belief the planner never doubted is that every
driver looks again every five minutes. Here all but the first of its twelve
guesses get their own share, 10 to 100% (log-uniform), and nothing else
changes. Both planners use the mixed rule and every lever but link closures:
drivers who keep their way would wait at a closed street, which neither engine
should be asked to show.

Six **validation** districts, 16 days each, both cities, with all drivers and with 30%
looking again (`python -m experiments.e4 run --sets drivers --switch 0.3
--record`). A rehearsal, with no claim beyond it. Expected: with 30%, the
doubting planner has a lower total than the sure one in both cities; with all
drivers it loses at most 2%. Whether either beats its own rule is open.
