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

Run once, 24 Dec 2026, 144 days per setting ([UNsim, all](../results/rule/held-out_unsim_switch1.json),
[UNsim, 30%](../results/rule/held-out_unsim_switch0.3.json),
[UXsim, all](../results/rule/held-out_uxsim_switch1.json),
[UXsim, 30%](../results/rule/held-out_uxsim_switch0.3.json)).
Total time against doing nothing with the same drivers, 95% interval, better / worse days:

| Rule | UNsim, all look again | UNsim, 30% | UXsim, all | UXsim, 30% |
|---|---|---|---|---|
| local rule | **−15.9%** [−29.5, −4.3], 46 / 9 | −10.3% [−20.4, −1.6], 54 / 4 | −7.7% [−11.3, −4.5], 97 / 8 | −2.8% [−4.9, −1.2], 73 / 10 |
| mixed rule | −15.1% [−29.0, −4.2], 46 / 20 | **−13.4%** [−22.9, −6.5], 61 / 5 | −7.1% [−10.3, −4.5], 91 / 8 | −2.4% [−4.1, −0.7], 60 / 11 |
| look ahead | −10.3% [−22.6, −1.2], 26 / 1 | −3.1% [−7.3, −0.7], 20 / 0 | −3.3% [−6.1, −1.0], 53 / 16 | −0.8% [−1.7, +0.0], 21 / 7 |
| look ahead, stay short | −8.6% [−19.8, −0.2], 21 / 6 | +0.1% [−2.3, +2.2], 8 / 14 | −4.8% [−8.1, −1.8], 78 / 12 | −1.9% [−3.3, −0.4], 57 / 9 |
| same everywhere | −5.6% [−16.4, +1.5], 19 / 25 | +0.7% [−4.1, +4.6], 8 / 31 | −4.9% [−8.3, −2.1], 73 / 13 | −1.6% [−3.2, −0.1], 48 / 13 |
| *doing nothing, vehicle-hours* | *49,252* | *45,787* | *41,484* | *37,598* |

| # | Verdict |
|---|---|
| R1 | **Met.** −10.3%, interval excludes zero |
| R2 | **Not met.** *Look ahead* helps with 30% (−3.1%, interval excludes zero); with *stay short* it does not (+0.1%) |
| R3 | **Met**, narrowly: −5.6% with all, its interval reaching zero, and +0.7% with 30%. On UXsim the blind penalty still gains 1.6% |
| R4 | **Not met.** The local rule keeps 65% of its gain on UNsim. On UXsim, which was not part of the test, it keeps 37% |
| R5 | **Met.** With 30%: −3.5% against the local rule, interval −8.0% to -0.5%; with all, +1.0% |
| R6 | **Not met.** The two-number formula reaches 54% of the local rule's gain with all drivers and none of it with 30%; *look ahead* alone reaches 65% and 30% |
| R7 | **Met.** All four intervals exclude zero |

What this says:

1. **There is a readable core: steer drivers away from streets that lead into
   full streets.** One number, no training, a gain in all four settings (with
   30% on UXsim its interval only reaches zero), and on
   UNsim one day of 288 made worse. On the training districts a penalty on
   the full street itself is worth much less, or does harm (section 2).
2. **It is not the whole rule.** The learned rule gains about one and a half to
   three and a half times as much. What the other 193 weights add has not been
   put into words.
3. **The second number did not travel.** Preferring short ways was chosen on
   training days and failed on UNsim with 30%.
4. **How drivers switch matters as much as the rule.** With 30% looking again,
   doing nothing costs 7% less on UNsim and 9% less on UXsim than with all of
   them; on UXsim that is more than any rule here saves. Part of what E4 cured
   was a stampede that the simulators' drivers cause themselves.
5. **On UXsim the gain with 30% is small** (2 to 3%), and training with mixed
   drivers did not raise it. That training used the world model, which shares
   UNsim's physics.
6. **The size of a gain hangs on a few days.** The local rule saves 15.9% on
   these 144 days and 27.6% on E4's, in the same cities; two days lock up
   here against five there. The five days with the largest gain hold 63% of it here and
   43% there. The median day gains nothing on UNsim.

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

## 6. Do plans beat their own rule once drivers are slower to switch?

*Written 24 Dec 2026, 17:42, after the first of section 5's runs and before
any run below.* That run (UNsim, validation, 30%) had the sure planner 16%
below the rule it builds on, the first time plans clearly added something, and the
doubting planner, against expectation, no better than the rule. Chosen after
seeing it, so it needs a new test.

Nine held-out districts, 16 days each that no run has used (days 32 to 47),
30% of the drivers looking again, UNsim and UXsim: doing nothing, the mixed
rule, and the sure planner over it (*open roads*).

| # | Test | Pass |
|---|---|---|
| R8 | Plans add to their rule | on UNsim: *open roads* below *mixed rule*, interval excluding zero |
| R9 | They do no harm elsewhere | on UXsim: *open roads* not more than 1% above *mixed rule*, and not more worse days |

Expected: R8 met with a smaller gain than 16%; R9 open.
