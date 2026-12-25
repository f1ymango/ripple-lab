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

World model, 324 days on the training districts. First searched with scratch
scripts; the comparisons were repeated and recorded afterwards (`python -m
experiments.rule_study explore`, [results](../results/rule/explore.json)). The
formula searches behind the last point were not.

- Taking the gates away from the learned rule changes nothing; it works through
  advice alone.
- A penalty on streets that lead into full streets was the best single
  measurement. A penalty on the full street itself did no good **with all drivers
  looking again** (between −2% and +19%). *Corrected 24 Dec: with fewer it does as well
  or better; see section 8.*
- The same small penalty on every street, blind to traffic, brought much of the
  gain on days that lock up and none on the others. With fewer drivers looking
  again its stronger versions cost far more than they saved.
- More measurements in a straight line fitted the days they were chosen on and
  lost it on fresh days; two (look ahead, own free-flow time) did best on fresh
  days, so they were taken into the test.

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

1. **With one rule for every setting, the best single number is: steer drivers away
   from streets that lead into full streets.** *(Section 8 corrects this point.)* One number, no training, a gain in all four settings (with
   30% on UXsim its interval only reaches zero), and on
   UNsim one day of 288 made worse. On the training districts, with all
   drivers looking again, a penalty on the full street itself did not help (section 2).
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

**Results, 30% looking again, 96 days each** ([UNsim](../results/e4/validation_unsim-switch0.3_drivers.json),
[UXsim](../results/e4/validation_uxsim-switch0.3_drivers.json)):

| Controller | UNsim | better / worse | UXsim | better / worse |
|---|---|---:|---|---:|
| mixed rule | −22.7% [−50.8, +13.2] | 43 / 5 | +5.9% [−6.0, +18.1] | 40 / 11 |
| open roads: plans, sure of their drivers | −35.1% [−53.1, −11.6] | 44 / 0 | −18.6% [−34.7, −2.7] | 45 / 8 |
| open roads, drivers in doubt | −23.1% [−40.1, −6.8] | 39 / 3 | −19.2% [−36.6, −1.7] | 41 / 7 |

**The expectation was wrong.** Doubt made plans 18.5% [+1.2, +50.4] *worse* on
UNsim and changed nothing on UXsim (−0.7% [−4.2, +2.2]). The runs with all
drivers were stopped to make room for section 6, so that half of the
expectation is untested.

**What showed instead**: plans over the rule were 16.0% below the rule alone on
UNsim [−34.3, −0.8] and 23.1% below on UXsim [−43.4, +0.7]. Nearly all of it is
one district, Prague Nové Město (−40% and −51% there; between −7% and +1% in
the other five), which locks up easily. There the mixed rule can make a day much worse (up to
four times the time of doing nothing) and the planner drops it.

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

**Results** ([UNsim](../results/e4/held-out_unsim-switch0.3-from32_plans.json),
[UXsim](../results/e4/held-out_uxsim-switch0.3-from32_plans.json)), 144 days each:

| Controller | UNsim | better / worse | UXsim | better / worse |
|---|---|---:|---|---:|
| mixed rule | **−15.8%** [−27.7, −6.0] | 68 / 5 | **−2.8%** [−4.4, −1.5] | 66 / 5 |
| open roads: plans over the mixed rule | −14.0% [−26.3, −4.6] | 57 / 2 | −2.1% [−4.0, −0.8] | 51 / 12 |
| plans against their rule | +2.1% [−0.5, +5.3] | | +0.7% [+0.1, +1.2] | |

| # | Verdict |
|---|---|
| R8 | **Not met.** Plans add nothing here |
| R9 | **Not met.** +0.7% is within the 1%, but 12 days are worse against 5 |

The gain of section 5 did not carry over. No day locks up in these 144, and
the one validation district that carried it does. Plans may still be worth
having as a safety net where a rule goes badly wrong, as in Prague Nové Město;
one district is not evidence enough. The mixed rule's gain did repeat on fresh days in both
cities.

## 7. Does seeing further help?

*Written before the run, 24 Dec 2026, 18:20.* The rule reads one street ahead.
Two more measurements: the mean fullness of the streets ahead, and the same
one street further, where each way counts with the fuller of itself and what
follows it. From the mixed rule, the same extra training (3.5 minutes, two
seeds) with and without the two. World model, 10 to 100% of the drivers
looking again; judged on fresh days of the training districts and on the
validation districts. No held-out city.

Expected: the rule that sees further is better on both sets for both seeds. If
not, the extra measurements are not taken up.

**Result: not met, so not taken up.** Total time against doing nothing (each
training run's best weights on the validation districts, which therefore flatter
that column):

| Extra training from the mixed rule | fresh training days (162) | validation (96) |
|---|---:|---:|
| none (the mixed rule) | −14.5% | −31.2% |
| without the two measurements, seed 1 / 2 | −12.9% / −12.8% | −35.6% / −35.2% |
| with them, seed 1 / 2 | −11.3% / −15.7% | −35.9% / −35.2% |

One seed is better on fresh days, the other worse, and the validation districts see no
difference. More training of the same form did not help on fresh days either. The run was
700 generations instead of 3.5 minutes, so that load on the machine could not
favour one side. It was a one-off in a separate copy: the code that reads the two
measurements is not in the repository and the output is not in `results/`.

## 8. Which street to avoid: the full one, or the one before it?

*Written before the run, 24 Dec 2026, 18:25.* The recorded searches of section 2
([explore](../results/rule/explore.json)) contradict what the scratch runs,
all with every driver looking again, had suggested. On the training districts:

| Total time, world model | all look again | 50% | 30% | 20% | 10% |
|---|---:|---:|---:|---:|---:|
| look ahead (0.5) | −14.5% | −10.0% | −10.5% | −6.3% | −3.8% |
| avoid the full street itself (1.0) | +1.7% | −16.8% | −8.5% | −7.6% | −8.5% |

So the readable core may hang on the drivers after all. Test: nine held-out
districts, 16 days each that no run has used (days 48 to 63), both cities, all drivers and 30%.

| # | Test | Pass |
|---|---|---|
| R10 | With 30%, avoid the full street | on UNsim and on UXsim: *avoid the full street* below *look ahead* |
| R11 | With all drivers, look ahead | on UNsim and on UXsim: *look ahead* below *avoid the full street* |

Expected: both met on UNsim; UXsim open.

**Results**, 144 days per setting ([UNsim, all](../results/rule/held-out_unsim_switch1-from48.json),
[UNsim, 30%](../results/rule/held-out_unsim_switch0.3-from48.json),
[UXsim, all](../results/rule/held-out_uxsim_switch1-from48.json),
[UXsim, 30%](../results/rule/held-out_uxsim_switch0.3-from48.json)), better / worse days:

| Rule | UNsim, all | UNsim, 30% | UXsim, all | UXsim, 30% |
|---|---|---|---|---|
| look ahead | **−5.4%** [−14.1, −0.7], 27 / 0 | −2.8% [−7.8, −0.4], 20 / 0 | +4.6% [−2.1, +18.6], 29 / 22 | +0.1% [−0.6, +0.8], 17 / 14 |
| avoid the full street | +0.9% [−4.7, +11.0], 19 / 26 | **−8.6%** [−17.7, −3.0], 41 / 0 | −1.4% [−4.4, +1.5], 34 / 33 | −0.3% [−1.4, +0.5], 18 / 18 |
| mixed rule | −10.1% [−19.8, −3.2], 46 / 18 | −12.3% [−21.8, −5.7], 59 / 3 | −7.4% [−13.2, −2.7], 70 / 9 | −0.3% [−3.0, +5.3], 49 / 9 |

| # | Verdict |
|---|---|
| R10 | **Met** by its letter. On UNsim clearly: −5.9% against *look ahead* [−11.2, −2.3]. On UXsim by 0.4%, which cannot be told from zero, and neither rule gains there |
| R11 | **Not met.** Met on UNsim (their difference reaches zero); on UXsim *look ahead* is the worse one |

- **Which street to avoid hangs on the drivers.** If few look again, the full
  one; if all swing at once, sending them off the full street empties it and
  fills the next, and the street before it is the better signal. The second
  half is an explanation, not something tested here.
- **On UNsim, with 30%, one number gives 70% of the learned rule's gain** and
  made none of 144 days worse.
- **On UXsim no one-number rule holds up.** *Look ahead* gained 3.3% on section
  4's days and lost 4.6% on these, one of which locks up under it.
- **The mixed rule's gain on UXsim with 30% is not safe either**: −2.4%, −2.8%
  and now −0.3%, with one day 60% worse.

## 9. What is open

- Section 5 with all drivers looking again.
- One formula that suits both kinds of drivers: which one a city has could be
  measured, and the rule chosen by it.
- Why the gain on UXsim is so much smaller with 30%, and a rule trained on both engines.
- What the learned rule does beyond looking ahead.
