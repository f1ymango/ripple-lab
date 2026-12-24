# E4 and E6: a network supervisor on unseen cities

**Phase 3, layers L4 and L5.** Delegated overnight, 24 Dec 2026
([log](overnight-2026-12-24.md)). Sections 1-4 were committed before any
held-out day was run (119b3f2), except the two validation tables in section 4:
the UNsim one was run on the frozen code after the two main held-out runs. An
earlier held-out run was started and stopped unread, to close a loophole
([finding 8](overnight-2026-12-24.md#findings)). Section 5 was corrected after a
second independent review ([finding 11](overnight-2026-12-24.md#findings)).

## Question

Roadmap, E4: *does the network supervisor beat the best single-lever
controller?* Exit of Phase 3: *beats the best single-lever baseline on
held-out networks without guardrail violations, within a stated latency
budget.* E6: *what is the value of information?*

## 1. What is compared

**The supervisor** (`ripple_lab/supervisor.py`). Every five minutes from minute
5 on it

1. replays the day so far in the world model of
   [E3](e3-world-model.md) with the settings really applied, corrected each
   period to the measured vehicles on links and in entry queues;
2. guesses twelve ways the day may go on: demand, how long a reported incident
   lasts, and the physics itself (capacity per link, the capacity drop, how
   drivers weigh routes);
3. screens **every** single lever (the ripple map), breeds combinations of the
   useful ones, and keeps the best sixteen;
4. compares those, the running plan and doing nothing on all twelve guesses. It
   acts only if the mean gain is clear (2 veh-h and 1% of the time still to be
   spent) **and** the worst quarter of the guesses still gains. The learned
   local rule is trusted more: it may run unless it loses clearly, and any plan
   must beat it by a full margin. Otherwise the supervisor **HOLDs** and does
   nothing.

Levers: entry gates, speed limits, lane closures, one link closure at a time,
and route advice (seconds added to a link in drivers' route choice). It may
also switch on a **learned local rule** (`ripple_lab/local_policy.py`): eight
measurements at a link in, advice or a gate change out, 194 weights shared by
all links of all cities, trained by evolution strategies inside the world model
on the 27 training districts.

**Single-lever controllers** (the baselines; gains tuned on the 27
training districts, separately for each of the two cities below,
`experiments/e4.py tune`):

| Name | Lever | Rule |
|---|---|---|
| perimeter | entry gates | proportional-integral control of the vehicles inside (Keyvan-Ekbatani et al., 2012) |
| speed limits | speed limits | integral feedback from the fullest link ahead |
| guidance | route advice | marginal-cost guidance: advice proportional to the present delay on each link |
| closure | one link closure | searched with the world model, same knowledge and same acceptance test as the supervisor |

The learned local rule alone is a contender (the roadmap's learned policy), not
a baseline. The supervisor restricted to one lever is reported as an ablation:
it shows what coordination of levers adds.

## 2. Days

A district-day lasts 90 minutes: demand rises, holds and is gone by minute 40,
so that queues can drain before the clock stops. Demand level uniform in
0.7-1.3 with noise per origin (20%) and period (10%); an incident on half the
days (one inner link loses a lane for 10-30 minutes); the day's trip pattern
differs from the historical one by a log-normal factor (30%) per
origin-destination pair. J is all time spent, waiting to enter included.

J also includes the slower drive under a speed limit, which neither engine
simulates here ([why](speed-limits-unsim.md#findings)).

**Knowledge.** *Realistic*, the default: entry counts so far (5% noise),
vehicles on links and waiting (10% noise), the same readings for every
controller of a day; incidents reported five minutes late
with no end given, the historical trip pattern. *Oracle*: the day itself.

**Two cities.** UNsim, the engine whose physics the world model shares; and
**UXsim**, whose physics it does not (platoons of five, no capacity drop, other
route and merge rules). The second is the harder and more honest test of
whether a plan survives contact with something the planner does not model.

## 3. Declared tests

Nine held-out districts (Hong Kong, Utrecht, Rome), 16 days each: 144 days per
controller. Intervals: 95%, resampling districts and then days.

| | Pass |
|---|---|
| X1 gain | the supervisor's total J is below that of the best single-lever controller (the best on these very days), and the interval of the difference excludes zero |
| X2 guardrails | on no day more than one link closed at a time; at no entry a queue more than 60 vehicles beyond that entry's longest without control (it plans for at most 30); no more than 10 extra vehicles left at the end. Days clearly worse than doing nothing (by more than 2 veh-h and 2%): at most 5% |
| X3 latency | at most 10 s for the slowest decision on the largest held-out district, on this PC |
| X4 foreign city | on UXsim: total J below doing nothing with the interval excluding zero |

X1-X3 on UNsim decide E4 as the roadmap states it. **If X4 fails, the claim is
limited to a city that behaves like the planner's model.** X4 asks only for a
gain over doing nothing. The supervisor against the best single lever and
against its own local rule, on both cities, is reported next to it.

A few days that lock up without control hold much of the total time. Every total
is therefore also given for the days that clear by themselves (at most 50
vehicles left at minute 90 without control).

Reported without a pass mark: each lever alone; no advice at all; drivers who
follow advice half or not at all, unknown to the planner; junction priority of
the larger road 0.75, 0.85 and 0.95, unknown to the planner (rule 8); and E6,
sensors added one at a time: history only, entry counts, incident reports,
occupancy (the local rule needs it and is off without it), the trip pattern, everything.

## 4. Chosen on training and validation cities (frozen 24 Dec 2026, 09:35)

Nothing here used a held-out district.

- **Baseline gains**, 27 training districts, 2 days each, for each city
  ([every setting tried](../results/e4/tuning.json), chosen ones in
  `models/baselines.json`). Most settings made traffic worse on UNsim: strong
  gating by up to a quarter, and guidance on the present delay alone sends
  everyone to the same detour, the overreaction Ben-Akiva, de Palma and Kaysi
  described in 1991.
- **The local rule**: three runs of 20 minutes with 16 hidden units; the best on
  the validation districts is kept (-13.8% inside the world model; a four-minute
  pilot reached -13.6%, so this form is trained out).
- **Doubt in the physics.** Without it an early supervisor harmed 12 of 42
  training days on UXsim; with 20% per link, 3. On UNsim the same doubt cost 2 of
  42 points of gain. (Exploratory runs, not recorded in `results/`.)
- **Trust, patience and the queue rule** were settled on validation days: the
  local rule is trusted more than plans; a running plan goes on while its
  mean gain is above zero and its worst quarter does not lose more than the
  margin; the queue rule holds for the average guess (demanding it of every guess
  vetoed good plans and halved the gain; that run is not recorded in `results/`).

Validation, 48 days per city, frozen configuration
([UNsim](../results/e4/validation_unsim_main.json),
[UXsim](../results/e4/validation_uxsim_main.json)):

**UNsim**

| Controller | Total time | 95% interval | Days that clear by themselves | Better / worse days | Worst day | Queue rule broken |
|---|---:|---|---:|---:|---:|---:|
| perimeter | −4.5% | −20.8% to +13.3% | +6.2% | 4 / 18 | +73.4% | 19 |
| speed limits | +1.8% | +0.1% to +3.6% | +0.6% | 0 / 3 | +7.6% | 0 |
| guidance | −6.6% | −25.3% to +13.0% | +4.8% | 9 / 8 | +69.9% | 3 |
| closure | −10.0% | −23.3% to −0.1% | −0.3% | 4 / 0 | +1.3% | 0 |
| local rule | −17.9% | −41.2% to +5.7% | −3.7% | 20 / 3 | +32.7% | 3 |
| **supervisor** | **−24.5%** | −42.0% to −7.5% | −12.0% | 22 / 1 | +2.1% | 0 |
| supervisor, oracle | −30.1% | −47.1% to −11.2% | −18.0% | 26 / 1 | +10.8% | 1 |

**UXsim**

| Controller | Total time | 95% interval | Days that clear by themselves | Better / worse days | Worst day | Queue rule broken |
|---|---:|---|---:|---:|---:|---:|
| perimeter | −3.4% | −15.5% to +8.1% | +0.7% | 15 / 13 | +46.4% | 14 |
| speed limits | −3.0% | −9.2% to +5.8% | +1.2% | 13 / 8 | +27.3% | 5 |
| guidance | −5.8% | −12.8% to +4.3% | −4.2% | 18 / 11 | +89.1% | 9 |
| closure | −2.1% | −7.5% to +4.3% | +0.2% | 6 / 8 | +27.1% | 2 |
| local rule | −19.9% | −33.9% to −11.0% | −26.0% | 40 / 3 | +7.3% | 3 |
| **supervisor** | **−20.4%** | −31.2% to −8.3% | −20.6% | 36 / 3 | +36.7% | 7 |
| supervisor, oracle | −11.4% | −24.4% to +3.7% | −8.3% | 23 / 11 | +52.4% | 11 |


These choices were made on these days, so the numbers are optimistic.

**Fewer days for the extras.** Ablations, sensors, advice not followed and
junction priority run on the first 8 of the 16 days per district.

**Expected on held-out cities:** X1 to X3 pass, X4 passes. Against its own local
rule the supervisor is probably better on UNsim and no better on UXsim.

## 5. Results (24 Dec 2026, held-out cities, run once)

| | Declared | Result | |
|---|---|---|---|
| X1 gain | below the best single-lever controller, interval excludes zero | −13.8% [−20.5%, −7.4%] against closure search, the best of the four | met |
| X2 guardrails | one closure at a time; no entry queue 60 over; at most 10 more left; at most 5% of days clearly worse | none broken on any of 144 days; no day clearly worse | met |
| X3 latency | at most 10 s for the slowest decision | 1.2 s (hongkong-mongkok, 335 links, 1,852 single levers screened) | met |
| X4 foreign city | on UXsim, below doing nothing, interval excludes zero | −6.1% [−8.7%, −3.6%]; 76 days better, 20 worse | met |

**E4 is met on UNsim against the four single levers available on these
districts, and the direction holds on a simulator the planner does not know.**
Signals are not among those levers. The compass asks for a max-pressure tuning
study and a route-choice alignment with SUMO before E4; neither exists yet, so
this is not the last word on E4. What else qualifies it:

1. **Most of the gain is the learned local rule.** The supervisor's plans add no
   clear gain over it: −1.1% [−4.8%, +2.3%] on UNsim, +2.3% [−1.1%, +6.0%] on
   UXsim. It runs the rule alone in 79% (UNsim) and 84% (UXsim) of its
   decisions. The expectation written down beforehand, better on UNsim, was not
   confirmed.
2. **The plans are safer only where the planner knows the physics.** Clearly
   worse days, supervisor against local rule: 0 against 3 of 144 on UNsim (too
   few to tell apart), **20 against 10 on UXsim**, 14 of them harmed by the
   supervisor alone.
3. **On UXsim the gain is a fifth of that on UNsim.** Against the best single
   lever there, perimeter gating, it is −5.2% [−8.0%, −2.9%].
4. **Most days gain little.** The median day gains 1.1% on UNsim and 2.3% on
   UXsim; the total is carried by the bad days.
5. **The all-knowing supervisor does worse on UXsim than the realistic one**
   (−2.2%). It plans on one future without doubt, and its replay is not corrected
   to the measured vehicles; which of the two hurts was not tested.
6. **X3 was timed on its own**: three days, 51 decisions, all 16 threads, nothing
   else running. In the main run, with one thread per day and 14 days at once,
   the slowest decision took 16.9 s.
7. **Everything here is simulation on generated demand.** No claim about real
   roads follows.
8. **Every driver here looks at the travel times again every five minutes, and
   all take the fastest way at that moment**, on UNsim and on UXsim. Added after
   the run: on new days in the same cities, with 30% of the drivers looking
   again, the local rule gains 10.3% instead of 15.9% on UNsim and 2.8% instead
   of 7.7% on UXsim ([rule study](rule-study.md)). The gains in this section
   belong to the first kind of driver; the supervisor of this section has not
   been run with the second.

### UNsim, 144 days

| Controller | Total time | 95% interval | Days that clear by themselves | Better / worse days | Worst day | Queue rule broken |
|---|---:|---|---:|---:|---:|---:|
| perimeter | −1.3% | −19.4% to +15.3% | +9.0% | 19 / 52 | +109.9% | 45 |
| speed limits | +0.5% | −0.4% to +1.7% | +0.3% | 3 / 4 | +8.2% | 0 |
| guidance | −2.1% | −16.2% to +13.2% | −2.5% | 39 / 10 | +174.3% | 3 |
| closure | −16.9% | −32.5% to −3.2% | −9.3% | 33 / 1 | +9.1% | 1 |
| local rule | −27.6% | −43.2% to −11.5% | −18.5% | 76 / 3 | +4.7% | 1 |
| **supervisor** | **−28.4%** | −43.2% to −13.2% | −19.5% | 68 / 0 | +1.2% | 0 |
| supervisor, oracle | −30.1% | −45.8% to −14.2% | −21.2% | 89 / 1 | +3.9% | 1 |

### UXsim, 144 days

| Controller | Total time | 95% interval | Days that clear by themselves | Better / worse days | Worst day | Queue rule broken |
|---|---:|---|---:|---:|---:|---:|
| perimeter | −1.0% | −3.1% to +1.2% | −1.0% | 29 / 31 | +17.3% | 8 |
| speed limits | −0.6% | −2.8% to +0.5% | −0.6% | 12 / 10 | +8.2% | 4 |
| guidance | −0.8% | −3.9% to +2.3% | −0.8% | 38 / 37 | +25.2% | 5 |
| closure | +1.5% | −1.9% to +5.8% | +1.5% | 7 / 27 | +36.4% | 0 |
| local rule | −8.2% | −12.2% to −4.5% | −8.2% | 92 / 10 | +31.8% | 5 |
| **supervisor** | **−6.1%** | −8.7% to −3.6% | −6.1% | 76 / 20 | +18.4% | 1 |
| supervisor, oracle | −2.2% | −5.8% to +1.9% | −2.2% | 52 / 48 | +34.4% | 5 |

"Better" and "worse" count days that differ from doing nothing by more than
2 veh-h and 2%. "Days that clear by themselves" are the 139 (UNsim) and 144
(UXsim) days with at most 50 vehicles left at minute 90 without control.

Five days lock up without control (Utrecht West three times, Tuen Mun, San
Giovanni); they hold 42% of the supervisor's summed gain. By district the gain
runs from 58% (San Giovanni) and 52% (Utrecht West) through 20-33% (Aberdeen,
Mong Kok, Tuen Mun, Prati) to 8% (Utrecht Oost), 2% (Termini) and none (Utrecht
Centrum). On days with little demand and no incident there is nothing to gain,
and the supervisor gains nothing.

Watch two days side by side: [one in Mong Kok](../results/e4/playback_typical.html)
(it gains 12%, near the mean of the daily gains, far more than the median day) and [one that locks up](../results/e4/playback_gridlock.html)
(open the files in a browser).

### What each lever is worth (UNsim, first 8 days per district)

| | Total time | 95% interval | Better / worse days |
|---|---:|---|---:|
| **supervisor**, all levers | −25.4% | −42.5% to −8.5% | 35 / 0 |
| local rule alone | −23.7% | −40.1% to −7.9% | 41 / 1 |
| plans with gates only | −0.6% | −1.9% to +0.0% | 3 / 0 |
| plans with speed limits only | −1.2% | −3.6% to +0.0% | 6 / 0 |
| plans with lane closures only | −3.6% | −9.6% to +0.0% | 8 / 0 |
| plans with advice only | −23.7% | −41.9% to −6.6% | 34 / 0 |
| plans with every lever but advice, no local rule | −15.4% | −33.8% to −1.2% | 18 / 0 |
| plans and local rule on equal terms | −25.4% | −42.4% to −8.4% | 35 / 0 |
| supervisor; drivers give advice half its weight | −24.5% | −42.0% to −7.7% | 35 / 1 |
| supervisor; drivers ignore advice | −12.6% | −25.1% to −0.9% | 15 / 2 |

Route advice carries most of the gain. Drivers who give it half its weight,
unknown to the planner, change little; if nobody listens, about half the gain is
left, from closures, gates and lanes.

### E6: what information is worth (UNsim, first 8 days per district)

| | Total time | 95% interval | Better / worse days |
|---|---:|---|---:|
| historical demand only | −1.7% | −7.5% to +0.3% | 2 / 2 |
| + counts at the entries | −21.0% | −38.1% to −6.1% | 23 / 1 |
| + incident reports | −22.1% | −39.2% to −6.5% | 23 / 0 |
| + vehicles on every link (the default) | −25.4% | −42.5% to −8.5% | 35 / 0 |
| + the day's trip pattern | −25.5% | −42.8% to −8.4% | 35 / 1 |
| everything, the future included | −25.9% | −44.0% to −8.9% | 47 / 1 |

**Counting vehicles at the entries brings most of the gain**: −19.3 points
[−33.8, −6.9] over historical demand alone, day by day. No later step is clear by
itself (reports −1.1 [−3.2, −0.0], vehicles on every link −3.4 [−7.8, +0.2]).
Sensors were added in this one order, so what the others are worth without counts
is not known. Without it the supervisor cannot tell a busy day from a quiet one
and holds 98% of the time. (Without sensors on the links the local rule is off,
so the step to "vehicles on every link" includes switching it on.)

### Junction priority (rule 8; UNsim, first 8 days per district)

The city gives the larger road into each junction this priority; the planner
goes on believing in equal shares.

| Priority of the larger road | perimeter | closure | local rule | supervisor |
|---|---:|---:|---:|---:|
| equal shares (UNsim's own, same days) | +5.3% | −15.3% | −23.7% | −25.4% |
| 0.75 | +9.7% | −7.9% | −14.9% | −17.4% [−28.7%, −6.8%] |
| 0.85 | +8.6% | −7.7% | −14.5% | −17.3% [−28.4%, −6.7%] |
| 0.95 | +9.2% | −4.6% | −12.9% | −16.0% [−27.2%, −5.9%] |

The order of the controllers is the same at every priority, and the gain is
smaller, because **doing nothing** costs 9-10% less in these cities. The
supervised total changes by about 1%. What the planner's wrong belief costs was
not measured: no run told it the true priority. At these priorities the
supervisor broke the 60-vehicle queue limit on 1, 2 and 1 of 72 days (X2 is
declared for the main run, where it holds).

### What to try next

- A plan that beats its own local rule: the rule trained against several
  simulators, and plans judged by how well the world model has been predicting.
- Smoother guidance as a rival: its best setting still lies at the edge of the
  tuning grid (most smoothing, and on UXsim the highest gain), as do those of
  the speed limits and of the gates on UXsim.
- Signals on these districts, which the scenario format does not yet allow, and
  a tuned max-pressure baseline.
- SUMO as a third city, then measured traffic. Until then the size of any gain is
  unknown.
