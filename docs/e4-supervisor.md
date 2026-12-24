# E4 and E6: a network supervisor on unseen cities

**Phase 3, layers L4 and L5.** Delegated overnight, 24 Dec 2026
([log](overnight-2026-12-24.md)). Sections 1-4 were written before any
held-out day was run.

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

## 4. Chosen on training and validation cities

Nothing here used a held-out district.

- **Baseline gains**, 27 training districts, 2 days each, on UNsim: perimeter
  set point at the critical number of vehicles, kp 1, ki 0.25 (-3.6%); speed
  limits (-0.2%, no setting did better); guidance gain 2 on the mean of the
  present and the last delay (-8.3%). Most other settings made traffic worse:
  strong gating by up to 26%, and guidance on the present delay alone sends
  everyone to the same detour, the overreaction Ben-Akiva, de Palma and Kaysi
  described in 1991. Settings: `models/baselines.json`.
- **The local rule**: three runs of 20 minutes with 16 hidden units; the best on
  the validation districts is kept (-13.8% inside the world model; a four-minute
  pilot reached -13.6%, so this form is trained out).
- **Doubt in the physics**, seven training districts, 42 days per engine. Without
  it the supervisor harmed 12 of 42 days on UXsim (total -1.5%); with 20% per
  link, 3 (total -7.4%). On UNsim the same doubt costs 2 of 42 points of gain.
- **Trust in the local rule**, validation, 48 days per engine:

| | UNsim | UXsim |
|---|---|---|
| best single lever | -9.7% (closure) | -23.8% (perimeter; 22 days worse, interval from -46% to +21%) |
| local rule alone | -16.3% (20 days better, 3 worse) | -17.8% (40 better, 3 worse) |
| supervisor, rule and plans on equal terms | -26.8% (18 better, 0 worse) | -16.4% (21 better, 7 worse) |
| **supervisor, trusting the rule** (chosen) | -26.1% (23 better, 1 worse) | -19.7% (37 better, 3 worse) |

**Ablations and sensors** run on the first 8 of the 16 days per district.

**Expected on held-out cities:** X1 to X3 pass. X4 passes, but against the best
single lever on UXsim the difference will probably not be clear.


## 5. Results

Not yet run.
