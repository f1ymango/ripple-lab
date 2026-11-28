# Literature for E1b: speed-limit control, coordination and optimal bounds

**Date:** 28 Nov 2026. **Purpose:** borrow established methods and numbers
before running E1b. The sources were found by web search. Several were read
only as abstracts or through citing papers, so details marked **(abstract)** or
**(secondary)** should be checked against the full text before we rely on them
for anything beyond design choices.

## 1. Optimal metering as a linear program (the bound)

Gomes and Horowitz introduced the asymmetric cell transmission model (ACTM).
They showed that optimal ramp metering on it — a nonlinear problem — has a
globally optimal solution obtainable from **one linear program**, using a
relaxation of the fundamental diagram: flows may be *at most* the sending and
receiving capacities rather than exactly their minimum
([Gomes & Horowitz, ITSC 2004, Part II](https://horowitz.me.berkeley.edu/Publications_files/Papers_numbered/Conference/143c_Gomes_global_ramp%20metering_Part_II_IEEE-ITSC_04.pdf);
[Gomes dissertation](https://escholarship.org/content/qt95k1q411/qt95k1q411.pdf?t=krnry7)) **(secondary)**.
Adding the capacity drop turns the problem into a mixed-integer linear program
([arXiv 2106.10347](https://arxiv.org/pdf/2106.10347)) **(abstract)**.

**How we use it.** Every controller we simulate (none, ALINEA, speed limits)
produces flows that satisfy the relaxed constraints of the *no-drop* model,
because the capacity drop and speed limits only reduce what can flow. So the
relaxed no-drop LP's minimum delay is a **lower bound on the delay of any
controller in our engine** — including ones we have not invented. This
replaces E1's rough "ceiling". It may not be achievable: the LP can hold
vehicles at any cell, an idealised form of mainstream control.

## 2. Variable speed limits as mainstream metering

Carlson, Papamichail and Papageorgiou designed a **local feedback** controller
that uses variable speed limits upstream of a bottleneck to meter mainline
flow (mainstream traffic flow control, MTFC). It needs only real-time
measurements, with no online model or demand prediction, and in simulation its
performance approached optimal control while respecting practical and safety
restrictions
([IEEE T-ITS 12(4), 2011](https://infoscience.epfl.ch/record/180988);
[ITSC 2010](https://dblp.org/rec/conf/itsc/CarlsonPP10)) **(abstract)**.
The design idea we borrow: a speed-limited **application area** upstream of the
bottleneck, an **acceleration area** between it and the bottleneck, and a
feedback law on bottleneck density, with limits changing in discrete steps.
We did not retrieve the controller equations, so our controller is an
implementation of the concept with a standard PI law, not a reproduction.

## 3. Speed limits in first-order models

Han, Hegyi and colleagues control speed limits with model-predictive control on
a discrete first-order model that stays linear while representing jam-wave
propagation. They note that both standing queues and jam waves come with a
capacity drop, so much freeway control aims to keep bottlenecks from
activating
([TR Part C, 2017](https://repository.tudelft.nl/record/uuid:c261dc99-8f0d-43a6-80da-d312f9a52b01);
[preprint](https://pure.tudelft.nl/ws/portalfiles/portal/45432235/AAM.pdf)) **(abstract)**.
Earlier, Hegyi et al.'s SPECIALIST applied limits based on shock-wave theory
to dissolve jam waves.

**How we use it.** In a speed-limited cell the fundamental diagram's free-flow
branch has the lower speed *v<sub>L</sub>*, and capacity is where that branch
meets the unchanged congested branch:
*q<sub>L</sub> = v<sub>L</sub> w k<sub>j</sub> / (v<sub>L</sub> + w)* per lane. With our parameters, 60 km/h gives
about 1,840 veh/h/lane against 2,000 at 100 km/h. This is the standard
triangular-diagram construction; the 2017 model's jam-wave extension is not
needed for E1b's standing queue.

## 4. Coordinated ramp metering (HERO)

HERO coordinates ALINEA-controlled ramps: when a ramp's queue nears its
storage, upstream ramps are asked to hold more vehicles, sharing storage along
the corridor. VicRoads implemented it at six consecutive on-ramps on the
Monash Freeway, Melbourne; field results showed a significant increase in
throughput and lower travel times than the previous system, with a later
ex-post benefit–cost ratio of 13:1 over ten years
([Papamichail et al.; Monash Freeway](https://infoscience.epfl.ch/record/165859?ln=en);
[IEEE CSS summary](https://IEEECSS.org/sites/ieeecss/files/2019-07/IoCT-Part2-21RampMetering-LR.pdf))
**(abstract, secondary)**.

## 5. How large is the capacity drop?

Chung, Rudjanakanoknad and Cassidy (2007) related discharge losses to density
at three freeway bottlenecks; citing papers report reductions of **5–18%** at
an on-ramp merge on I-805, San Diego
([TR Part B 41(1)](https://econpapers.repec.org/RePEc:eee:transb:v:41:y:2007:i:1:p:82-95);
[arXiv 2104.02399](https://arxiv.org/pdf/2104.02399)) **(secondary)**. Reviews
cite **2–25%** across studies. The effect is disputed: Anderson and Davis found
no evidence of a flow decrease when queues form
([NBER w24469](https://www.nber.org/papers/w24469.pdf)) **(secondary)**.

**How we use it.** Keep 10% as the central value and report 0–20%. Treat the
capacity drop as the parameter most worth measuring in the real-data track,
since E1 showed delay is very sensitive to it.

## Design decisions for E1b

1. Compute the relaxed no-drop LP bound (section 1), with and without ramp
   storage limits.
2. Add speed-limited cells to the engine (section 3) and a PI mainstream
   controller in the Carlson structure (section 2), alone and with ALINEA.
3. Leave HERO for a later step if the LP bound shows a gap that ramp storage
   sharing could close.
