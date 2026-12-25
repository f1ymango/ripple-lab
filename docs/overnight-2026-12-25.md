# Overnight log, 25 Dec 2026

The project lead delegated the night again (25 Dec 2026, about 02:05), until 12 noon.
This page records the terms, the decisions taken alone with their reasons, and what each
step found, in order.

## Terms

- **Real test** of whether knowing a city improves its flow, on half of the 1,405 unused days near a
  jam, with the four pass marks of step 1b. Calm days afterwards, as a check for harm. The other half stays sealed.
- **If it passes:** step 2, learning by watching: papers in full, design and pass marks first; test cities Hong
  Kong, Utrecht, Rome.
- **If it does not pass:** one last, deep engineering effort against every hole or bug that could have left the
  runs inconclusive, then the final run on the sealed half.
- **If that fails too:** no learning tonight. Find out why the idea is not proven: does the run
  as designed not show the whole picture, or did an engineering decision make a pass impossible? Causes are
  confirmed by tests, not by reading. If time is left, repair them and run again.
- Rotterdam, Lisbon and Taipei stay sealed. PyTorch may be downloaded if training needs the GPU.
- Unchanged: targets before runs and never loosened, nothing invented, one branch and one pull request, no
  merge, no release. Pause at 90% of the five-hour limit; at 95% of the weekly limit save and stop.

## Decisions and findings

1. **The repair chosen: waiting counts, and no doubt about physics** (02:20). On 100 used days near a jam the
   planner told the truth has 6.1% [2.7, 9.6] less total time with it than before. Most comes from
   dropping the random doubt about capacities and drivers' view (−5.5% alone); judging waiting as a risk gives
   −2.3% alone. The repaired memory of the rule, a real bug, changes the total by 0.0%.
2. **The rival gets its best version too** (02:20). The planner with the usual belief is tried with the same
   repairs on the same days, and meets the truth in the version that has the least total time *for it*. Otherwise the
   test could be won by a repair that suits only the truth: doubt may be of use to somebody who is wrong.
3. **The rival keeps its doubt** (02:45). The usual belief does best with "waiting counts" and with doubt (−10.7% against
   no control; without doubt −7.1%). So in the test the two planners differ in their doubt as well as in their
   belief, each having what suits it best. On calm days the repaired planner with the truth has 1.8% less total
   time than before.
4. **The real test is fixed** (02:50): [section 12](understanding-plan.md#12-the-test-near-a-jam), 680 unused days.
5. **The test near a jam is passed** (04:22): −15.3% [−23.5, −7.4], all four conditions
   ([section 13](understanding-plan.md#13-the-test-near-a-jam-result-25-dec-2026)). The sealed half of the days is not needed for a
   repeat and stays sealed for step 3.
6. **Two checks before step 2** (04:35): each belief with the other's settings, and calm days.
7. **Step 2, the design being built** (04:35; nothing of it is tested yet, and its pass marks are fixed before its exam).
   - All four behaviours matter near a jam by themselves (truth against usual belief: A −33% [−50, −10], B −4% [−6, −3],
     C −11% [−15, −7], D −6% [−10, −1]), so the learner has to find all four.
   - At 55% of the 2,125 junctions where roads compete, the largest road is a tie, and the engine's choice among them is
     arbitrary. No formula can know who goes first there; it has to be seen, junction by junction.
   - **Changed from the plan:** a belief is formed from a few *watched days* with random trials, not from the last 30
     minutes of the same day. Behaviour belongs to the city and stays; the decisions that matter fall in the first
     half hour, before 30 minutes have been watched.
   - *Surprise:* every five minutes the predictor starts from the measurements, runs one period on under a belief, and is compared
     with the next measurement, in units of the noise.
   - *Candidate d:* two small networks practise in thousands of imagined cities (the predictor itself with something hidden). Each
     learns to foresee how wrong a belief will turn out on later days, from what replaying the watched days
     showed: one for (share, follow, drop) of the whole city, one for who goes first at a junction. The belief held is
     the one expected to be least wrong. They are never told what was hidden.
   - *Candidate b:* the values of the three dials that replay the watched days best, by search. *Candidate c:* a network trained
     with the answers. *a:* the usual belief.
   - *Exam:* in the engine (UNsim), cities Hong Kong, Utrecht and Rome, all four behaviours drawn at random together; vehicles on every link
     30 minutes ahead, on other days.
   - The code is being written in a separate working copy, so that the running checks keep theirs.
8. **What the first trials of step 2 taught** (04:46, validation cities, small numbers). Replaying four watched days reads
   share, follow and drop almost exactly, so candidate b is a strong rival; the learner now starts from what
   replaying says and learns when not to trust it. Who goes first at junctions, for which b has no dial, makes most of what is
   left: 20 to 75% of vehicles misplaced 30 minutes ahead against 12 to 50% with the truth. Junction by junction it can be read
   in part from the misfit there. The measure for the exam is the share of vehicles misplaced, at most all, averaged over days and
   starts, with demand and trip pattern told to every candidate.
9. **Check 1 on the result: it is the knowledge, not the settings** (05:18). With equal settings the truth beats the usual belief both ways
   round: −9.1% [−17.9, −1.5] and −12.0% [−21.1, −3.3]. At least 3% each was asked. Check 2, calm days, is running.
10. **Step 2, simplified** (05:22). 2,400 imagined cities of practice taught the network for the three dials nothing that replaying the watched
    days does not already say (excess error 0.050 by replaying, 0.050 to 0.074 with a network), so it is dropped: the dials are set by
    replaying. The network at the junctions does earn its place in practice: 27% of the possible gain against 23% for the best rule without a
    network. That rule is added to the exam as a rival, because it is the honest comparison for the network.
11. **First rehearsal of the step 2 exam** (05:31, 48 cities on the six validation districts, four watched days). Vehicles misplaced
    30 minutes ahead: usual belief 64%, dials by replaying 52%, with the junctions learned too 44%, truth 24%. The learned belief is
    31% better than the usual one [−42, −19] and 15% better than replaying the dials alone [−25, −7]. **But the network at the
    junctions is no better than the best rule without a network** (+0.1% [−5.6, +7.1]). So far the gain comes from watching and
    replaying, not from the network. A diagnosis of the rest of the gap to the truth is running.
12. **Check 2: no harm on calm days** (05:35). 200 days: the truth has 4.5% less total time than no control [−6.4, −2.5] and 2.0% less than the
    usual belief [−3.2, −1.0]; no day more than 10% worse than no control. Both checks on the result of section 13 are met.
13. **Why the learned belief still misses** (05:35, 24 validation cities, four watched days). It explains the watched days 1 to 3% *better*
    than the truth does: it fits their noise. Dials and junctions share the rest of the gap about equally (44% to 33% with the true
    ones of either, 21% with both). Being compared now on stored cities: more watched days, and judging a belief by its foresight over 30
    minutes instead of 5.
14. **A bias found and removed** (05:52). With *more* watched days the learned belief got worse: 24 days settled on a capacity drop 0.02 too
    high. Cause, by switching off one thing at a time: every day has its own trip pattern, which the watcher does not know, and queues
    in unexpected places are best "explained" by a stronger drop. Told the trips, the bias is gone, but telling would make the task easier
    than life, so they stay hidden. Changed instead, all on validation cities:
    - a belief is judged by its foresight 5 minutes ahead (link by link) *and* 30 minutes ahead (share of vehicles misplaced), and the noise by
      what is foreseen instead of by the noisy measurement;
    - dials, junctions, then both once again; a third round brings nothing;
    - more days: 24 instead of 4. Behaviour belongs to a city, so watching longer costs only patience;
    - inferring every day's trips from the record as well: tried, brings nothing (32% against 31% misplaced), dropped;
    - the imagined cities had one trip pattern for all days of a record; now each day has its own, as in the engine.

    On 24 stored validation cities, vehicles misplaced 30 minutes ahead: usual belief 57%, learned by rules 30%, truth 17%. New practice in
    1,260 imagined cities is running, for the networks to compete with those rules again.
15. **The networks lose to plain evidence in the engine** (06:47, 48 stored validation cities, 24 watched days). Vehicles misplaced 30 minutes ahead:
    usual belief 56%, replayed dials 37%, networks 34%, the same choices by rule 30.5%, truth 19%. In the imagined cities networks and rules were
    equal (38% each), so the networks have learned something that holds only there. More practice (600 to 1,050 cities) changed nothing.
16. **Junctions: evidence day by day, and one group at a time** (06:59). In cities with equal rights the evidence believed in some 200 priorities
    that do not exist. Ruled out by a run: that the score was not a proper one (no change). Found: a few days with unusual trips decided. Asked to hold from
    day to day, 21 remain at two standard errors. And "road k goes first" had been tried at all junctions at once, so neighbours muddied each other;
    now no two junctions that share a link are tried together. Result on the same 48 cities: **28.7%**, half of the usual belief's 56%;
    where the largest road goes first 31% instead of 47% for the replayed dials; nothing lost where rights are equal. One standard error
    was kept, because two miss too many real priorities.
    The networks were not given this new evidence; whether they would then catch up is open.
17. **Which candidate goes on.** Fixed before the exam: the one without networks (e), as the better one on validation. The networks (d) are judged
    by the same conditions and reported. Pass marks in section 14 of the plan.
18. **Step 2's exam: not passed** (07:37, 108 cities of Hong Kong, Utrecht and Rome, run once). Three of four conditions are met, clearly: half the
    vehicles misplaced compared with the usual belief (−50.4% [−58.6, −42.5]), nothing lost where rights are equal, better where they are not. The
    fourth is not: how firmly the largest road goes first can be read back only with a rank correlation of 0.64 (0.8 was asked). Nothing is loosened.
19. **What to do with the rest of the night.** Step 3's exam stays closed. Its *rehearsal* on used days was approved and decides nothing, so it is run
    as an exploration: does the belief learned by watching make the planner better on the 680 hard days of section 13? It is the question that
    matters, and it shows whether the failed condition matters for the flow. Fixed before it runs: candidate e, 24 days watched, the
    planner in the version of the truth; as the wrong understanding, the belief learned in the same streets when they hid something else (A gets B's, B
    C's, C D's, D A's); read by conditions U1 to U4 of section 4. No outcome of it counts as a pass.
20. **The exploration of step 3** (09:29, plan section 15). Acting on what it learned by watching, the planner has 14.0% less total time than with the
    usual belief [−22.2, −5.5] and closes 92% of the way to the truth; it ruins 8 days instead of 44. Acting on what was learned in the wrong city, it is worse than with the
    usual belief (+21%) and ruins 111. All four conditions U1 to U4 would be met. It is an exploration on used days, so it
    counts as no pass. One more check, fixed before it runs: calm days.
21. **Learned belief on calm days: no harm** (09:40, plan section 15). Full test suite: 376 passed, 5 expected failures.
22. **For the decision on step 2** (started 09:46): would more days watched read back how firmly the largest road goes first? 48 new cities on the six
    validation districts, watched for 12, 24, 48 and 72 days. The exam cities are not used again.
    Result (10:16): 0.71, 0.84, 0.90 and 0.88 after 12, 24, 48 and 72 days. Twice the days help, more do not; the exam's cities are harder to
    read, so 48 days need not be enough there.
23. **Two lost days in Toronto-Downtown** (10:28). Not the belief: the same belief with other random guesses of the planner locks the city up in one run of
    seven; on the other day even the truth ends anywhere between 999 and 3,098 veh-h. A weakness of the planner on knife-edge days, left open.
24. **The open question of decision 16, tried** (10:30): a network that gets the better junction evidence, day by day and one group at a time.
    An exploration on imagined and stored validation cities; nothing in the repository depends on it.
    Result (10:52): **a tie.** Vehicles misplaced on the 48 stored cities: rule 29.0%, three networks 28.5, 28.7 and 28.7%. Shown the better evidence, the
    networks find more of the real priorities (about 790 instead of 503 of 1,537) and believe in more that do not exist (about 750 instead of 470). So
    the networks of the exam lost by worse evidence, not because they are networks. The trial's script is not kept.
25. **Leak audit** (10:53). What the learner is given is identical for a city that hides its share, advice or right of way and for one that does not; a test
    now guards it. A strong capacity drop lengthens one very short link of 78, which the engine needs; written into the plan.
26. **Several behaviours hidden at once** (fixed 10:55, before it ran). The exploration of decision 20 had cities that hide one thing each. Now 24 new cities on
    the six validation districts with all four behaviours drawn at random, 24 days watched, up to four new days near a jam in each. Read as before: learned against
    the usual belief, the truth and the reflex. Small and on validation districts, so an exploration; no pass is claimed.
27. **GitHub's checks had been failing since 07:05** (found 10:55). The new tests assumed city maps, osmium and optax, which that machine does not have; everything
    passed here. They now run on a small grid; the three that need a real district and the one that trains a network are skipped where those are missing.
    Result (11:15): 96 days. Learned against the usual belief −10.0% [−18.7, −2.9], 90% of the way to the truth; one day ruined instead of three. Plan, end of
    section 15.

## Where things stand (25 Dec 2026, 11:20)

| | |
|---|---|
| The planner *told* the truth, 680 unused days near a jam | **passed**, −15.3% total time against the usual belief; both checks on it met |
| Step 2, learning a city by watching it, 108 unseen cities | **not passed**, three of four conditions |
| Step 3, acting on what was learned | explored on used days (−14.0%), on calm days (no harm) and in cities that hide several things (−10.0%); **no exam, no pass** |
| Sealed and untouched | Rotterdam, Lisbon, Taipei; the second half of the screened days (dates 88 to 99) |
| Tests | full suite 377 passed, 5 expected failures (11:18) |

**For the project lead:**

1. Step 2 failed on reading *how firmly* the largest road goes first. Either repeat it with 48 days watched on new cities, or accept the coarse reading,
   because the flow does not seem to need more (city D in section 15 of the plan). Both are changes to the plan, so not mine to make.
2. Then: open step 3's exam on the sealed cities?
3. The planner still has bad luck on knife-edge days (decision 23). Worth repairing before that exam, on used days only?

Left on this computer and not in the repository: practice data in `data/watching` (610 MB). `v4` holds what the networks in `models/learned_belief.npz` were trained on;
the rest is from trials and can go.
