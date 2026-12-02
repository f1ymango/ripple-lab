# Phase 0 data-source survey

**Date:** 28 Nov 2026. **Purpose:** choose a real-data anchor for Ripple Lab's
first focus — **A** (keep bottlenecks from breaking down: metering, speed
limits, lane control) and **C** (incident response) — by picking the place
with the most useful open data rather than the hardest terrain.

The survey is from public documentation and web search. Nothing has been
downloaded yet. Items marked **check** must be confirmed before use; licence
terms are summarised, not legal advice.

## What the anchor needs

1. Dense, frequent loop-detector data (1 minute or better) on a motorway
   network with on- and off-ramps.
2. **Control state**: what speed limits, lane closures or ramp meters were
   doing at each moment. Without it we can see traffic but not the lever, and
   cannot test whether a predicted ripple followed a real change.
3. Incident and roadworks records with times, to serve as natural experiments.
4. A long history, and terms that allow research use and publication.
5. A road network that can be built from open geometry (OpenStreetMap or an
   official network file).

## Candidates

| Source | Traffic data | Control state | Events | Access and terms | Fit for A + C |
|---|---|---|---|---|---|
| **Netherlands — NDW** (Nationaal Dataportaal Wegverkeer) | Minute data (speed, flow, travel time) at over 100,000 locations, real-time and historical ([NDW open data](https://english.ndw.nu/our-data/i-want-to-use-open-data), [DEXTER](https://english.ndw.nu/products-and-services/dexter)) | **Matrix sign states** (`Matrixsignaalinformatie.xml.gz`), refreshed every minute, plus a monthly shapefile of sign locations ([NDW FAQ](https://docs.ndw.nu/en/faq/beeldstanden/)) | Incidents and roadworks feeds (**check** exact datasets) | Open data; no availability guarantee or service desk ([NDW FAQ](https://docs.ndw.nu/en/faq/beeldstanden/)). **Check** licence text and how far back the open history goes ([historical data](https://docs.ndw.nu/en/handleidingen/DEXTER/)) | **Best overall**: dense motorway network, widely used variable speed limits and lane control, and the lever state is published |
| **California — Caltrans PeMS** | About 40,000 detectors at 30-second resolution, over ten years of archive ([Caltrans](https://dot.ca.gov/programs/traffic-operations/mpr/pems-source)) | Ramp metering is extensive in California; whether meter rates are in PeMS is **check** | Incidents integrated in PeMS ([Caltrans](https://dot.ca.gov/programs/traffic-operations/mpr/pems-source)) | Free account (**check** terms). Detector quality is uneven, so data cleaning is part of the work | Strong for metering and incidents; long history |
| **Minnesota — MnDOT RTMC** (Twin Cities) | Raw 30-second loop data, daily archives hosted by UMN Duluth ([archive](https://www.d.umn.edu/~tkwon/TMCdata/TMCarchive.html)); public JSON feed used by the Metropolitan Council's `tc.sensors` package ([GitHub](https://github.com/metropolitan-council/tc.sensors)) | Ramp meter logs not found in the search; **check** with MnDOT | **Check** | Openly downloadable; **check** terms | Good second freeway site. Its 2000 ramp-meter shutdown study is a famous natural experiment; whether the archive covers that period is **check** |
| **I-24 variable speed limits** (Nashville; added 29 Nov 2026) | Dataset from a field-deployed variable speed limit system, published with offline RL code ([GitHub](https://github.com/Lab-Work/i24-vsl-orl)) | Speed-limit states (**check** contents) | **Check** | **Check** licence | Direct real-world evidence for speed-limit control (E1b's lever) |
| **UTD19** (ETH Zurich) | About 23,500 urban detectors in 40 cities, 3–5 minute data ([UTD19](https://github.com/ambuehll/UTD19), [ETH record](https://www.research-collection.ethz.ch/entities/researchdata/bfb14ee7-82c8-4357-a293-3bf18d8f93f9)) | None | None | CC BY-NC-SA 4.0 plus registration; keep data out of this MIT repository | Not A + C; the best source later for urban networks and testing generality (problem B) |
| **pNEUMA** (EPFL, Athens) | Drone trajectories of about half a million vehicles over five days ([EPFL](https://open-traffic.epfl.ch/)) | Signals not published (**check**) | None | Licence stated inconsistently (CC BY-NC 4.0 vs CC BY 4.0) on the download page; **check** | Later: microscopic calibration of urban queues |
| **Hong Kong — DATA.GOV.HK** | Strategic and major road detectors; the alpha's loaders already handle them ([`docs/02-data.md`](https://github.com/f1ymango/ripple/blob/main/docs/02-data.md)) | Not published | Special Traffic News, with an archive and a labelled sample from the alpha | DATA.GOV.HK terms | Keep as a regression and natural-experiment case; not the primary anchor |

## Recommendation

1. **Primary anchor: the Netherlands (NDW).** It is the only candidate found
   that publishes the state of a control lever (matrix signs: speed limits and
   lane closures) alongside minute-level traffic data. It covers a mature,
   well-designed motorway network.
2. **Secondary: California PeMS** for ramp metering and long incident
   histories, once an account is set up.
3. **Later:** UTD19 for urban networks (problem B), pNEUMA for microscopic
   calibration, Hong Kong as continuity with the alpha.

## Next checks (before any download)

- Read NDW's open-data licence and confirm research use and publication of
  derived results.
- Find how far back NDW's open history goes for minute data and matrix-sign
  states. If only recent data is open, start a small archiver early so a
  history builds up.
- Confirm which NDW feeds carry incidents and roadworks, and whether ramp
  metering states are published.
- Pick one Dutch motorway section with ramps, frequent incidents and
  matrix-sign use as the first real-data case.
- Estimate download volumes before fetching anything.
