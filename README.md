# ROAR_Competition

[ROAR Simulation Racing Series](https://roar.berkeley.edu/simulation-racing/) — Summer 2026

- Monza Map v1.1 : Best clean time 320.20s for v14 on 2026-08-21

- Monza Map v1.1 : Best clean time 320.00s for v16 on 2026-09-13

- Monza Map v1.1 : Best clean time 319.55s for v17 on 2026-09-19

- Monza Map v1.1 : Best clean time 319.45s for v18 on 2026-09-21

- Monza Map v1.1 : Best clean time 319.40s for v20 on 2026-09-23

- Monza Map v1.1 : Best clean time 319.25s for v21 on 2026-09-25

- Monza Map v1.1 : Best clean time 319.20s for v33 on 2026-12-05

## Provenance

The controller evolved through discussions and simulation trials with assistance
from AI agents, informed with the [ROAR past results](https://roar.berkeley.edu/past-results/),
and included tuning and contributions adapted from publicly reviewed repositories.

## ROAR Monza optimization results

- Era: Summer–Fall 2026 (v1–v16 tested 2026-08-21; v17–v21 tested 2026-09; v28–v32 tested 2026-11)
- Map: Monza v1.1
- CARLA client: 0.9.12
- Simulator: 0.9.12-dirty
- Scoring: official `evaluate_solution` elapsed simulation time for three laps
- Protocol for runtime numbers: fresh CARLA simulator restart per validated run

| Version | Three-lap time | Major collisions | Result | Main change |
| --- | ---: | ---: | --- | --- |
| Public starter baseline | 1658.90 s | Not instrumented | Finished | Official public starter submission, locally measured; proportional controller with 20 m/s target |
| v1 | 579.70 s | 0 | Finished | Cyclic curvature profile, braking propagation, dynamic lookahead |
| v2 | 513.75 s | 0 | Finished | 8.5 m/s^2 lateral limit, 48 m/s profile cap |
| v3 | 461.85 s | 0 | Finished | 11.5 m/s^2 lateral limit, 55 m/s profile cap |
| v4 | 426.50 s | 0 | Finished | 15.0 m/s^2 lateral limit, 60 m/s profile cap |
| v5 | DNF | 0 observed | Off track/stuck | Global 20.0 m/s^2 lateral limit, 20 m/s minimum |
| v6 | DNF | 0 observed | Off track/stuck | Interpolated global limit, 18.5 m/s minimum |
| v7 | 409.05 s | 0 | Finished | 17.5 m/s^2 lateral limit with 17 m/s minimum |
| v8 | DNF | 0 observed | Off track/stuck | 25.0 m/s^2 outside critical corners |
| v9 | 400.10 s | 0 | Finished | 20.0 m/s^2 outside critical corners; 17 m/s cap in critical corners |
| v10 | 398.05 s | 0 observed | Finished | Full 83 m/s straight envelope, one-tick gearbox launch, and validated 17.5 m/s^2 braking propagation |
| v11 | 327.70 s | 0 observed | Finished | Optimized racing line with Menger-curvature, section-specific friction, steering, and speed control |
| v12 | 321.65 s | 0 observed | Finished | Reactive three-point Menger-radius speed target, section-specific friction and heading-PID gains, 0.80 hard-brake threshold, two fixed low-brake stability zones |
| v13 | 320.35 s | 0 observed | Finished | Dense racing-line tracker: speed-scheduled + distance-based lookahead, multi-radius braking preview, exact 10-section state, localized Section-5 `distance_gain=0.24` tuning |
| **v14** | **320.20 s** | 0 observed | Finished | Section-5 `distance_gain` 0.24 → 0.245 at waypoints 1320-1359; all other v13 settings retained |
| **v16** | **320.00 s** | 0 | Finished | Bayesian-optimized steering-scale multipliers on Curva Grande (+6.4%), Lesmo 1 (+13.7%), Lesmo 2 (−4.4%), Parabolica (+3.6%), and a 0.029 brake-release boost on single corners |
| **v17** | **319.55 s** | 0 | Finished | Port to the HKU platform: hand-built racing line with 13 baked late-apex widening windows, refined per-section grip ladder, BRAKE_K 815, Section-3 dual throttle model (μ 3.65) |
| **v18** | **319.45 s** | 0 | Finished | Reliability hardening of v17 (same lap-1/2 pace to 0.05 s): counter-lobe windows at the two measured departure sites, wrap-safe lookahead indices |
| **v20** | **319.40 s** | 0 | Finished | Margin hardening at the two lobe sites: lesmo1-entry counter-lobe −0.15 → −0.25 m (×1.1 authority zone wp 893-935), S5 pre-lobe +0.25 → +0.35 m (×1.1 authority zone wp 1393-1428) |
| **v21** | **319.25 s** | 0 | Finished | Bake the TY-B steering authority (Section-1 ×1.15); 10/10 clean validation series, median 319.35 s |
| v28 | DNF | 98–103 | Crash-loop | Kink-smoothed line + ×0.70 kink-window lookahead — falsified at the Rettifilo exit; the deterministic departure became the C3 calibration target |
| v31 | **319.25 s** | 0 | Finished | C3 triggered drift-corrector on the Rettifilo-exit lottery site (per-waypoint profile-deviation discriminator, 1.25–1.35 s lead, capped steering-bias pulse); zero false fires; bit-identical to v21 when disarmed |
| **v32** | **319.25 s** | 0 | Finished | Shipping candidate: extended C3 profile — gate widened 473 → 507 so the deviation baseline covers the blend-tail escape corridor; soak 6/6 clean (319.25–319.35 s), zero drag |
| **v33** | **319.20 s** | 0 | Finished | Bake the section-4 steering cap 1.45 → 1.6 (the independent Shaan solution's clean value; 10-pair A/B vs v32 = statistical tie at pace, 20/20 runs clean, median 319.25 s) |

Best observed validated result: **319.20 seconds best print** (v33; the s4-cap screen's B side, 10/10 clean). That is an **80.8% reduction** from the starter baseline and approximately **5.2× faster**.

## Design overview

The submission is a **seven-module set** (`competition_code/`, loaded by the
unchanged competition runner):

1. `submission.py` — `RoarCompetitionSolution` orchestrates the modules once
   per simulator tick and is the only interface required by the competition
   runner; it also keeps the section state (ten calibrated ranges used for
   steering, friction, preview, and brake-recovery gain scheduling), waypoint
   progress tracking, and launch handling. It additionally arms the C3
   triggered drift-corrector and the steer-rate limiter (both env-gated;
   kill switches `ROAR_C3_ARM=0`, `ROAR_STEER_RATE_CAP=0`).
2. `WaypointLine.py` — the hand-built racing line with the widening
   windows baked as a per-point lateral-offset profile (raised-cosine
   left-normal shifts expressed per waypoint), plus the target-snapping
   used by most sections.
3. `LateralController.py` — pure-pursuit bicycle steering (4.7 m effective
   wheelbase, gain 1.5) toward the section-scheduled lookahead target.
4. `ThrottleController.py` — multi-preview curvature into grip-limited
   target speeds via the per-section μ ladder, `BRAKE_K`-projected backward
   through the braking-distance model, stateful bang-bang actuation with
   brake-hold latches and per-section throttle-recovery envelopes, and the
   Section 3 dual model with its own prediction window.
5. `SectionStats.py` — per-section live statistics used by the throttle
   model's prediction logic.
6. `SpeedData.py` — the speed-recommendation record shared between the
   throttle model's preview stages.
7. `c3_profiles_site1.py` — the baked lap-1 deviation baseline (heading
   error and CTE per waypoint) feeding the C3 corrector's discriminator
   at the Rettifilo-exit site.


## v28–v32: the reliability campaign (2026-11)

After v21 the lap was mapped to the meter and every pace lever measured
closed; the remaining value was reliability insurance, not pace.

**v28 — falsified.** Kink-smoothing the line and pulling the pure-pursuit
target nearer (×0.70) through the three kink windows departs
deterministically at the Rettifilo exit — the sixth independent
confirmation that the controller is calibrated to the v21 geometry, not
to plan sharpness. Interleaved A/B: v28 crash-loops (98–103 collisions,
3/3 timeouts), v21 controls 319.25–319.45 clean.

**C3 triggered drift-corrector — proven.** A per-waypoint discriminator
(baked lap-1 heading-error/CTE profiles) detects a real departure
1.25–1.35 s before contact and corrects with a short, capped
steering-bias pulse (authority window ×1.25–×1.41; ×1.67 over-rotates).
Zero false fires on every clean series, and it held the deterministic
v28 departure arc. Measured boundary: transients only — persistent
perturbations out-muscle any stable gain.

**v29 steer-rate limiter — validated.** Standard across 5 A/B pairs at
zero measured drag; tail insurance against gross command anomalies.

**v31/v32 — the shipping stack.** v31 = v21 + C3 (site-1 profile, gate
wp 366–473): 3/3 clean at 319.25 s, zero fires. v32 swaps in the
extended profile (gate widened to wp 507, covering the blend-tail escape
corridor): 6/6 clean at 319.25–319.35 s, zero drag, zero fires. v32 is
the shipping recommendation — v21's pace with the insurance stack on top.


## v18 Technical Analysis: reliability hardening

v18 keeps v17's performance (the lap-1/2 splits identical to 0.05 s) and
closes the three failure modes measured on it. Every fix was A/B-validated
against a captured deterministic crash, then proven across 10-run
fresh-CARLA validation series.

### The two counter-lobe windows (the line-level fixes)

**Lesmo-1 entry, `1850:1935:-0.15`.** The Roggia-exit → Lesmo-1 slalom
swings the line +4.6 → −3.6 → +5.1 m within 2.5 s at ~150 km/h (a brake
pulse at wp 842-865 unloads the rear; the steering transition then
overshoots). Clean runs peak at +4.6-4.8 m left offset; unlucky peaks hit
+5.1 m and touch the left wall — a deterministic crash (reproduced
tick-for-tick twice: t = 253.6 s, racing idx 1860, impulse ~2572). The
−0.15 m right-pull across the peak zone restores exactly that margin
(cost: +0.05 s on laps 1/2).

**S5 approach, `2890:2950:+0.25`.** The back-straight → Lesmo transition
swings −4.65 → +3.19 → −4.71 m within 3 s at ~160 km/h; clean peaks sit at
−4.35 m and unlucky ones graze the right wall at −4.71 m (grazes captured
deterministically at t = 166.6/166.7 s, racing idx 2919-2926). The key
finding: the existing L2 lobe (`2915:2985:+0.3`) arrives too late — its
raised cosine is only ~3 % through the ramp at the graze peak. The pre-lobe
peaks exactly at the graze site (+0.249 m of restored margin at racing
2921) and fades into the L2 ramp with no mid-window drift.

### Wrap-safe lookahead indices

`average_point`'s section-3/4/6 overrides computed
`next_waypoint_index = current_waypoint_idx + 22/24/28` without a modulo.
After any crash + runner respawn (which teleports the car to spawn with no
solution-side recovery in v17), the waypoint cursor stayed pinned ~1,300 m
from the car, the section state went stale, and the unmodded sum overflowed
the 2775-waypoint list — an `IndexError` that killed the process and turned
a survivable graze into a DNF. All three overrides now wrap.


## v17 Technical Analysis

### The baked widening windows (the racing line)

`WaypointLine.py` carries the hand-built 5,865-point racing line (5,593 m)
with 13 late-apex widening windows — raised-cosine left-normal shifts,
positive = left:

```
1313:1393:+0.9, 1393:1473:-0.9     sec-2 entry/apex    (R 54.5 -> 63.6 m)
 883: 963:-0.8,  963:1043:+0.8     sec-1 entry/apex    (R 37.4 -> 41 m)
4036:4116:+0.5, 4116:4196:-0.5     sec-6 entry/apex    (R 65 -> 73 m)
1688:1768:+0.3, 1768:1848:-0.3     sec-3 entry/apex    (R 50 -> 55 m)
1790:1815:+0.15                    lesmo2_in compensator (wall-margin restore)
2790:2860:-0.3, 2860:2900:+0.3     sec-4 late-apex pair
2915:2985:+0.3, 2985:3055:-0.3     L2 right-LEFT complex
```

Only apex-side windows move — exit shifts were measured to fail. Magnitude
is per-corner and narrow: each step past these values has a measured crash
boundary. The line-grip coupling is exploited: each widened corner's μ was
re-raised to its new measured cap.

### The per-section grip ladder (ThrottleController)

μ = sqrt-model grip per section: `0: 3.05, 1: 3.02, 2: 3.45, 3: 3.36,
4: 3.24, 5: 2.98, 6: 3.30, 7: 2.85, 8: 2.98, 9: 2.10`. Every value is one
step from a measured crash boundary (S1 3.03 crash-loops, S2 3.50 crashes,
S4 3.29 departs at the L2 turn-in, the S3 new-model 3.7 crashes at the
lesmo_exit). `BRAKE_K 815` sizes the backward braking projection (down
from 825 — the L2 turn-in margin).

### Measured performance

| Metric | Value |
|---|---|
| Campaign band (~30 clean fresh-CARLA runs) | 319.55–319.65 s, best print **319.55 s** |
| Lap structure | 110.25 s standing / 104.35 s flying / 104.85 s flying |
| Top speed | 257 km/h (drag-limited) |
| Per-section traverses (flying lap) | S0 21.4 · S1 9.1 · S2 8.0 · S3 16.8 · S4 4.5 · S5 7.9 · S6 11.4 · S7 1.9 · S8 15.3 · S9 7.0 s |

