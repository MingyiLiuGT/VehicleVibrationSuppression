Current third-round controller and submission evidence — 6 December 2026

DEPLOYMENT
Use Controller in controller.py. The sole proposed NN is the eight-mass policy,
exactly specialized to one output at a held mass. Selected weights are unchanged:
results/nominal1.npz
SHA-256 d635c1a01b64e590436790906708654ca0e5366c1bf39824e234a3caf29d199f
prepare(mass, initial_state, reference, policy_mass=None,
        velocity_delay_samples=0, observer_scale=.1) establishes held load.
held_action(velocity, preview, current_road=None, preview_offset_s=0.) returns
projected and raw force. velocity contains body/wheel vertical velocities.
Current road height and preview must refer to the same road-coordinate origin.

preview_offset_s is the first received elevation timestamp minus control time.
Two previous frames cover leading gaps up to 20 ms; delayed frames extrapolate
only their missing far-horizon endpoint. The parked road height covers startup.
If current_road is supplied, it must already refer to the current timestamp.
Otherwise the aligned preview's first value drives the predictor.
Known integer velocity latency is set once in prepare. The delayed innovation
uses its measurement-time prediction, then propagates through recorded applied
inputs. One-sample (10 ms) latency is evaluated; unknown delay is not estimated.
changing_load_action(nominal_state, preview, mass) retains the gravity-consistent
dynamic mode. RLS and operating-mode selection remain external.

FINAL CHOICES
The four-state predictor retains the MPC objective and nominal noiseless response.
Its wheel acceleration design scale changes from .2 to .1 m/s^2; the body and
velocity scales remain .002 m/s^2 and .001 m/s. Of the three candidates (.2/.1/.05),
.1 is the smallest change that passes the joint plant/predictor vertex check while
keeping noisy/reference development family costs within 1% of the preceding gain.
Selection uses only the local grid and fresh synthetic development roads.
results/final_check/selection.json was frozen before confirmation; --select
reconstructs the decision without changing that record or reading test results.
The maximum local radius is .998997 over eight masses, the parameter vertices and
zero/compensated one-sample latency. This finite grid is not a global certificate.
Sixty-second unforced nonlinear runs connect local modal growth to the preceding
gain's sustained oscillation and the selected gain's decay at the adverse corner.

At 255/345 kg over all 24 measured segments, 10 ms velocity-delay compensation
reduces mean RMS from .0570 to .0156 m/s^2. Combined ks -10%, cs -20%, kt -10% and
mass error +2 kg gives .1065 -> .0669 m/s^2 after gain adjustment. Current-road
white noise .5 mm gives a modest tradeoff (.1307 -> .1358 m/s^2). An OPTIONAL
sensing experiment averages up to three received observations of the same road
point: independent-frame noise gives .1389 -> .0827 m/s^2, but fixed-profile
errors persist. Averaging is not a required stage of Controller. All cases,
including adverse outcomes, are retained. Fresh confirmation uses four new roads
per synthetic family after the selection was frozen.

With reference error +/- .2 mm and velocity noise .001 m/s, measured-road mean RMS
is .0157 m/s^2 and flat-road RMS force 6.2–6.6 N. The original MPC objective and
neural weights are unchanged. Known road timestamp alignment recovers .532 ->
.196 m/s^2 on the original eight common-shift roads.

LEARNING AND DATA
Six matched 300-epoch continuations separate additional training, deployment-aware
fitting and mass-difference supervision. Raw/deployed objectives use weights 0, 1
and 25 with identical checkpoint, data, order, augmentation and final epoch.
Extra training: test action RMSE 2.724 -> 2.703 N. Deployed objective at weight 25:
2.703 -> 2.577 N. Deployed weight 0 -> 1: difference RMSE .961 -> .930 N and action
RMSE 2.428 -> 2.438 N. Family mean closed-loop cost changes from the starting
checkpoint remain below .7%. The selected weight-1 model is unchanged. Table 6
also retains the from-initialization 0/25 and fair mass-input architecture study.

The independence audit regenerates every training/validation/test preview window,
checks road grouping and paired-label lineage, centered/sign-equivalent duplicate
windows, and training-only normalization. It finds no cross-split overlaps.
Development and fresh confirmation use distinct nonzero road windows; zero
sections before/after bumps and flat roads are intentionally identical. The 24
measured segments come from ONE source road with distinct evaluation intervals;
run-in/preview padding can overlap. Existing tests are regression evidence after
repeated revisions, distinct from the fresh frozen synthetic confirmation.

COMPUTATION
Mean MPC/NN latency ratios: 3.42 held load and 5.93 adaptive with workspace reuse,
warm starts and all model/factorization updates. Complete held paths including
nonzero road alignment give 2.61; adding velocity-delay compensation gives 2.44.
Preparation is separate from driving. Same measurements and recorded applied
forces drive both predictors in timing replay. All observations are retained.

REPRODUCTION FROM REPOSITORY ROOT
  python revision3/robustness/run_reproduction.py --smoke
  python revision3/robustness/run_reproduction.py --audit-only
  python revision3/robustness/run_reproduction.py --full --output replay_results/final
  python revision3/robustness/run_reproduction.py --full --train --output replay_results/retrained
Smoke replays 29 full trajectories, including old comparisons, current control,
reference error, road alignment, velocity-delay compensation, combined uncertainty,
frame averaging and new confirmation roads. Outputs go outside archived results.
--full regenerates the focused studies, including rejected alternatives.
--train also repeats five refinement candidates and six matched continuation arms.
Timing runs last and alone. Absolute latency depends on the machine and load.

Figure 1 can be regenerated independently, without rerunning experiments:
  python revision3/robustness/framework_diagram.py
This writes vector PDF/SVG and a 600-dpi PNG to results/final/figures. It uses
ReportLab, the DejaVu fonts distributed with matplotlib, and Poppler pdftoppm.

CODE AND RESULT MAP
framework_diagram.py                 Vector Figure 1: model and control signal flow
controller.py / driving_observer.py  Current NN and four-state driving predictor
reference_observer.py                Original predictor implementation/comparators
preview_alignment.py                Timestamp resampling and two-frame buffer
predictor_final.py                   Three gains, delayed innovation, noise study,
                                    frozen selection replay and 60-s transients
predictor_sensitivity.py             Preceding broad sensitivity and rejected trials
refinement_ablation.py / evaluate    Matched 2 x 3 final-stage training comparisons
benchmark.py / aligned_benchmark.py  Main and timestamp-compensated software timing
data_independence.py                 Data provenance and split audit
final_check_audit.py                 Independent dynamics/input/delay reconstruction
results/final/                       Current main experiments, timing and figures
results/final_check/                 Current development, 4,320 matched tests,
                                    480 fresh tests, 16 long runs and 48 alignment runs
results/final_check/preceding/       Affected results before the gain change
results/final_round/                 Retained preceding sensitivity/learning study

Other scripts retain reference, calibration, factorial, physical/inertial and
architecture studies. Protocol JSON files specify complete settings. F/H/T use
the same calibrated predictor and differ only in policy interpolation mass;
continuous RLS uses the dynamic reference mode. Contact/travel use the physical
plant; every controller retains +/-500 N projection. No road is removed.

PUBLICATION FIGURES
Eight final manuscript figures are in publication/figures at the repository root.
Run python reproduce.py figures to redraw the numerical figures. Figure 1 retains
the author-edited vector artwork; the half-car schematic retains its original image. See the main README
for the distinction between published inputs/summaries and local dense traces.
