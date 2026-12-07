Unified controller study — third review round, 4 December 2026

DEPLOYED METHOD
There is one proposed mass-conditioned NN, at
  ../load_study/results/wheelhop/policy_final.npz
SHA256: 1afed42b69adb8106bf2d5dacce977ff8f6d7544b42d206b762d8e65d537617c
The ordinary mass-input model is a matched comparison, not a second main
control design. No reported plant, teacher, actuator or final weight changed.

controller.py gives the common deployment interface. prepare(mass, reference)
uses calibrated mass and the independently observed settled reference;
held_action uses the exactly specialized NN. changing_load_action receives
the causal RLS mass and nominal-reference physical states. The existing
gravity-consistent Estimator and static calibrate routines are reused.
components returns the nominal 300 kg action and the exact mass correction.
These are two terms in the same shared network, not two neural branches.

FOCUSED RESEARCH
The existing paired MPC labels are reused, with their original splits.
A training-only SVD of action differences motivates two correction components.
The common nominal action and two coefficients share the 34–128–128 hidden
map. A full seven-component residual control separates compression from the
effect of the training objective. Both start from the validated policy and
receive 300 matched epochs, final-epoch retention, existing sign/height
preprocessing and zero-equilibrium correction. Their objective supervises
the nominal action and projected action differences with weight 25. These
exploratory candidates are distinct from the previously matched 0/25 loss
and architecture ablations, which remain unchanged.

Both candidates are stored with component coefficients and an algebraically
expanded eight-output matrix so the existing simulation driver can be reused.
benchmark.py evaluates the actual three-output computation as well. Expansion
agrees within 4e-13 N. Full residual reparameterization agrees within 3e-13 N.

SELECTION AND FINDINGS
screening.json records numerical eligibility on 60 fresh development cases
(300 trajectories across five candidate models), before held-out confirmation.
The two-component model passed the compression noninferiority screen. It
changed aggregate development cost by -0.0271%, with a +0.470% wideband-family
change, and reduced high-band validation action RMSE from 0.5375 to 0.4158 N.

deployment_decision.json separately records the engineering choice to keep
the validated nodal policy: development control gains were negligible, both
held-load graphs are 34–128–128–1, and the compact model introduces a fitted
mass basis. This decision was recorded before analyzing the confirmation
results. Numerical eligibility alone is not claimed as a deployment benefit.

Confirmation retains all 68 roads at each of 255 and 345 kg: eight sine,
12 multisine, eight bump, 24 measured, eight low-excitation and eight flat.
Four frozen networks and true-mass MPC give 680 trajectories. Compact-versus-
retained family mean cost changes on nonflat roads are all below 0.3%; the
slight improvements are retained. No measured profile trained the candidates.
No weight, mass range or road was retuned after the development decision.

Inference-only timing has 5,000 calls per path with rotated order and no
removed observations. Held-load means are 10.915/10.905 microseconds for the
retained/compact models. Changing-mass means in these implementations are
17.651/19.899 microseconds. These exploratory inference timings are distinct
from the manuscript's unchanged complete held/adaptive NN-versus-MPC timing.

RESULT MAP
results/protocol.json                 Prespecified exploration and screen
results/training_structure.json       Training-label singular values
results/residual{2,7}*.npz             Frozen candidates and initializations
results/residual{2,7}_history.csv      Validation history in centered coordinates
results/residual{2,7}_report.json      Final deployment-corrected validation
results/development_per_road.csv      Every new development outcome
results/screening.json                Numerical compression eligibility
results/deployment_decision.json      Sole deployed controller and rationale
results/confirmation_per_road.csv     Every held-out outcome and metric
results/confirmation_traces/          Full physical trajectories
results/confirmation_summary.json     All family means
results/inference_samples.csv         Untrimmed latency observations
results/inference_summary.json        Mean, P95, maximum and equivalence
results/interface_verification.json   18,400 held and 110,400 dynamic samples
results/audit.json                    680 trajectory checks, 30 exact replays
results/training_replay.json          Both trained weight files reproduced exactly

REPRODUCE FROM THE PROJECT OR EXTRACTED ARCHIVE ROOT
  python new_code/revision3/unified/verify_controller.py
  python new_code/revision3/unified/audit_replay.py --report /tmp/unified_audit.json

For a fresh research output, keep the same UNIFIED_RESULTS value for each
command below, outside the archived results folder:
  export UNIFIED_RESULTS="$PWD/replay_results/unified"
  python new_code/revision3/unified/residual_study.py
  python new_code/revision3/unified/evaluate.py development
  python new_code/revision3/unified/evaluate.py confirmation
  python new_code/revision3/unified/audit_replay.py
  python new_code/revision3/unified/benchmark.py
Run timing after the other numerical jobs finish. Absolute latency depends
on platform and system scheduling. The historical deployment decision is
documented, not silently replaced by a new numerical screen.

The manuscript changes are in paper 3/revision_work/unify_manuscript.py,
called by build_manuscript.py. Figure 1 is generated by further/figure_framework.py.
The other ten embedded figures, all six numerical tables, references and
existing numbered equations remain identical to the immediately preceding
delivered manuscript. Equation (10b) is a new editable Word equation.
