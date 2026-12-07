Load physics, deployment and extended tests within the third review round

Start with ../README.txt for the current manuscript, commands and result map.
This folder is a component of revision3, not a separate review round.

load_adaptation.py and pilot.py implement parked weighing, measured equilibrium,
zero-equilibrium output correction, held-mass specialization and physical loading.
results/final contains complete dynamic-transfer, loss, reference and extended-load
experiments. results/wheelhop contains the deployed checkpoint and its coverage
training data, histories and validation/development decision.

run_reproduction.py regenerates these retained experiments in a new directory.
retrain.py regenerates matched eight-output weights 0, 1 and 25 and the final
coverage extension. smoke_replay.py replays 32 archived trajectories.

The current nine-mass study, ordinary networks, independent reference errors,
unified final-NN comparisons and updated timing are in ../further. Do not mix
earlier development summaries with final-study manuscript numbers.
