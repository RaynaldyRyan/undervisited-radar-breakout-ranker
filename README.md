# Undervisited Radar entry

`main.py` reads a snapshot of game records from `/input/<id>.in` and writes
`{"ranked": [...]}` to `/output/<id>.out`: up to 10 eligible games
(visits < 25,000) ranked by estimated probability of reaching 100,000
visits within 30 days.

The model is an ensemble of two regularized logistic regressions over
mechanistic features (required daily rate, shrunk log-growth slopes,
duration-limited projections, launch/spike shape, favorites/session
staying power, and platform drift from established games), fitted on the
12 public practice snapshots with leave-one-snapshot-out validation. The
pick count maximizes the expected pass rate over the score bars; a
strongly negative platform drift returns an empty list.
