# Undervisited Radar — Rank the Next Roblox Breakout

An offline program that reads one snapshot of Roblox game records and
writes a ranked shortlist of the small games (under 25,000 visits) most
likely to pass 100,000 visits within the following 30 days.

## How it works

1. **Features.** Each eligible game gets 46 features: its scale (total
   visits, favorites, session length, age), its trajectory (7- and
   14-day log-slopes, half-to-half growth, acceleration), its history
   of zeros and age, a 30-day projection under four scenarios (grow /
   signed trend / plateau / decay), staying-power signals (favorite
   rate × session length, post-peak position), and week context shared
   by the whole snapshot.
2. **Forecast.** A ridge regression fitted on the 12 public practice
   snapshots predicts log(final visits after 30 days). The scenario
   rate is the 7-day slope shrunk toward a week-conditioned prior and
   then capped, because extreme observed slopes are spikes that die
   rather than growth that compounds; the slope features are winsorized
   for the same reason.
3. **Calibration.** The prediction becomes a breakout probability
   through a Platt-calibrated sigmoid over
   (prediction − ln 100000) / sigma, with a per-group residual sigma.
   Games are ranked by their calibrated logit.
4. **Week kind and list length.** The week is classified (none / quiet
   / normal / viral) from a strength index built on the cohort's
   median slopes and median half log change. An empirical count prior
   per week kind is pooled with a Poisson-binomial distribution built
   from the candidates' logits, and the list length k (including 0,
   the empty list) is chosen to maximise the mean probability of
   passing the bars 0.2 / 0.4 / 0.6 under the joint count model.

## Files

- `main.py` — the entrypoint (pure Python standard library, deterministic).
- `weights.json` — the fitted ridge weights, calibration, week-class
  centres and count prior. Validated strictly on load; no silent defaults.
- `CHECKLIST.md` — the design, the validation numbers and the honest
  weaknesses.
- `TEST_RESULTS.md` — the measured results.

## Running it

The entry reads every `*.in` file in the input directory and writes the
matching `*.out` file to the output directory:

```
MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output python3 main.py
```

Without those variables it uses `/input` and `/output`. The answer is
`{"ranked": [...]}` with at most 10 game ids, or an empty list when the
model believes nothing will break out. Runtime is ~0.2 s per snapshot
on one CPU, well inside the 2 s cap.

## License

MIT — see `LICENSE`.
