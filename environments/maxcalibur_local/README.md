# Maxcalibur local battle environment

Play one Gen 9 Random Battle against the project's pinned tactical policy through Prime's Verifiers SDK. A task fixes the team pair, battle seed and player seat. Both seats appear in each pair. The opponent in this first environment is tactical. The separate F74 benchmark uses Foul Play.

The model receives its own team and condition, new events visible to its seat, the turn, request ID and legal choices. It can return a legal integer or a JSON object such as `{"action": 2}`. The simulator checks the request and advances both sides. A terminal win scores 1, a draw 0.5, and a loss 0. Two invalid replies in one battle forfeit for 0. An unfinished episode has an `unresolved` metric and no named battle reward. A trainer should explicitly filter unresolved episodes before computing targets. The run ends at a 240-turn simulator cutoff or a 500-interaction bound.

## Try it from the prepared Maxcalibur checkout

The checkout supplies Node.js, the compiled pinned Showdown simulator and its team generator. Python 3.11–3.14 and Verifiers 0.4.1 are required. The local qualification used Python 3.13. Override `MAXCALIBUR_ROOT` with the repository path if installing outside the checkout. From the repository root, these commands use the already prepared local environment and a scripted agent.

```sh
artifacts/reviews/f74-replay-policy-v1/verifiers-venv/bin/python scripts/smoke-local-rl-env.py
artifacts/reviews/f74-replay-policy-v1/verifiers-venv/bin/vf-validate maxcalibur-local --only-setup True --runtime.type subprocess --max-concurrent 1 -o /tmp/maxcalibur-vf-validation
```

In a fresh Python environment, install the package with `python -m pip install -e environments/maxcalibur_local`. Load it programmatically with `from maxcalibur_local import load_environment`, then `env = load_environment(split="development", pairs=4, seed=74003)`. For training tasks select `split="train"`. Keep evaluation pairs out of training.

## What has been exercised locally

- The SDK discovered the package and validated setup on eight tasks.
- A scripted player finished both sides of two team pairs. Repeating the first battle reproduced the observation transcript exactly. Separate checks covered an invalid-action forfeit and an unfinished interaction.
- The real `vf-run` runner used a scripted chat-completions service on loopback with the subprocess runtime. Both games finished naturally. Its persistent traces contained all 45 legal decisions, zero invalid replies and a battle score of zero for each loss. The switch from SDK smoke tests to this runner exercises the real trace-writing path.
- See [the recorded checks](../../artifacts/reviews/f74-replay-policy-v1/rl-smoke.json) and [the runner's two traces](../../artifacts/reviews/f74-replay-policy-v1/sdk-loopback/maxcalibur-local+maxcalibur-local--local-policy--null--14a0ca0d/traces.jsonl).

For a hosted pilot, bundle the pinned simulator and team generator, validate on the target Linux architecture, and confirm that a complete rollout reaches a scored training update with intact masks. Hosted deployment, learned-policy performance and training throughput remain unmeasured. The local checkout does not require a Prime account.
