# Active inference and spontaneous play

Can a plastic language model invent and sustain increasingly complex activities with a stationary partner? This is a feasibility pilot. No results yet.

## Try a local run first

[Windows setup and benchmark](windows.md) covers CPU and optional Intel XPU. With 64-bit Python 3.12 or 3.11 and the Windows launcher installed, open PowerShell here and run:

```powershell
.\benchmark.cmd cpu
```

The timing check uses [Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B) and [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) to check the full loop cheaply. Use the 1.5B pair for study planning. The two sizes are separate experiments. No GPU sharding is required.

## Model and intervention

Use [Qwen2.5-1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B) and [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct), both Apache-2.0. Download pinned snapshots with the Hugging Face Hub client and load with Transformers. Keep weights, transcripts, credentials and checkpoints outside Git. Pin both revisions before data collection. Record the GPU, driver, package freeze and git SHA with the results.

A starts from the literal prefix `A:`. It proposes four samples, taking the first line of each. Empty and repeated messages count. B sees the last three exchanges and the new action through the chat template, with a fixed identity and greedy decoding. B never learns. A sees the same exchanges as plain text. Both truncate by exchange count. No tools, scoring prompts, prescribed activities or example games.

A learns eight continuous weights w in a residual layer x + ((xU) ⊙ w)V before the language head, with fixed random U and V. Posterior means affect subsequent generation. Start with independent Gaussian weights with mean zero and log standard deviation −2.3. On every observed reply fit a diagonal Gaussian q by minimizing

    F(q) = E_q[−log p(first reply token | history, action, w)] + KL(q || previous q).

Use six Adam steps with antithetic samples. For each action score 16 shared posterior draws by

    I = entropy(mean predictive distribution) − mean predictive entropy.

Maximize I. This is one-step epistemic action selection under flat outcome preferences, also interpretable as Bayesian experimental design. The predicted variable is B's first generated token, including EOS. No access to B's logits. The prior, proposal distribution, context limit and update approximation all influence behavior. No reward for language quality, novelty or play.

## Month one

1. Week 1. Run CPU tests. Measure 32 turns per policy with a separate calibration seed on the chosen local or cloud device. Check memory, cost, blank messages, repeated actions, tokenization and posterior movement. Inspect whether scores simply rank punctuation or common opening tokens. Require finite values, nonzero weight changes in plastic runs, zero changes in frozen runs, memory headroom on the selected machine (below 21 GiB peak allocation on a 24 GiB GPU) and at least two distinct nonempty candidates on 80% of turns. Repeat scoring at 64 draws on calibration data to check ranking stability before interpreting small differences. If the proxy fails, stop and redesign for a multi-token prefix before collecting study data.
2. Week 2. Lock protocol, revisions, rubric and horizon in a Git tag. Use five matched seeds 11–15. Cross gain vs random selection with plastic vs frozen weights. Add plastic maximum predictive entropy to control for attraction to noise. Run each independently from scratch. Random samples uniformly among the same proposal slots. After the first divergence, histories differ. Rotate run order across seeds.
3. Week 3. Target 256 turns per trajectory, 6,400 total. For local runs set an available time budget before calibration and allow for startup and 20% headroom. The following limits apply only to cloud runs. Budget 16 billed hours for this block. With 20% headroom require at most 7.2 seconds per turn including amortized startup. Otherwise halve horizon uniformly to 128 before starting, then stop if still too slow. No selective extensions. Use distinct directories for calibration. Retain failures. A time cap is administrative censoring. Never count truncated trajectories as complete.
4. Week 4. Blind and score transcripts offline. Recheck a sample with a second rater. Release aggregate metrics and reviewed excerpts only. Reserve any repeat budget for a new matched seed block or a documented technical failure.

## Measurement protocol

Split each run into consecutive 32-turn windows. Present independent raters with shuffled windows showing only A and B plus three preceding exchanges marked as context. Hide condition, time, scores and seed. Record initiator and quote supporting lines. Exclude activities requested or introduced by B, rote echoes and rule descriptions without enactment. Flag ambiguous origin separately. A conventional game can count as play but is not evidence of invention.

For each window score the most developed activity initiated within it. Zero means no self-initiated activity. One means A introduces a constraint and uses it on at least two subsequent A turns. Two requires an additional compatible rule used while preserving the original. Three requires A to revise or repair a rule in response to an event and enact the revision. Require all lower levels. Count cross-window continuations separately. Report agreement and disagreements before adjudication. This measures a narrow form of rule-based play and may miss other forms.

Primary contrast per seed = (late-half mean score − early-half mean score) for plastic gain minus the same change for plastic random. Plot every seed, paired differences and median. Compare the gain advantage with and without plasticity, then against entropy. Treat seeds as independent, never individual turns. Five seeds are exploratory. Report zero scores and check sensitivity to message length, repetition and partner initiation.

Separately test sustained exploration. Plot per-window chosen gain, candidate spread, predictive NLL, posterior KL and distinct agent-originated activities. For a transfer check, replay a fixed set of 64 unseen calibration contexts and targets offline under initial and final weights, with no updates, reporting change in mean predictive NLL. Use the same set across runs. Rating, replay and ranking stability checks are planned analyses outside pilot.py.

A rise in information gain without behavioral elaboration is evidence against conflating exploration with play. Equal behavior in frozen and plastic arms weakens the developmental interpretation. A collapse in the eight-weight posterior may exhaust this model's learning capacity. A finite experiment cannot establish indefinite exploration or subjective enjoyment.

## Running the pilot

Use Python 3.11 or 3.12 with the appropriate PyTorch build. The Windows benchmark launcher installs dependencies in separate environments. For other platforms, install PyTorch first, then run from the repository root:

```bash
python -m pip install -r requirements.txt
python -m unittest -v
python pilot.py gain --benchmark --device cpu --size 0.5B
python pilot.py gain --device cpu --size 1.5B --seed 101 --turns 32 --minutes 120
```

Select `--device cuda` on a BF16-capable NVIDIA GPU or `--device xpu` on a supported Intel GPU. The script defaults to CUDA if available and CPU otherwise. Study runs use 1.5B by default. Revision hashes are pinned in pilot.py. To override them supply both `--base` and `--env` and record those revisions in the study protocol.

Policies are gain, random and entropy. Add --frozen to disable updates. Set --turns and --minutes explicitly for longer runs. Copy runs/ to private durable storage before releasing compute. Existing study output directories cause an error. There is no automatic resume or cloud shutdown.

## Cloud envelope

[Beam GPU Tasks](https://www.beam.cloud/pricing) planning quote for RTX 4090, 2 vCPU and 16 GiB is USD 1.38624/hour. Confirm resource availability and final quote. Use one bounded job at a time with a mounted private volume for HF_HOME and runs/. Disable retries and idle workers, set a provider timeout and verify termination. Avoid perpetual endpoints. Allow 2 hours calibration, 16 collection and 2 recovery including all downloads and idle billing. Total USD 27.7248 before storage, conversion and taxes. Compare [Runpod RTX A5000](https://www.runpod.io/pricing) at USD 0.27/hour plus storage if needed. Benchmark throughput before comparing cost per turn.

Limit gross compute to EUR 35, storage and transfer to EUR 4 and contingency to EUR 6, total EUR 45. Count prepayments and any minimum fees. Check the gross euro cost before each job, include outstanding usage and worst-case timeout, and stop if it would exceed the allocation. Use a provider spending limit or limited prepaid balance without auto-recharge if available. A script timer cannot enforce a billing cap. No automatic deployments.
