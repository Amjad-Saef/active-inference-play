# Benchmark on Windows

Use this check to decide whether you need a rented GPU. It runs locally. No cloud account, API key or CUDA installation is required.

## First run

1. Install 64-bit Python 3.12 or 3.11 with the Windows Python launcher (`py`). Download or clone this branch, extract the ZIP if needed, and open PowerShell in the folder containing `benchmark.cmd`.
2. Connect AC power, close memory-heavy apps and run the command below. The first run creates a project-local Python environment, installs PyTorch and dependencies, and downloads about 2 GB of model weights from Hugging Face. Keep room for the environment and cache as well. The model cache normally lives under your user profile.

```powershell
.\benchmark.cmd cpu
```

3. Wait for 10 turns. Each includes four proposed actions, information gain scoring, a reply and six optimizer steps. The first two turns are warm-up. The script prints the results and saves a fresh folder under `runs/benchmarks/`. To share timing data, use just `summary.json`. Keep transcripts and weights local.
4. If the run succeeds, repeat with the 1.5B pair before deciding on a full study. This downloads about 6.2 GB of additional weights.

```powershell
.\benchmark.cmd cpu 1.5B
```

## Optional Intel GPU comparison

On Windows 11 check the [Intel PyTorch 2.11 driver prerequisites](https://www.intel.com/content/www/us/en/developer/articles/tool/pytorch-prerequisites-for-intel-gpu/2-11.html) for your hardware. Check for the appropriate graphics driver from your laptop manufacturer. Integrated graphics use [shared RAM](https://www.intel.com/content/www/us/en/support/articles/000020962/graphics.html).

```powershell
.\benchmark.cmd xpu
```

This uses a separate environment and reuses the same model cache. It requests Intel XPU explicitly. If PyTorch cannot see the device or an operation fails, the CPU command still works independently. Try `.\benchmark.cmd xpu 1.5B` only after the smaller run succeeds. The CPU uses FP32, Intel GPU uses FP16, and the adapter parameters use FP32. Random draws, precision and generated text can differ across backends. Compare end-to-end practicality. Use the same backend, precision, model pair and revisions for all arms in a scientific comparison.

## Reading the numbers

- Confirm 10 completed turns, weight changes in the plastic condition, and at least two different nonempty proposals in 8 or more turns. These checks do not establish learning quality or play.
- `peak_process_gib` covers the Python process including setup. It excludes other processes and may omit accelerator allocations. Check total memory pressure in Task Manager too. Never add shared GPU capacity to system RAM.
- `seconds_per_turn` includes the optimizer and checkpoint writes. The extrapolations exclude startup. Use the projection for the actual model size you intend to run. At 30 seconds per turn, 256 turns take about 2 hours 8 minutes and 6,400 turns take about 53 hours 20 minutes.
- Run a longer calibration before committing. For example, with the CPU environment installed, use the following command. The time limit is checked between turns. A partial run reports an error and should be excluded from a complete-run comparison.

```powershell
.\.venv-cpu\Scripts\python.exe pilot.py gain --benchmark --device cpu --size 1.5B --turns 32 --minutes 120
```

If setup already completed, you can rerun Python directly with `$env:HF_HUB_OFFLINE = "1"` to use only cached snapshots. Remove that variable before downloading a different size. Use `--frozen` for the no-update control. The local timing runs are separate from the study trajectories.

## Cost decision

Estimate local hours with at least 20% slack for startup, different reply lengths and sustained laptop performance. If the time fits, there is no GPU rental expense. Electricity depends on measured power and your tariff. Otherwise benchmark the same size, precision policy and turn limits on one rented GPU before considering a larger block. Do not mix local and cloud conditions in the same comparison.
