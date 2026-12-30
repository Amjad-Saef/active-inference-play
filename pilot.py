"""One independent Qwen trajectory, with optional local timing."""
import argparse
import json
import math
from pathlib import Path
import random
from statistics import mean
import sys
import tempfile
import time

import torch
import transformers
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer

# Base and Instruct, respectively. Use immutable snapshots across backends.
REVISIONS = {
    '0.5B': ('060db6499f32faf8b98477b0a26969ef7d8b9987',
             '7ae557604adf67be50417f59c2c2f167def9a775'),
    '1.5B': ('8faed761d45a263340a0528343f099c05c9a4323',
             '989aa7980e4cf806f80c7fef2b1adb7bc71aa306'),
}


def entropy(p):
    return -(p * p.clamp_min(1e-30).log()).sum(-1)


def scores(p):
    h = entropy(p.mean(0))
    return h - entropy(p).mean(0), h


def kl(mu, logsd, old, prev):
    return (prev - logsd + .5 * ((2 * (logsd - prev)).exp()
            + ((mu - old) * (-prev).exp()).square() - 1)).sum()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('policy', choices=['gain', 'random', 'entropy'])
    parser.add_argument('--benchmark', action='store_true',
                        help='Use separate timing runs, default 10 turns and the small pair')
    parser.add_argument('--size', choices=REVISIONS)
    parser.add_argument('--device', choices=['cpu', 'xpu', 'cuda'])
    parser.add_argument('--frozen', action='store_true')
    parser.add_argument('--seed', type=int)
    parser.add_argument('--turns', type=int)
    parser.add_argument('--minutes', type=float, default=30)
    for name in ['base', 'env']:
        parser.add_argument('--' + name, help='Override pinned HF commit hash')
    args = parser.parse_args(argv)
    args.device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
    args.size = args.size or ('0.5B' if args.benchmark else '1.5B')
    if args.seed is None:
        args.seed = 101 if args.benchmark else 11
    if args.turns is None:
        args.turns = 10 if args.benchmark else 32
    if args.turns < 1 or args.minutes <= 0 or not math.isfinite(args.minutes):
        parser.error('Turns and minutes must be positive and finite.')
    if bool(args.base) != bool(args.env):
        parser.error('Override both --base and --env together.')
    if not args.base:
        args.base, args.env = REVISIONS[args.size]
    if args.device != 'cpu':
        backend = getattr(torch, args.device, None)
        if backend is None or not backend.is_available():
            parser.error(f'{args.device} unavailable. Check your driver and PyTorch build or use --device cpu.')
    return args


def timing(seconds, requested):
    # Exclude two warm-up turns and all model downloads from steady-state estimates.
    measured = seconds[2:]
    result = dict(completed=len(seconds), requested=requested, timed_turns=len(measured))
    if measured:
        avg = mean(measured)
        result.update(seconds_per_turn=round(avg, 3),
                      minutes_for_32=round(avg * 32 / 60, 2),
                      hours_for_256=round(avg * 256 / 3600, 2),
                      hours_for_6400=round(avg * 6400 / 3600, 2))
    return result


def peak_process_gib():
    """Peak resident memory of this Python process, including model loading."""
    if sys.platform == 'win32':
        import psutil
        peak_bytes = psutil.Process().memory_info().peak_wset
    elif sys.platform in ('linux', 'darwin'):
        import resource
        peak_bytes = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if sys.platform == 'linux':
            peak_bytes *= 1024
    else:
        return None
    return round(peak_bytes / (1024 ** 3), 2)


def main(argv=None):
    args = parse_args(argv)
    start = time.monotonic()
    device = args.device
    dtype = {'cpu': torch.float32, 'cuda': torch.bfloat16, 'xpu': torch.float16}[device]
    name = 'Qwen/Qwen2.5-' + args.size
    print(f'Loading {name} and Instruct on {device} ({dtype})', flush=True)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)

    def load(model, rev):
        snapshot = snapshot_download(model, revision=rev,
                                     allow_patterns=['*.json', '*.txt', '*.safetensors'])
        tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
        net = AutoModelForCausalLM.from_pretrained(
            snapshot, dtype=dtype, use_safetensors=True, local_files_only=True)
        return tokenizer, net.to(device).eval().requires_grad_(False)

    tok, agent = load(name, args.base)
    chat, env = load(name + '-Instruct', args.env)
    if tok.get_vocab() != chat.get_vocab():
        raise ValueError('The selected models must have identical token IDs.')
    d = agent.config.hidden_size
    # Bayesian rank-8 residual directly before the frozen language head.
    U = torch.randn(d, 8, device=device) / d**.5
    V = torch.randn(8, d, device=device) / 8**.5
    mu = torch.zeros(8, device=device)
    logsd = torch.full_like(mu, -2.3)

    def adapt(x, w):
        return (x + ((x @ U) * w) @ V).to(dtype)

    def logits(x, w):
        return agent.lm_head(adapt(x, w)).float()

    def features(s):
        ids = tok(s, return_tensors='pt').input_ids.to(device)
        return agent.model(ids, use_cache=False).last_hidden_state[0, -1].float()

    def hook(module, inputs):
        return (adapt(inputs[0].float(), mu),)

    if args.benchmark:
        root = Path('runs/benchmarks')
        root.mkdir(parents=True, exist_ok=True)
        out = Path(tempfile.mkdtemp(prefix=f'{device}-{args.size}-', dir=root))
    else:
        out = Path('runs') / f'{args.policy}-{args.frozen}-{args.seed}'
        out.mkdir(parents=True, exist_ok=False)
    config = dict(vars(args), dtype=str(dtype), torch=torch.__version__,
                  transformers=transformers.__version__, threads=torch.get_num_threads())
    (out / 'config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    history, durations = [], []
    diverse_turns = updated_turns = 0
    ready = time.monotonic()
    deadline = (ready if args.benchmark else start) + args.minutes * 60
    for t in range(args.turns):
        if time.monotonic() >= deadline:
            break
        then = time.monotonic()
        prefix = ''.join(f'A: {a}\nB: {b}\n' for a, b in history[-3:]) + 'A:'
        ids = tok(prefix, return_tensors='pt', return_token_type_ids=False).to(device)
        torch.manual_seed(args.seed * 100000 + t)
        handle = agent.lm_head.register_forward_pre_hook(hook)
        try:
            seq = agent.generate(**ids, do_sample=True, temperature=.9, top_p=.95,
                                 num_return_sequences=4, max_new_tokens=48,
                                 pad_token_id=tok.eos_token_id)
        finally:
            handle.remove()
        actions = [s.split('\n')[0].strip() for s in tok.batch_decode(
            seq[:, ids.input_ids.size(1):], skip_special_tokens=True)]
        diverse_turns += int(len(set(actions) - {''}) >= 2)
        x = torch.stack([features(prefix + ' ' + a + '\nB:') for a in actions])
        samples = mu + logsd.exp() * torch.randn(16, 1, 8, device=device)
        gain, h = scores(logits(x, samples).softmax(-1))
        i = rng.choice(range(4)) if args.policy == 'random' else int(
            (gain if args.policy == 'gain' else h).argmax())
        a = actions[i]
        msgs = [{'role': 'system', 'content': 'You are B.'}]
        for aa, bb in history[-3:]:
            msgs.extend([dict(role='user', content=aa), dict(role='assistant', content=bb)])
        msgs.append(dict(role='user', content=a))
        prompt = chat.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = chat(prompt, return_tensors='pt', return_token_type_ids=False).to(device)
        # Clear sampling-only Instruct defaults when using greedy decoding.
        reply = env.generate(**inp, do_sample=False, temperature=1., top_p=1., top_k=50,
                             max_new_tokens=64)[0, inp.input_ids.size(1):]
        b = chat.decode(reply, skip_special_tokens=True)
        target = int(reply[0])
        old, prev = mu.clone(), logsd.clone()
        nll = math.log(len(samples)) - float(
            logits(x[i], samples[:, 0]).log_softmax(-1)[:, target].logsumexp(0))
        if not args.frozen:
            mu.requires_grad_()
            logsd.requires_grad_()
            opt = torch.optim.Adam([mu, logsd], lr=.008)
            for _ in range(6):
                opt.zero_grad()
                eps = torch.randn(4, 8, device=device)
                z = mu + logsd.exp() * torch.cat([eps, -eps])
                loss = -logits(x[i], z).log_softmax(-1)[:, target].mean() + kl(mu, logsd, old, prev)
                if not torch.isfinite(loss):
                    raise ValueError('Nonfinite free energy')
                loss.backward()
                opt.step()
            mu, logsd = mu.detach(), logsd.detach()
        updated_turns += int(not torch.equal(mu, old))
        history.append((a, b))
        peak = None if device == 'cpu' else getattr(torch, device).max_memory_allocated()
        row = dict(turn=t, actions=actions, index=i, reply=b, target=target,
                   gain=gain.tolist(), entropy=h.tolist(), nll=nll, change=float(kl(mu, logsd, old, prev)),
                   mu=mu.tolist(), logsd=logsd.tolist(), peak=peak, seconds=time.monotonic() - then)
        with (out / 'trace.jsonl').open('a', encoding='utf-8') as f:
            print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=f)
        torch.save(dict(U=U, V=V, mu=mu, logsd=logsd), out / 'latest.pt')
        durations.append(time.monotonic() - then)
        print(f'Turn {t+1}/{args.turns} in {durations[-1]:.2f}s', flush=True)
    summary = dict(device=device, size=args.size, policy=args.policy, frozen=args.frozen,
                   peak_process_gib=peak_process_gib(), turns_with_weight_change=updated_turns,
                   turns_with_two_distinct_messages=diverse_turns,
                   setup_seconds=round(ready - start, 2), **timing(durations, args.turns))
    (out / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2), flush=True)
    print(f'Results in {out}')
    if len(durations) != args.turns:
        raise SystemExit('Time limit reached. This run is incomplete.')
    return out


if __name__ == '__main__':
    main()
