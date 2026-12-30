"""One independent trajectory. Requires a CUDA PyTorch installation."""
import argparse, json, time, random
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

def entropy(p):
    return -(p * p.clamp_min(1e-30).log()).sum(-1)

def scores(p):
    h = entropy(p.mean(0))
    return h - entropy(p).mean(0), h

def kl(mu, logsd, old, prev):
    return (prev-logsd + .5*((2*(logsd-prev)).exp()
            + ((mu-old)*(-prev).exp()).square()-1)).sum()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('policy', choices=['gain','random','entropy'])
    parser.add_argument('--frozen', action='store_true')
    parser.add_argument('--seed', type=int, default=11)
    parser.add_argument('--turns', type=int, default=32)
    parser.add_argument('--minutes', type=float, default=30)
    for name in ['base','env']:
        parser.add_argument('--'+name, required=True, help='HF commit hash')
    args = parser.parse_args()
    start = time.monotonic()
    out = Path('runs') / f'{args.policy}-{args.frozen}-{args.seed}'
    out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    name = 'Qwen/Qwen2.5-1.5B'
    def load(model, rev):
        return AutoModelForCausalLM.from_pretrained(model, revision=rev,
            torch_dtype=torch.bfloat16, use_safetensors=True).to('cuda').eval().requires_grad_(False)
    agent = load(name,args.base)
    env = load(name+'-Instruct',args.env)
    tok = AutoTokenizer.from_pretrained(name,revision=args.base)
    chat = AutoTokenizer.from_pretrained(name+'-Instruct',revision=args.env)
    assert tok.get_vocab()==chat.get_vocab()
    d = agent.config.hidden_size
    # Bayesian rank-8 residual directly before the frozen language head.
    U = torch.randn(d,8,device='cuda') / d**.5
    V = torch.randn(8,d,device='cuda') / 8**.5
    mu = torch.zeros(8,device='cuda')
    logsd = torch.full_like(mu,-2.3)
    def logits(x,w):
        y = x + ((x @ U)*w) @ V
        return agent.lm_head(y.bfloat16()).float()
    def features(s):
        ids = tok(s,return_tensors='pt').input_ids.cuda()
        return agent.model(ids,use_cache=False).last_hidden_state[0,-1].float()
    def hook(module, inputs):
        x = inputs[0].float()
        return ((x + ((x @ U)*mu) @ V).bfloat16(),)
    history = []
    (out/'config.json').write_text(json.dumps(vars(args)))
    for t in range(args.turns):
        if time.monotonic()-start >= args.minutes*60:
            break
        then = time.monotonic()
        prefix = ''.join(f'A: {a}\nB: {b}\n' for a,b in history[-3:])+'A:'
        ids = tok(prefix,return_tensors='pt').to('cuda')
        torch.manual_seed(args.seed*100000+t)
        handle = agent.lm_head.register_forward_pre_hook(hook)
        try:
            seq = agent.generate(**ids,do_sample=True,temperature=.9,top_p=.95,
                num_return_sequences=4,max_new_tokens=48,pad_token_id=tok.eos_token_id)
        finally:
            handle.remove()
        actions = [s.split('\n')[0].strip() for s in tok.batch_decode(
            seq[:,ids.input_ids.size(1):],skip_special_tokens=True)]
        x = torch.stack([features(prefix+' '+a+'\nB:') for a in actions])
        samples = mu + logsd.exp()*torch.randn(16,1,8,device='cuda')
        gain,h = scores(logits(x,samples).softmax(-1))
        i = rng.choice(range(4)) if args.policy=='random' else int(
            (gain if args.policy=='gain' else h).argmax())
        a = actions[i]
        msgs = [{'role':'system','content':'You are B.'}]
        for aa,bb in history[-3:]:
            msgs.extend([dict(role='user',content=aa),dict(role='assistant',content=bb)])
        msgs.append(dict(role='user',content=a))
        prompt = chat.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True)
        inp = chat(prompt,return_tensors='pt').to('cuda')
        reply = env.generate(**inp,do_sample=False,max_new_tokens=64)[0,inp.input_ids.size(1):]
        b = chat.decode(reply,skip_special_tokens=True)
        target = int(reply[0])
        old,prev = mu.clone(),logsd.clone()
        nll = float(-logits(x[i],samples[:,0]).log_softmax(-1)[:,target].logsumexp(0)
                    + torch.tensor(16.).log())
        if not args.frozen:
            mu.requires_grad_()
            logsd.requires_grad_()
            opt = torch.optim.Adam([mu,logsd],lr=.008)
            for _ in range(6):
                opt.zero_grad()
                eps = torch.randn(4,8,device='cuda')
                z = mu + logsd.exp()*torch.cat([eps,-eps])
                loss = -logits(x[i],z).log_softmax(-1)[:,target].mean()+kl(mu,logsd,old,prev)
                if not torch.isfinite(loss):
                    raise ValueError('nonfinite free energy')
                loss.backward()
                opt.step()
            mu,logsd = mu.detach(),logsd.detach()
        history.append((a,b))
        row = dict(turn=t,actions=actions,index=i,reply=b,target=target,
                   gain=gain.tolist(),entropy=h.tolist(),nll=nll,change=float(kl(mu,logsd,old,prev)),
                   mu=mu.tolist(),logsd=logsd.tolist(),peak=torch.cuda.max_memory_allocated(),
                   seconds=time.monotonic()-then)
        with (out/'trace.jsonl').open('a') as f:
            print(json.dumps(row,ensure_ascii=False),file=f)
        torch.save(dict(U=U,V=V,mu=mu,logsd=logsd),out/'latest.pt')
if __name__=='__main__':
    main()
