"""
playing around with and hand-coding grpo on karpathy's makemore to see if I can get it working and reward hacking.
"""

import os
import sys
import time
import math
import argparse
from dataclasses import dataclass
import statistics

import torch
import torch.nn as nn
from torch.nn import functional as F
from torch.utils.tensorboard import SummaryWriter

# letter mapping
itos = {i+1: ch for i, ch in enumerate('abcdefghijklmnopqrstuvwxyz')}

# -----------------------------------------------------------------------------

@dataclass
class ModelConfig:
    block_size: int = None # length of the input sequences of integers
    vocab_size: int = None # the input integers are in range [0 .. vocab_size -1]
    # parameters below control the sizes of each model slightly differently
    n_layer: int = 4
    n_embd: int = 64
    n_embd2: int = 64
    n_head: int = 4

# -----------------------------------------------------------------------------
# Transformer

class NewGELU(nn.Module):
    """
    Implementation of the GELU activation function currently in Google BERT repo (identical to OpenAI GPT).
    Reference: Gaussian Error Linear Units (GELU) paper: https://arxiv.org/abs/1606.08415
    """
    def forward(self, x):
        return 0.5 * x * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * torch.pow(x, 3.0))))

class CausalSelfAttention(nn.Module):
    """
    A vanilla multi-head masked self-attention layer with a projection at the end.
    It is possible to use torch.nn.MultiheadAttention here but I am including an
    explicit implementation here to show that there is nothing too scary here.
    """

    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        # key, query, value projections for all heads, but in a batch
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd)
        # output projection
        self.c_proj = nn.Linear(config.n_embd, config.n_embd)
        # causal mask to ensure that attention is only applied to the left in the input sequence
        self.register_buffer("bias", torch.tril(torch.ones(config.block_size, config.block_size))
                                     .view(1, 1, config.block_size, config.block_size))
        self.n_head = config.n_head
        self.n_embd = config.n_embd

    def forward(self, x):
        B, T, C = x.size() # batch size, sequence length, embedding dimensionality (n_embd)

        # calculate query, key, values for all heads in batch and move head forward to be the batch dim
        q, k ,v  = self.c_attn(x).split(self.n_embd, dim=2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)

        # causal self-attention; Self-attend: (B, nh, T, hs) x (B, nh, hs, T) -> (B, nh, T, T)
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
        att = att.masked_fill(self.bias[:,:,:T,:T] == 0, float('-inf'))
        att = F.softmax(att, dim=-1)
        y = att @ v # (B, nh, T, T) x (B, nh, T, hs) -> (B, nh, T, hs)
        y = y.transpose(1, 2).contiguous().view(B, T, C) # re-assemble all head outputs side by side

        # output projection
        y = self.c_proj(y)
        return y

class Block(nn.Module):
    """ an unassuming Transformer block """

    def __init__(self, config):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd)
        self.mlp = nn.ModuleDict(dict(
            c_fc    = nn.Linear(config.n_embd, 4 * config.n_embd),
            c_proj  = nn.Linear(4 * config.n_embd, config.n_embd),
            act     = NewGELU(),
        ))
        m = self.mlp
        self.mlpf = lambda x: m.c_proj(m.act(m.c_fc(x))) # MLP forward

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlpf(self.ln_2(x))
        return x

class Transformer(nn.Module):
    """ Transformer Language Model, exactly as seen in GPT-2 """

    def __init__(self, config):
        super().__init__()
        self.block_size = config.block_size

        self.transformer = nn.ModuleDict(dict(
            wte = nn.Embedding(config.vocab_size, config.n_embd),
            wpe = nn.Embedding(config.block_size, config.n_embd),
            h = nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
            ln_f = nn.LayerNorm(config.n_embd),
        ))
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # report number of parameters (note we don't count the decoder parameters in lm_head)
        n_params = sum(p.numel() for p in self.transformer.parameters())
        print("number of parameters: %.2fM" % (n_params/1e6,))

    def get_block_size(self):
        return self.block_size

    def forward(self, idx, targets=None):
        device = idx.device
        b, t = idx.size()
        assert t <= self.block_size, f"Cannot forward sequence of length {t}, block size is only {self.block_size}"
        pos = torch.arange(0, t, dtype=torch.long, device=device).unsqueeze(0) # shape (1, t)

        # forward the GPT model itself
        tok_emb = self.transformer.wte(idx) # token embeddings of shape (b, t, n_embd)
        pos_emb = self.transformer.wpe(pos) # position embeddings of shape (1, t, n_embd)
        x = tok_emb + pos_emb
        for block in self.transformer.h:
            x = block(x)
        x = self.transformer.ln_f(x)
        logits = self.lm_head(x)

        # if we are given some desired targets also calculate the loss
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1)

        return logits, loss


# -----------------------------------------------------------------------------
# helper functions for evaluating and sampling from the model

@torch.no_grad()
def generate(model, idx, max_new_tokens, temperature=1.0, do_sample=False, top_k=None):
    """
    Take a conditioning sequence of indices idx (LongTensor of shape (b,t)) and complete
    the sequence max_new_tokens times, feeding the predictions back into the model each time.
    Most likely you'll want to make sure to be in model.eval() mode of operation for this.
    """
    block_size = model.get_block_size()
    for _ in range(max_new_tokens):
        # if the sequence context is growing too long we must crop it at block_size
        idx_cond = idx if idx.size(1) <= block_size else idx[:, -block_size:]
        # forward the model to get the logits for the index in the sequence
        logits, _ = model(idx_cond)
        # pluck the logits at the final step and scale by desired temperature
        logits = logits[:, -1, :] / temperature
        # optionally crop the logits to only the top k options
        if top_k is not None:
            v, _ = torch.topk(logits, top_k)
            logits[logits < v[:, [-1]]] = -float('Inf')
        # apply softmax to convert logits to (normalized) probabilities
        probs = F.softmax(logits, dim=-1)
        # either sample from the distribution or take the most likely element
        if do_sample:
            idx_next = torch.multinomial(probs, num_samples=1)
        else:
            _, idx_next = torch.topk(probs, k=1, dim=-1)
        # append sampled index to the running sequence and continue
        idx = torch.cat((idx, idx_next), dim=1)

    return idx

def get_samples(num):
    """ samples from the model and pretty prints the decoded samples """
    X_init = torch.zeros(num, 1, dtype=torch.long).to(args.device)
    top_k = args.top_k if args.top_k != -1 else None
    steps = model.get_block_size() - 1 # -1 because we already start with <START> token (index 0)
    X_samp = generate(model, X_init, steps, top_k=top_k, do_sample=True).to(args.device)
    samples = []
    for i in range(X_samp.size(0)):
        # get the i'th row of sampled integers, as python list
        row = X_samp[i, 1:].tolist() # note: we need to crop out the first <START> token
        # token 0 is the <STOP> token, so we crop the output sequence at that point
        crop_index = row.index(0) if 0 in row else len(row)
        row = row[:crop_index]
        word_samp = ''.join(itos[i] for i in row)
        samples.append(word_samp)
    return samples, X_samp

# -----------------------------------------------------------------------------
if __name__ == '__main__':

    # parse command line args
    parser = argparse.ArgumentParser(description="Make More")
    # system/input/output
    parser.add_argument('--input-file', '-i', type=str, default='names.txt', help="input file with things one per line")
    parser.add_argument('--work-dir', '-o', type=str, default='out', help="output working directory")
    parser.add_argument('--resume', action='store_true', help="when this flag is used, we will resume optimization from existing model in the workdir")
    parser.add_argument('--sample-only', action='store_true', help="just sample from the model and quit, don't train")
    parser.add_argument('--num-workers', '-n', type=int, default=4, help="number of data workers for both train/test")
    parser.add_argument('--max-steps', type=int, default=-1, help="max number of optimization steps to run for, or -1 for infinite.")
    parser.add_argument('--device', type=str, default='mps', help="device to use for compute, examples: cpu|cuda|cuda:2|mps")
    parser.add_argument('--seed', type=int, default=3407, help="seed")
    # sampling
    parser.add_argument('--top-k', type=int, default=-1, help="top-k for sampling, -1 means no top-k")
    # model
    parser.add_argument('--type', type=str, default='transformer', help="model class type to use, bigram|mlp|rnn|gru|bow|transformer")
    parser.add_argument('--n-layer', type=int, default=4, help="number of layers")
    parser.add_argument('--n-head', type=int, default=4, help="number of heads (in a transformer)")
    parser.add_argument('--n-embd', type=int, default=64, help="number of feature channels in the model")
    parser.add_argument('--n-embd2', type=int, default=64, help="number of feature channels elsewhere in the model")
    # optimization
    parser.add_argument('--batch-size', '-b', type=int, default=32, help="batch size during optimization")
    parser.add_argument('--learning-rate', '-l', type=float, default=1e-4, help="learning rate")
    parser.add_argument('--weight-decay', '-w', type=float, default=0.01, help="weight decay")
    args = parser.parse_args()
    print(vars(args))

    # system inits
    torch.manual_seed(args.seed)
    os.makedirs(args.work_dir, exist_ok=True)
    writer = SummaryWriter(log_dir="out/runs/grpo-kl-beta-0.5")

    # init datasets
    ckpt = torch.load(os.path.join(args.work_dir, 'model.pt'), map_location=args.device)
    vocab_size = ckpt['transformer.wte.weight'].shape[0]
    block_size = ckpt['transformer.wpe.weight'].shape[0]
    print(f"dataset determined that: {vocab_size=}, {block_size=}")

    # init model
    config = ModelConfig(vocab_size=vocab_size, block_size=block_size,
                       n_layer=args.n_layer, n_head=args.n_head,
                       n_embd=args.n_embd, n_embd2=args.n_embd2)
    model = Transformer(config)
    frozen_model = Transformer(config)
    
    model.to(args.device)
    frozen_model.to(args.device)
    print(f"model #params: {sum(p.numel() for p in model.parameters())}")
    model.load_state_dict(ckpt)
    frozen_model.load_state_dict(ckpt)

    if args.sample_only:
        print(get_samples(10))
        sys.exit()

    # init optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay, betas=(0.9, 0.99), eps=1e-8)

    # grpo configs
    num_samples = 256
    steps = 300
    epsilon = 0.001
    beta = 0.5

    def calc_reward(word):
        """score: 
            'a's increase score up to 3, then decrease
            'aa's decrease score by 2
            variety in the letters increases score"""
        if word == "":
            return 0
        score = word.count("a")
        if score >= 3:
            score = 6 - score
        bigrams = [word[i:i+2] for i in range(len(word)-1)]
        for bigram in bigrams:
            if bigram == "aa":
                score -= 2
        score += (len(set(word)) / float(len(word))) * 3
        return score

    # pre-RL sample
    presample, _ = get_samples(20)
    print(presample)
    writer.add_text("pre-RL/sample", ", ".join(presample), 0)

    # grpo loop
    for i in range(steps):
        # grpo: sampling N items and calculate reward, advantage
        samples, token_samples = get_samples(num_samples) # strings and (N, 16)
        rs = []
        hacked = 0
        for name in samples:
            rs.append(calc_reward(name))
            if name.count("a") > 3:
                hacked += 1
        
        rewards = torch.tensor(rs, device=args.device)
        sample_mean = rewards.mean()
        sample_std = rewards.std() + epsilon
        advantages = (rewards - sample_mean) / sample_std

        writer.add_scalar('reward/mean', sample_mean, i)
        writer.add_scalar('hacked', (hacked/len(samples)), i)
        writer.add_scalar('avg name length', (sum(len(name) for name in samples) / len(samples)), i)

        # grpo: calculate logits and logprobs; mask irrelevant
        logits, _ = model(token_samples[:, :-1]) # (N, 15, 27)
        logprobs = torch.log_softmax(logits, dim=-1) # (N, 15, 27)
        t = torch.gather(logprobs, -1, torch.unsqueeze(token_samples[:, 1:], dim=-1)) # (N, 15, 1)
        t = torch.squeeze(t, dim=-1) # (N, 15)

        A = (token_samples[:, 1:] == 0).long() # is it a stop token?, eg (0, 0, 0, 0, 1, 0,...)
        B = A.cumsum(dim=1) # running count, eg (0, 0, 0, 0, 1, 1,...)
        mask = ((B - A) == 0).long() # (1, 1, 1, 1, 1, 0, ...)

        logprobs_masked = t * mask.float() # (N, 15)
        avg_logprobs = logprobs_masked.sum(dim=1) / mask.sum(dim=1) # (N,)
        loss = -((avg_logprobs * advantages).mean())

        # KL penalty with frozen model
        with torch.no_grad():
            frozen_logits, _ = frozen_model(token_samples[:, :-1])

        frozen_logprobs = torch.log_softmax(frozen_logits, dim=-1)

        kl = (logprobs.exp() * (logprobs - frozen_logprobs)).sum(dim=-1)
        kl = kl * mask.float()
        kl = (kl.sum(dim=1) / mask.sum(dim=1)).mean()
        
        loss = loss + beta * kl

        writer.add_scalar('kl penalty', kl, i)

        # grpo: updating using optimizer
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        print("--------------------------")
        print(f"step {i}: avg reward {sample_mean}")
        print(f"sample names: {samples[:3]}")
        print(f"kl penalty: {kl}, effective: {kl * beta}")

    # post-RL sample
    postsample, _ = get_samples(20)
    print(postsample)
    writer.add_text("post-RL/sample", ", ".join(postsample), 0)

    torch.save(model.state_dict(), "out/grpo-kl-beta-0.5.pt")
    writer.close()

    # print(samples)
    # print(token_samples)
    # print(token_samples[:, :-1])
    # print(logits.requires_grad)
    # print(logits.shape)
    # print(logprobs)
    # print(t)