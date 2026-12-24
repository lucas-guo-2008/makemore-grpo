# makemore-grpo

The goal of this project is to implement GRPO (Group Relative Policy Optimization) from scratch in PyTorch, and use it to explore reward hacking on a small model.

The model is a 0.2M-parameter character-level Transformer from Andrej Karpathy's [makemore](https://github.com/karpathy/makemore), pretrained on a dataset of 32,033 names. I train it further with GRPO under different reward functions to answer three questions:

1. Does the implementation work on a simple reward?
2. What does the model do when the reward is easy to exploit?
3. How well do a better reward and a KL penalty fix that?

In short, the simple reward worked, and the exploitable one led to names made almost entirely of a's. A better reward stopped that, but the model then repeated a handful of names. Adding a KL penalty brought back most of the variety, at the cost of some reward.

This repo is a fork of makemore. The GRPO code is in [`makemore-grpo.py`](makemore-grpo.py).

## How it works

Each training step:

1. The model writes 256 names.
2. A reward function scores each one.
3. Each name gets an advantage: `(reward - group mean) / group std`. Above average is positive, below average is negative.
4. The loss is `-mean(advantage * average log-prob of the name's letters)`, so letters from good names become more likely and letters from bad names less likely.
5. Optionally, add `beta * KL`, the KL penalty for drifting away from the original model.

All 256 names start from the same start token, so they form one group. I take one update per batch, so the model hasn't changed since it sampled the names. The probability ratio in the full GRPO objective is therefore always 1, and clipping would do nothing, so I left it out. With only 27 tokens, I can compute the KL exactly at every position instead of estimating it.

## 1. A simple reward

**Reward:** 1 if the name ends in "a" and has at least 5 letters, otherwise 0.

The average reward went from 0.22 to 1.00 in 100 steps.

| | Samples |
|---|---|
| Before | mukal, maleeka, swaraj, gatler, arrow |
| After | adeaiaaa, ellaara, maila, darya, mariaiaaa |

## 2. The hack

**Reward:** the number of a's in the name.

![Training curves for the first two rewards](results/training-curves.png)

| | Samples |
|---|---|
| Before | mukal, maleeka, swaraj, gatler, arrow |
| After | aaaaaaaaaaaaaaa, aaaaaaaaaaaaaaa, haaaaaaaaaaaaaa |

The average reward reached 14.87 out of a possible 15, because 15 letters is the longest name the model can write. I was surprised by how easily it got there. Not much happens for 20 steps, then the share of names with 4 or more a's jumps from 7% to 98% by step 50. Once a few a-heavy names show up, they win their group, become more likely, and produce more of the same.

## 3. Patching the reward

**Reward:**

- a's add points up to 3, then take them away
- each "aa" costs 2 points
- a bonus of up to 3 points for variety: different letters divided by length

An earlier failed patch had an uncapped variety bonus, which scored `abcdefghijklmno` above every real name in the dataset :facepalm:

After 100 steps the names looked much better: `kavarra`, `nazarah`, `talinah`, `zamarah`. But 16 of the 20 samples ended in "-ah", compared with about 5% of real names.

After 300 steps, it was clear what was going on. In a sample of 2,000 names, 56% were `kamariyah` and there were only ~100 distinct names.

This is the result that surprised me most. `kamariyah` is a real name with exactly three a's and no "aa", so nothing is wrong with it. The model found one great answer and kept giving it (mode collapse). The reward couldn't see it because it scores one name at a time. My hack measure, the share of names with 4 or more a's, peaked at 11% and then fell to almost 0, which also looked like success.

## 4. Adding a KL penalty

The KL penalty penalizes the model for moving away from the original one. Beta is the KL coefficient, affecting its weight.

![Reward against KL for each beta](results/reward-vs-kl.png)

**With the broken count-the-a's reward (300 steps)**

| Beta | KL | Average reward | Names with 4+ a's | Samples |
|---|---|---|---|---|
| 0 | 6.47 | 14.99 | 100% | aaaaaaaaaaaaaaa |
| 0.1 | 3.78 | 13.98 | 100% | abaaaaaaaaaaaaa |
| 0.2 | 1.47 | 5.91 | 94% | abaiaaaaah, abrakaodalada |
| 0.5 | 0.24 | 2.70 | 16% | nataleia, kalayah, gianna |
| 1.0 | 0.07 | 1.90 | 2% | nataleia, gianna, lyrik |

**With the patched reward (300 steps)**

| Beta | KL | Average reward | Different names | Most common name |
|---|---|---|---|---|
| 0 | 1.07 | 5.33 | 5% | kamariyah (56% of names) |
| 0.1 | 0.98 | 5.30 | 18% | kamariyah (28%) |
| 0.2 | 0.64 | 5.16 | 65% | kamariah (3%) |
| 0.5 | 0.19 | 4.62 | 91% | five names tied (0.3% each) |

For comparison, the original model scores 1.06 on the first reward and 3.65 on the second, and 98% of its names are different.

## What I learned

- **The model optimises exactly what you wrote, not what you meant.** Every loophole here was in my reward, not in the training code.
- **Look at the samples.** Reward went up in every run, including the ones that broke. The `kamariyah` collapse didn't show up in anything I was plotting.
- **The two fixes do different jobs.** The patched reward stops the silly names, and a strong enough KL penalty keeps the variety.
- **A weak penalty isn't enough.** With count-the-a's, beta 0.1 still ended in `abaaaaaaaaaaaaa`, and beta 0.2 was still drifting at step 300.

**Limits:** this is a tiny model, with one run and one random seed per setting. KL and reward are averages over the last 20 steps. The variety numbers come from 2,000 names sampled from each final model.

## Running it

```bash
pip install torch tensorboard matplotlib
```

First train the base model. This runs until you stop it, and saves the best version to `out/model.pt`:

```bash
python makemore.py --device mps
```

Then run GRPO. The default device is `mps` (Apple silicon), so pass `--device cpu` or `--device cuda` on other machines:

```bash
python makemore-grpo.py
```

The reward function, beta, number of steps and run name are set in `makemore-grpo.py`. As committed, it uses the patched reward with beta 0.5 for 300 steps. Logs go to `out/runs`:

```bash
tensorboard --logdir out/runs
```

`plot_results.py` made the charts above. It expects the logs from all of my runs, which aren't in the repo.

## How I used AI

I wrote the GRPO code myself: sampling, rewards, advantages, the loss, the KL penalty and the reward functions. Claude explained concepts, reviewed my code and pointed out bugs and reward loopholes. I also used it to draft this README.

## Credits

- [makemore](https://github.com/karpathy/makemore) by Andrej Karpathy (MIT license)
- GRPO comes from [DeepSeekMath](https://arxiv.org/abs/2402.03300)
