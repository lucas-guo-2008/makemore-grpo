"""
makes the README charts from the logs in out/runs:
  results/reward-vs-kl.png      reward vs KL for each beta, one panel per reward function
  results/training-curves.png   the first reward, then the count-the-a's hack, step by step
"""
import glob
from collections import Counter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

STEPS = 300
LAST = 20 # average the final steps, since a single batch is noisy
BLUE, INK, MUTED, GRID, SURFACE = "#257de0", "#191919", "#666666", "#e7e7e7", "#ffffff"

# label positions (x offset, y offset, alignment) where the dots sit close together
LABELS = {("count", 0): (10, 9, "right"), ("count", 0.1): (-10, 5, "right"), ("patched", 0): (10, 9, "right"),
          ("patched", 0.1): (45, -25, "right"), ("patched", 0.2): (-10, 4, "right")}

# the count and patched runs share log folders, so tell them apart by the untrained
# model's average reward at step 0: about 1.06 (count the a's) or 3.65 (patched)
runs = {"count": {}, "patched": {}}
for path in glob.glob("out/runs/grpo-kl-beta-*/events*"):
    log = EventAccumulator(path)
    log.Reload()
    if "kl penalty" not in log.Tags()["scalars"]:
        continue
    reward = [x.value for x in log.Scalars("reward/mean")]
    kl = [x.value for x in log.Scalars("kl penalty")]
    if len(reward) != STEPS:
        continue # the 100-step runs logged beta*kl, so they aren't comparable
    beta = float(path.split("beta-")[1].split("/")[0])
    names = log.Tensors("post-RL/sample/text_summary")[0].tensor_proto.string_val[0].decode().split(", ")
    kind = "count" if reward[0] < 2 else "patched"
    assert beta not in runs[kind], f"two {STEPS}-step {kind} runs for beta {beta}"
    runs[kind][beta] = (sum(kl[-LAST:]) / LAST, sum(reward[-LAST:]) / LAST, reward[0], names)

plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "text.color": INK,
                     "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})
fig, axes = plt.subplots(1, 2, figsize=(12, 5), facecolor=SURFACE)
titles = {"count": "Reward: count the a's", "patched": "Reward: patched"}
for ax, (kind, by_beta) in zip(axes, runs.items()):
    betas = sorted(by_beta)
    pts = [by_beta[b] for b in betas]
    start = pts[0][2]
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    ax.plot(xs + [0], ys + [start], color=GRID, lw=2, zorder=1)
    ax.scatter(xs, ys, s=80, color=BLUE, edgecolor=SURFACE, lw=2, zorder=3)
    ax.scatter([0], [start], s=60, facecolor=SURFACE, edgecolor=MUTED, lw=2, zorder=3)
    ax.annotate("original model", (0, start), xytext=(10, -4), textcoords="offset points", color=MUTED)
    for b, (x, y, _, names) in zip(betas, pts):
        name, times = Counter(names).most_common(1)[0]
        label = f"β = {b:g}   {name} ×{times}" if times > 1 else f"β = {b:g}   no repeats"
        dx, dy, ha = LABELS.get((kind, b), (10, -4, "left"))
        ax.annotate(label, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha)
        print(f"{kind:8} beta {b:<4g} KL {x:.2f} reward {y:.2f}  {names[:4]}")
    ax.set_title(titles[kind], loc="left", fontsize=12, fontweight="bold")
    ax.set_xlabel("KL from the original model")
    ax.set_ylabel("average reward")
    ax.set_facecolor(SURFACE)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.margins(x=0.08, y=0.12)
fig.text(0.01, 0.01, f"Average of the last {LAST} of {STEPS} steps. Each dot is one run, labelled with its most repeated name out of 20 samples. "
         "The two rewards use different scales.", color=MUTED, fontsize=9)
fig.tight_layout(rect=(0, 0.04, 1, 1))
fig.savefig("results/reward-vs-kl.png", dpi=160, facecolor=SURFACE)

# training curves for the runs before KL was added
def curve(run, tag):
    log = EventAccumulator(glob.glob(f"out/runs/{run}/events*")[0])
    log.Reload()
    points = log.Scalars(tag)
    return [p.step for p in points], [p.value for p in points]

panels = [("Ends in \"a\", 5+ letters", "average reward", "grpo", "reward/mean"),
          ("Count the a's", "average reward", "grpo-hack-1", "reward/mean"),
          ("Count the a's: names with 4+ a's", "share of names", "grpo-hack-1", "hacked")]
fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), facecolor=SURFACE)
for ax, (title, ylabel, run, tag) in zip(axes, panels):
    ax.plot(*curve(run, tag), color=BLUE, lw=2)
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold")
    ax.set_xlabel("training step")
    ax.set_ylabel(ylabel)
    ax.set_ylim(bottom=0)
    ax.set_facecolor(SURFACE)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
fig.tight_layout()
fig.savefig("results/training-curves.png", dpi=160, facecolor=SURFACE)
