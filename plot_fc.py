import json, statistics as st, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
BLUE, GRAY, LIGHT, INK, MUTED = "#2a78d6", "#8a8984", "#9cc1ee", "#0b0b0b", "#52514e"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#c9c8c2", "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "font.family": "Microsoft YaHei"})
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
names = ["FC 基线\n(完整图)", "分支0\n低频", "分支1", "分支2\n对角", "分支3", "4分支合并\n(1/loss加权)"]
for ax, ds, title in zip(axes, ["mnist", "cifar10"], ["MNIST", "CIFAR-10"]):
    R = [json.load(open(f"results/stn_{ds}_full-spectral_s{s}_fc_w64.json")) for s in range(3)]
    vals = [[r["full"]["nodes"][0]["test_acc"]*100 for r in R]]
    vals += [[r["spectral"]["nodes"][b]["test_acc"]*100 for r in R] for b in range(4)]
    vals += [[r["spectral"]["ensemble"]["inv_loss"]*100 for r in R]]
    macs = [R[0]["full"]["nodes"][0]["macs"]] + [R[0]["spectral"]["nodes"][0]["macs"]]*5
    cols = [GRAY, LIGHT, LIGHT, LIGHT, LIGHT, BLUE]
    base = st.mean(vals[0])
    ax.axhline(base, color=GRAY, lw=1, ls="--", zorder=0)
    for i, (v, c) in enumerate(zip(vals, cols)):
        m, sd = st.mean(v), st.stdev(v)
        ax.errorbar(i, m, yerr=sd, fmt="o", ms=9, color=c, ecolor=c, elinewidth=2, capsize=4, zorder=3)
        ax.scatter([i]*3, v, s=10, color=INK, alpha=.35, zorder=4)
        ax.annotate(f"{m:.2f}%", (i, m), xytext=(12, -3), textcoords="offset points", fontsize=9, color=INK)
    ax.set_xticks(range(6)); ax.set_xticklabels([f"{n}\n{mc/1e6:.1f}M MACs" for n, mc in zip(names, macs)], fontsize=8.5)
    ax.set_ylabel("测试准确率 (%)"); ax.set_xlim(-0.5, 6.0)
    ax.grid(axis="y", color="#ecebe7"); ax.set_axisbelow(True)
    for s in ["top", "right"]: ax.spines[s].set_visible(False)
    d = st.mean(vals[-1]) - base
    ax.set_title(f"{title}: 合并 vs 基线 {d:+.2f} pt，每节点计算量 1/16", color=INK, loc="left", fontsize=11)
fig.suptitle("FC 频谱张量网络：4 个节点零通信独立训练后合并（3 个随机种子，点=单次结果，误差棒=±1 std）",
             color=INK, fontsize=12, x=0.01, ha="left")
plt.tight_layout(); plt.savefig("fc_results.png", dpi=130)
