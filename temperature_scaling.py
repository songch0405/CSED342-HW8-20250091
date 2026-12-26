"""Pick T on the validation split and save a refined checkpoint (no retraining)."""
from pathlib import Path
import torch
import torch.nn.functional as F
from data import BPE_DIR, load_checkpoint, load_manifest, load_split

_, model = load_checkpoint('runs/baseline/best.pt', 'cpu')
model.eval()
tokens = load_split(BPE_DIR, 'val', load_manifest(BPE_DIR))
grid = [round(0.80 + 0.01 * i, 2) for i in range(41)]  # 0.80 ... 1.20
total = [0.0] * len(grid)
with torch.inference_mode():
    for s in range(0, tokens.numel() - 1, 128):
        y = tokens[s + 1:s + 129]
        logits = model(tokens[s:s + len(y)][None])[0]
        for i, t in enumerate(grid):
            total[i] += F.cross_entropy(logits / t, y, reduction='sum').item()
ppl = [torch.exp(torch.tensor(v / (tokens.numel() - 1), dtype=torch.float64)).item() for v in total]
for t, p in zip(grid, ppl):
    print(f'T={t:.2f} val_ppl={p:.4f}')
best = grid[min(range(len(grid)), key=ppl.__getitem__)]
ckpt = torch.load('runs/baseline/best.pt', map_location='cpu', weights_only=True)
ckpt['module'] = 'model_refined'
ckpt['model_config']['temperature'] = best
Path('runs/refinement').mkdir(parents=True, exist_ok=True)
torch.save(ckpt, 'runs/refinement/best.pt')
print('best T =', best)
