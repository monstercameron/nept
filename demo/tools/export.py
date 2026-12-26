"""Export original trained networks plus independent PyTorch parity examples."""
from pathlib import Path
import torch, json, hashlib
from torch import nn
root = Path(__file__).resolve().parents[1]
src = root.parent / 'research'
torch.manual_seed(177)
models={}
for name,file,n,m in [('light','predict90_results/predict.pt',9,2),
                       ('bay','ray_results/local/weights.pt',12,4),
                       ('room','ray_results/weights.pt',12,4)]:
    path=src/file
    model=nn.Sequential(nn.Linear(n,16),nn.ReLU(),nn.Linear(16,8),nn.ReLU(),nn.Linear(8,m),
                        nn.Sigmoid() if m==2 else nn.Softmax(dim=-1))
    model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    x=torch.rand((12,n))*2
    models[name]=dict(source=file,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                      weights=torch.cat([p.detach().flatten() for p in model.parameters()]).tolist(),
                      inputs=x.tolist(),outputs=model(x).detach().tolist())
(root/'public/models/networks.json').write_text(json.dumps(models))
