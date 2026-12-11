"""Per-class error analysis of the saved SI checkpoints (held-out signer 02).
Usage: python per_class_analysis.py  (run from the project root; needs scripts/train_baseline.py,
checkpoints/si_t02_{cnn,transformer}.pt and a signer-02 subset of the keypoint cache)."""
import sys, json, numpy as np, torch
sys.path.insert(0, 'scripts'); import train_baseline as tb
d = dict(np.load('report_assets/karsl_signer02.npz', allow_pickle=True))
res = {}
for m in ['cnn', 'transformer']:
    ck = torch.load(f'checkpoints/si_t02_{m}.pt', map_location='cpu', weights_only=False)
    signs = [str(s) for s in ck['signs']]
    X = torch.tensor(tb.features(d, 'none')); y = np.array([signs.index(str(s)) for s in d['sign']])
    net = tb.MODELS[m](ck['D'], ck['C']); net.load_state_dict(ck['state']); net.eval()
    with torch.no_grad():
        P = np.concatenate([net(tb.make_input(X[i:i+512], None)).argmax(1).numpy() for i in range(0, len(X), 512)])
    print(m, 'accuracy', (P == y).mean())
    res[m] = dict(pred=P.tolist(), y=y.tolist(), signs=signs)
json.dump(res, open('preds_t02.json', 'w'))
