"""1D-CNN pass/fail gate (34k parameters) that reads the first `window` samples (default 5000 = 1.0 s at 5 kHz) of a read and returns P(pass), i.e. 1 - P(mean Q < 10).
Inputs per read: the window of pA values (median/MAD normalised, clipped to +-6) and 10 scalars: 3 run-relative noise features + run-relative median shift + 3 log noise features
(all standardised with the training mean/std) + a 3-way kit one-hot (0 native barcode, 1 rapid barcode, 2 ligation).  'Run-relative' means divided by / minus the median of the same
features over the FIRST 500 reads of the run (arrival order, reads with a full window), so the gate needs those 500 reads before it can score (hold them, as CalibratedGate holds its warm-up).
Use with CalibratedGate for the threshold:   g = load_cnn_gate(path); ref = g.run_reference(first_500_windows); p_pass = g.score(windows, ref, kit)."""
import numpy as np, torch, torch.nn as nn
from .features import signal_features
KITS = {"native": 0, "rapid": 1, "ligation": 2}
def normalize(raw):
    raw = np.asarray(raw, np.float32); med = np.median(raw, 1, keepdims=True); mad = np.median(np.abs(raw - med), 1, keepdims=True) + 1e-3
    return np.clip((raw - med) / (1.4826 * mad), -6, 6).astype(np.float16)
def scalars(raw):
    raw = np.asarray(raw, np.float32); return np.array([signal_features(r) + [float(np.median(r))] for r in raw], np.float32)
def relative(S, ref):
    S2 = np.zeros_like(S); S2[:, :3] = S[:, :3] / (ref[:3] + 1e-9); S2[:, 3] = (S[:, 3] - ref[3]) / 10
    return np.hstack([S2, np.log(S[:, :3] + 1e-6)])
class Net(nn.Module):
    def __init__(s, ns=10):
        super().__init__(); c = lambda i, o, k, st: nn.Sequential(nn.Conv1d(i, o, k, st, k // 2), nn.BatchNorm1d(o), nn.ReLU())
        s.conv = nn.Sequential(c(1, 16, 9, 2), c(16, 32, 9, 4), c(32, 48, 9, 4), c(48, 64, 5, 2), nn.AdaptiveAvgPool1d(1), nn.Flatten())
        s.head = nn.Sequential(nn.Linear(64 + ns, 32), nn.ReLU(), nn.Dropout(0.3), nn.Linear(32, 1))
    def forward(s, x, sc): return s.head(torch.cat([s.conv(x), sc], 1)).squeeze(1)      # logit of P(low quality)
class CNNGate:
    def __init__(self, net, window, mean, std): self.net, self.window, self.mean, self.std = net.eval(), int(window), np.asarray(mean, np.float32), np.asarray(std, np.float32)
    def run_reference(self, windows):
        """median of the raw scalar features over the first 500 reads of a run (windows: >=1 array of shape (n, window) in arrival order)"""
        return np.median(scalars(np.asarray(windows)[:500, :self.window]), axis=0)
    def score(self, windows, ref, kit="native", batch=1024):
        """P(pass) for each row of `windows` (n, >=window samples in pA)"""
        w = np.asarray(windows)[:, :self.window]; X = normalize(w); S = (relative(scalars(w), ref) - self.mean) / self.std
        K = np.tile(np.eye(3, dtype=np.float32)[KITS.get(kit, kit)], (len(w), 1)); SC = np.hstack([S, K]).astype(np.float32); out = []
        with torch.no_grad():
            for i in range(0, len(w), batch): out.append(torch.sigmoid(self.net(torch.from_numpy(X[i:i+batch].astype(np.float32))[:, None], torch.from_numpy(SC[i:i+batch]))).numpy())
        return 1 - np.concatenate(out)
def save_cnn_gate(net, window, mean, std, path, notes=""):
    torch.save({"state": net.state_dict(), "window": int(window), "mean": np.asarray(mean, np.float32), "std": np.asarray(std, np.float32), "notes": notes}, path)
def load_cnn_gate(path):
    d = torch.load(path, map_location="cpu", weights_only=False); net = Net(len(d["mean"]) + 3); net.load_state_dict(d["state"]); return CNNGate(net, d["window"], d["mean"], d["std"])


import os
DEFAULT_GATE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "gate_cnn_1.0s.pt")
class LiveGate:
    """The CNN gate with the label-free median-anchored threshold, for a live stream (R10.4.1, native-barcode kit is the one it was tested on).
    push(names, windows): windows = first >= 5000 samples of each read in pA (shorter reads cannot be scored and are always basecalled), in arrival order.
    Returns {name: 'basecall' | 'skip'}. Warm-up: the first 500 full-length reads give the run reference and are all basecalled; then the next `warmup` (300) scores are held and those reads are
    basecalled too (their late decisions are kept in `late`). The cutoff is the rolling median of recent scores minus an offset learned from the first `offset_warmup` (3000) scores, so
    about 1 - keep of reads are skipped in a steady run and more when quality really drops. Native-barcode runs only; on a rapid-barcode run the CNN failed (AUC 0.64)."""
    def __init__(self, path=None, kit="native", keep=0.98, warmup=300, offset_warmup=3000):
        from .gate import CalibratedGate
        self.g = load_cnn_gate(path or DEFAULT_GATE); self.kit = kit; self.ref = None; self._refw = []; self.cg = CalibratedGate(keep, warmup, anchor="median", offset_warmup=offset_warmup); self.late = []; self.scores = {}

    def push(self, names, windows):
        w = self.g.window; out = {n: "basecall" for n in names}
        if self.ref is None:
            for x in windows:
                if len(x) >= w and len(self._refw) < 500: self._refw.append(np.asarray(x[:w], np.float32))
            if len(self._refw) >= 500: self.ref = self.g.run_reference(np.stack(self._refw)); self._refw = []
            return out
        full = [i for i, x in enumerate(windows) if len(x) >= w]
        sc = np.full(len(names), np.nan)
        if full: sc[full] = self.g.score(np.stack([np.asarray(windows[i][:w], np.float32) for i in full]), self.ref, self.kit)
        for n, s in zip(names, sc):
            self.scores[n] = float(s)
            for r, _, d in self.cg.push(n, float(s)):
                if r == n: out[n] = d
                else: self.late.append((r, d))      # released after warm-up: these reads were already basecalled
        return out
