import sys, json, numpy as np, pickle
import burst_detection_final as bd
sys.path.insert(0, '.'); from lib import FOI
S = pickle.load(open('sens_v.pkl', 'rb'))


def beta(F):
    pk = FOI[F[1].argmax(0)]; cand = [k for k in range(3) if 13 <= pk[k] <= 30]
    k = max(cand, key=lambda q: pk[q]); return k, pk[k]


def burst(z, fs):
    na = int(round(117 * fs)); x = z[:na]; thr = 4.1 * np.median(x); s, e = bd.epochs(x, thr)
    return len(s), np.median(1e3 * bd.vinding_durations(z, x, thr, fs))


out = {}
for v in ['base', 'grid20', 'lag7', 'sqrt']:
    rc, pk_same, nb, dur, rsd = [], 0, [], [], []
    for c in range(1, 24):
        b = S[(c, 'base')]; r = S[(c, v)]
        kb, pb = beta(b['F']); kv, pv = beta(r['F'])
        zb = b['F'][2][:, kb]; zv = r['F'][2][:, kv]; sd = r['sd'][:, kv]
        fs = 100.0
        if v == 'sqrt':
            sd = 2 * zv * sd; zv = zv ** 2          # back to the power scale (delta method for the SD)
        if v == 'grid20':
            fs = 50.0; zc = np.interp(np.arange(len(zb)) * 0.01, np.arange(len(zv)) * 0.02, zv)
        else:
            zc = zv
        rc.append(np.corrcoef(zb, zc)[0, 1]); pk_same += abs(pb - pv) < 0.5
        n, d = burst(zv, fs); nb.append(n); dur.append(d)
        rsd.append(np.median(sd / np.maximum(zv, 1e-12)))
    out[v] = dict(r_med=float(np.median(rc)), r_min=float(np.min(rc)), pk=int(pk_same), bursts=float(np.mean(nb)),
                  bursts_sd=float(np.std(nb, ddof=1)), dur=float(np.mean(dur)), relsd=float(np.median(rsd)),
                  n_entries={'base': 15 * 36 * 11901, 'grid20': 15 * 36 * 5951, 'lag7': 7 * 36 * 11901, 'sqrt': 15 * 36 * 11901}[v])
    print(f"{v:7s} r with base median {out[v]['r_med']:.4f} (min {out[v]['r_min']:.3f}); same peak {pk_same}/23; "
          f"bursts {out[v]['bursts']:.1f}±{out[v]['bursts_sd']:.1f}; median dur {out[v]['dur']:.1f} ms; "
          f"posterior rel. SD of beta factor {100 * out[v]['relsd']:.2f}%")
for v in ['grid20', 'lag7']:
    print(f"{v}: rel SD ratio to base {out[v]['relsd'] / out['base']['relsd']:.2f}; sqrt(entry ratio) {np.sqrt(out['base']['n_entries'] / out[v]['n_entries']):.2f}")
json.dump(out, open('sens_stats_v.json', 'w'), indent=1)
