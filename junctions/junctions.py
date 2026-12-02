"""Item 2: true junctions in the first 100 epochs of the 23 controls, and burst timing relative to them.
Source files (Gabriel's LCMV virtual channels) -> parcel 14 series y (256 Hz, epochs concatenated in trial order).
Kept-epoch positions (512 Hz, 1-based) and block lengths come from the FieldTrip cfg history.
Factor sample k of the tensor <-> y time k/100 + 0.975 + 14/256 s (verified by envelope cross-correlation)."""
import os, sys, glob, json, pickle, numpy as np, scipy.io as sio
sys.path.insert(0, '../python')
import burst_detection_final as bd
# Not included (participant data): the LCMV virtual-channel files and the 7-lag control files, and the
# private mapping from paper control number to source file (subject_map.json, a list of 23 file names).
SRC = os.environ['LCMV_DIR']            # folder with the LCMV virtual-channel .mat files
CTL = os.environ['TDE7_DIR']            # folder with control_XX_tde.mat (7-lag files)
FILES = json.load(open(os.environ.get('SUBJECT_MAP', 'subject_map.json')))   # 23 source file names, paper order
OFF = 0.975 + 14 / 256; NEP = 100
A = pickle.load(open('../python/realcmp_v.pkl', 'rb'))
def walk(c, o, n=0):
    if n > 60 or c is None: return
    if isinstance(c, np.ndarray):
        for x in c.ravel(): walk(x, o, n + 1)
        return
    if not hasattr(c, '_fieldnames'): return
    t = getattr(c, 'trl', None); f = getattr(c, 'datafile', None)
    if t is not None:
        t = np.atleast_2d(t)
        if isinstance(f, str) and t.shape[0] == 1: o['blk'].setdefault(f.split('\\')[-1], int(t[0, 1] - t[0, 0] + 1))
        elif t.shape[0] > 1 and int(t[0, 1] - t[0, 0] + 1) == 1024 and 'ep' not in o: o['ep'] = t[:, 0].astype(int)
    if 'previous' in c._fieldnames: walk(c.previous, o, n + 1)
def hm_iv(z, a, b, thr):
    k = a + int(np.argmax(z[a:b])); lev = min(thr, z[k] / 2); l = k; r = k
    while l > 0 and z[l - 1] > lev: l -= 1
    while r < len(z) - 1 and z[r + 1] > lev: r += 1
    return l, r, k
out = []; allrec = []
rng = np.random.default_rng(0)
for i, nm in enumerate(FILES):
    d = sio.loadmat(os.path.join(SRC, nm), squeeze_me=True, struct_as_record=False)
    v = d['data_vc']; row = [str(x) for x in v.label].index('14'); y = np.concatenate([t[row] for t in v.trial])
    # 1) identity check against the paper's control file (full length)
    x = sio.loadmat(f'{CTL}/control_{i+1:02d}_tde.mat')['embedded_data'][0].astype(float)
    r_full = float(np.corrcoef(x, y[6:6 + len(x)])[0, 1])
    # 2) junctions
    o = {'blk': {}}; walk(v.cfg, o); ep = o['ep']
    L = [o['blk'][k] for k in sorted(o['blk'], key=lambda s: s.split('_')[0])]
    B = np.cumsum(L)[:-1] + 1                                   # first sample (1-based, 512 Hz) of blocks 2 and 3
    J = []; kinds = []
    for j in range(NEP):
        s0 = ep[j]
        for b in B:                                              # block change inside epoch j (or at its start)
            if s0 < b <= s0 + 1023: J.append(2 * j + (b - s0) / 512); kinds.append('block')
            elif b == s0 and j > 0: J.append(2 * j); kinds.append('block')
        if j < NEP - 1 and ep[j + 1] != s0 + 1024 and not (2 * (j + 1) in J):
            J.append(2 * (j + 1)); kinds.append('rejected')
    J = np.array(sorted(J)); kinds = [k for _, k in sorted(zip(J.tolist(), kinds))] if len(J) else []
    # contiguous epoch boundaries (true continuity) for comparison
    cont = np.array([2 * (j + 1) for j in range(NEP - 1) if ep[j + 1] == ep[j] + 1024 and not any(ep[j] < b <= ep[j] + 2047 for b in B)])
    # 3) signal jumps at 256 Hz
    dif = np.abs(np.diff(y[:NEP * 512]))
    jump = lambda t: dif[int(round(t * 256)) - 1]
    jj = np.array([jump(t) for t in J]) if len(J) else np.array([]); jc = np.array([jump(t) for t in cont])
    pct = [float(np.mean(dif < q) * 100) for q in jj]
    # 4) bursts of the full method (paper threshold), half-maximum intervals, in y time
    z = A['full']['fac'][i]; NA = bd.N_ANALYSIS if hasattr(bd, 'N_ANALYSIS') else 11700; z = z[:NA]
    thr = A['full']['rows'][i]['mult'] * np.median(z) if A['full']['rows'][i]['mult'] < 50 else A['full']['rows'][i]['mult']
    s, e = bd.epochs(z, thr); iv = np.array([hm_iv(z, a, b, thr) for a, b in zip(s, e)]) if len(s) else np.zeros((0, 3))
    on = iv[:, 0] / 100 + OFF; offt = iv[:, 1] / 100 + OFF; pk = iv[:, 2] / 100 + OFF
    win = (OFF, (NA - 1) / 100 + OFF)
    Jw = J[(J >= win[0]) & (J <= win[1])]
    def straddle(Jset): return int(sum(np.any((Jset > a) & (Jset < b)) for a, b in zip(on, offt)))
    def near(Jset, w=0.25): return int(sum(np.any(np.abs(Jset - p) <= w) for p in pk))
    obs_s, obs_n = straddle(Jw), near(Jw)
    null_s = []; null_n = []
    for _ in range(2000):
        Jr = np.sort(rng.uniform(win[0], win[1], len(Jw))); null_s.append(straddle(Jr)); null_n.append(near(Jr))
    rec = dict(control=f'control_{i+1:02d}', r_full=r_full, n_samples=len(x), blocks=L, n_epochs_total=len(ep),
               n_junctions_first100=len(J), n_block=kinds.count('block'), n_rejected=kinds.count('rejected'), n_junctions_in_window=len(Jw),
               jump_ratio_median=float(np.median(jj) / np.median(dif)) if len(jj) else None, jump_percentiles=pct,
               contiguous_ratio_median=float(np.median(jc) / np.median(dif)) if len(jc) else None,
               n_bursts=len(on), straddle_obs=obs_s, straddle_null=float(np.mean(null_s)), near_obs=obs_n, near_null=float(np.mean(null_n)),
               null_s=null_s, null_n=null_n)
    out.append(rec)
    print(f"{rec['control']}: r={r_full:.6f} epochs {len(ep)} blocks {L} | junctions in first 100 epochs {len(J)} (block {rec['n_block']}, rejected {rec['n_rejected']}), in window {len(Jw)} | "
          f"jump/median diff {rec['jump_ratio_median']} | bursts {len(on)}: straddling {obs_s} (null {np.mean(null_s):.1f}), peak within 0.25 s {obs_n} (null {np.mean(null_n):.1f})", flush=True)
pickle.dump(out, open('junctions_results.pkl', 'wb'))
