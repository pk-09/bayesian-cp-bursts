"""TDE-HMM burst detection with osl-dynamics, for comparison with the tensor method.

Settings follow the single-region burst pipeline of the osl-dynamics toolbox paper
(Gohil et al., eLife 2024; examples/toolbox_paper/ctf_rest/tde_hmm_bursts.py):
data filtered 1-45 Hz and downsampled to 100 Hz (already done for the files in data/),
TDE with 21 embeddings, standardize, 3-state HMM with learn_means=False,
default training settings of the train_hmm wrapper, multitaper state spectra 1-45 Hz.

One group-level HMM is trained per data group (as in the toolbox paper, where all subjects
are modelled together): the 23 controls, and each of the 6 simulation conditions.
Each group is trained N_RUNS times with different random seeds.

Usage (in the osld conda environment, from this folder):
    python run_hmm.py            # everything
    python run_hmm.py real       # only the real data
    python run_hmm.py sim        # only the simulations
    python run_hmm.py real --states 4 6 8   # other numbers of states (results_K4, results_K6, ...)
Re-running skips runs that are already finished.
"""
import os, sys, glob, json, time, pickle, traceback
import numpy as np

N_RUNS = 3
N_STATES = 3
RESULTS = "results"
HERE = os.path.dirname(os.path.abspath(__file__))
GROUPS = {"real": [os.path.join(HERE, "data", "real")]}
GROUPS["sim"] = sorted(glob.glob(os.path.join(HERE, "data", "sim", "*")))


def log(msg):
    line = time.strftime("%H:%M:%S ") + msg
    print(line, flush=True)
    with open(os.path.join(HERE, RESULTS, "log.txt"), "a") as f:
        f.write(line + "\n")


def run_group(folder, run):
    from osl_dynamics import run_pipeline
    name = os.path.basename(folder)
    out = os.path.join(HERE, RESULTS, name, f"run{run}")
    if os.path.exists(os.path.join(out, "DONE")):
        log(f"{name} run{run}: already done, skipping")
        return
    files = sorted(glob.glob(os.path.join(folder, "*.npy")))
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "files.json"), "w") as f:
        json.dump([os.path.basename(x) for x in files], f)
    seed = 1000 * run + 7
    try:
        from osl_dynamics.utils.misc import set_random_seed
        set_random_seed(seed)
    except Exception:
        import random, tensorflow as tf
        random.seed(seed); np.random.seed(seed); tf.random.set_seed(seed)
    config = {
        "load_data": {
            "inputs": files,
            "kwargs": {"sampling_frequency": 100},
            "prepare": {"tde": {"n_embeddings": 21}, "standardize": {}},
        },
        "train_hmm": {"config_kwargs": {"n_states": N_STATES, "learn_means": False, "learn_covariances": True}},
        "multitaper_spectra": {"kwargs": {"frequency_range": [1, 45]}},
    }
    t0 = time.time()
    log(f"{name} run{run}: start ({len(files)} files, {N_STATES} states, seed {seed})")
    run_pipeline(config, output_dir=out)
    # free energy (for choosing the best run)
    fe = None
    try:
        h = pickle.load(open(os.path.join(out, "model", "history.pkl"), "rb"))
        fe = h.get("free_energy", None)
    except Exception:
        pass
    if fe is None:
        try:
            from osl_dynamics.data import Data
            from osl_dynamics.models import load
            model = load(os.path.join(out, "model"))
            data = Data(files, sampling_frequency=100)
            data.prepare({"tde": {"n_embeddings": 21}, "standardize": {}})
            fe = float(model.free_energy(data))
        except Exception:
            log(f"{name} run{run}: could not compute free energy\n" + traceback.format_exc())
    json.dump({"free_energy": None if fe is None else float(fe), "seconds": time.time() - t0, "seed": seed},
              open(os.path.join(out, "summary.json"), "w"))
    open(os.path.join(out, "DONE"), "w").close()
    log(f"{name} run{run}: done in {time.time() - t0:.0f} s, free energy {fe}")


if __name__ == "__main__":
    import osl_dynamics, tensorflow as tf
    args = sys.argv[1:]
    states = [3]
    if "--states" in args:
        i = args.index("--states"); states = [int(x) for x in args[i + 1:]]; args = args[:i]
    which = args or ["real", "sim"]
    for K in states:
        N_STATES = K
        RESULTS = "results" if K == 3 else f"results_K{K}"
        os.makedirs(os.path.join(HERE, RESULTS), exist_ok=True)
        log(f"osl-dynamics {osl_dynamics.__version__}, tensorflow {tf.__version__}, python {sys.version.split()[0]}, {K} states")
        for g in which:
            for folder in GROUPS[g]:
                for run in range(1, N_RUNS + 1):
                    try:
                        run_group(folder, run)
                    except Exception:
                        log(f"{os.path.basename(folder)} run{run}: FAILED\n" + traceback.format_exc())
        log("all finished")
