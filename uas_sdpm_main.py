#!/usr/bin/env python3
"""
UAS SDPM 21S4104 - Prediksi churn 90 hari pada Online Retail II (jalur Digital/Jasa)
=====================================================================================
Skrip utama: menjalankan seluruh alur inti dari data mentah sampai keputusan bisnis.

  python uas_sdpm_main.py --data data/online_retail_II.xlsx            # alur lengkap (3 seed)
  python uas_sdpm_main.py --data data/online_retail_II.xlsx --seeds 1  # cepat (1 seed)

Peta kode (ditelusuri ke laporan/notebook):
  Langkah 1  src/preprocessing.py : load_raw, clean            -> Laporan bag. 3, Notebook bag. 1
  Langkah 2  src/features.py      : build_dataset, SPLIT       -> Laporan bag. 4 (split temporal, anti-leakage)
  Langkah 3  src/manual_nn.py     : relu/sigmoid/softmax/BCE   -> Laporan bag. 5, Notebook bag. 2 (math in code, E15)
  Langkah 4  src/models.py + src/training.py                   -> Laporan bag. 6 (LogReg, MLP, LSTM, GRU)
  Langkah 5  src/evaluation.py    : metrics, best_threshold    -> Laporan bag. 7 dan 9
  Langkah 6  src/business.py      : policies, sensitivity      -> Laporan bag. 10 (SIMULASI berbasis asumsi)
  Eksperimen E1-E15: src/experiments.py (dijalankan lewat scripts/run_group.py atau notebook)

Catatan: skrip ini TIDAK menimpa folder models/ (artefak versi 1.1). Hasil ditulis ke outputs/main_run/.
Data uji dipakai satu kali (langkah 5); threshold dipilih di validasi.
"""
import os, sys, argparse, time
try:                                                   # __file__ tidak ada bila dijalankan di sel notebook/Colab
    _HERE = os.path.dirname(os.path.abspath(__file__))
except NameError:
    _HERE = os.getcwd()
sys.path.insert(0, _HERE)
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
import numpy as np, pandas as pd

try:
    from src.preprocessing import load_raw, clean
except ModuleNotFoundError:
    sys.exit('Folder src/ tidak ditemukan. Jalankan dari folder repo (cd uas-sdpm), atau pakai uas_sdpm_standalone.py (mandiri, tanpa src/).')
from src.features import build_dataset, SPLIT
from src import manual_nn as MN, evaluation as E, models as M, business as B
from src.training import Data, fit_keras, fit_sklearn, set_seed, SEED

REPORT = dict(LogReg=0.7539, MLP=0.7543, LSTM=0.7544, GRU=0.7548)   # ROC-AUC uji pada laporan (3 seed Keras)


def step(n, title): print(f'\n=== Langkah {n}: {title} ' + '=' * max(0, 60 - len(title)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', default='data/online_retail_II.xlsx', help='path online_retail_II.xlsx (UCI, CC BY 4.0)')
    ap.add_argument('--cache', default='data/raw_cache.pkl', help='cache hasil baca Excel (mempercepat run berikutnya)')
    ap.add_argument('--seeds', type=int, default=3, help='jumlah seed model Keras (laporan memakai 3)')
    ap.add_argument('--out', default='outputs/main_run')
    a = ap.parse_known_args([] if 'ipykernel' in sys.modules else None)[0]; t0 = time.time(); set_seed(SEED); os.makedirs(a.out, exist_ok=True)
    if not os.path.exists(a.data) and not os.path.exists(a.cache):
        sys.exit(f'Dataset tidak ditemukan: {a.data}\nUnduh dari https://archive.ics.uci.edu/dataset/502/online+retail+ii')

    step(1, 'Memuat dan membersihkan data')
    raw = load_raw(a.data, cache=a.cache); df, sale, log = clean(raw); print(log.to_string(index=False))

    step(2, 'Fitur, label, dan split temporal (anti-leakage)')
    tab, seq = build_dataset(df, sale, sum(SPLIT.values(), []))
    d = Data(tab, seq)          # scaler dipelajari dari TRAIN saja
    print(f'snapshot {tab.shape} | sekuens {seq.shape}')
    print(pd.DataFrame({k: dict(n=len(v), churn_rate=round(float(v.mean()), 3)) for k, v in d.y.items()}).T.to_string())

    step(3, 'Math in code: satu neuron sigmoid dengan input nyata (pelanggan pertama di validasi)')
    x = d.S['val'][0].astype('float64'); y = float(d.y['val'][0]); w = np.full(x.shape, 0.1); b = 0.0
    st = MN.logistic_step(x, y, w, b, lr=0.1)
    print(f"z = {st['z']:.4f} | p = sigmoid(z) = {st['p']:.4f} | y = {y:.0f} | BCE = {st['loss']:.4f} | dL/db = p - y = {st['grad_b']:.4f}")

    step(4, f'Melatih model (baseline LogReg, MLP, LSTM, GRU; {a.seeds} seed untuk Keras)')
    P = {}; times = {}
    lr = fit_sklearn(d, M.baseline_lr(C=0.001)); P['LogReg'] = lr['pred']; times['LogReg'] = lr['sec']
    for kind, name in [('mlp', 'MLP'), ('lstm', 'LSTM'), ('gru', 'GRU')]:
        rs = [fit_keras(d, kind, seed=SEED + s, epochs=40, early_stop=True, patience=5) for s in range(a.seeds)]
        P[name] = {k: np.mean([r['pred'][k] for r in rs], axis=0) for k in ('train', 'val', 'test')}
        times[name] = float(np.mean([r['sec'] for r in rs])); print(f'{name}: epoch dipakai {[r["epochs_run"] for r in rs]}, parameter {rs[0]["n_params"]}')

    step(5, 'Evaluasi (data uji dipakai SATU kali; threshold dari validasi)')
    yv, yt = d.y['val'], d.y['test']; rows = []
    for name, p in P.items():
        thr = E.best_threshold(yv, p['val']); m = E.metrics(yt, p['test'], thr)
        rows.append(dict(model=name, val_auc=round(E.metrics(yv, p['val'])['roc_auc'], 4), test_auc=round(m['roc_auc'], 4), test_pr_auc=round(m['pr_auc'], 4),
                         thr=round(thr, 2), precision=round(m['precision'], 3), recall=round(m['recall'], 3), brier=round(m['brier'], 3), detik_latih=round(times[name], 1),
                         selisih_vs_laporan=round(m['roc_auc'] - REPORT[name], 4)))
    res = pd.DataFrame(rows); print(res.to_string(index=False)); res.to_csv(f'{a.out}/model_comparison_main.csv', index=False)
    print('Catatan: selisih_vs_laporan wajar <= 0,005 untuk Keras (versi/perangkat berbeda); LogReg harus ~0.')

    step(6, 'Simulasi keputusan bisnis (SIMULASI; asumsi: uplift 15%, £3/kontak, margin 30%)')
    fin = dict(pred={'LogReg': dict(test=P['LogReg']['test'].tolist())}, y_test=yt.tolist())
    t = B.test_frame(fin, 'LogReg', tab); pol = B.policies(t); print(pol.to_string(index=False)); pol.to_csv(f'{a.out}/business_policies_main.csv', index=False)
    print('Pesan: peringkat P(churn) saja bisa kalah dari acak; peringkat nilai terancam (P x nilai) jauh lebih baik. Ukur uplift nyata lewat uji A/B.')
    print(f'\nSelesai dalam {time.time() - t0:.0f} detik. Hasil: {a.out}/')


if __name__ == '__main__':
    main()
