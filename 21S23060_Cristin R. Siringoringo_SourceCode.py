# %% [markdown]
# # UAS SDPM 21S4104 - Prediksi churn 90 hari (Online Retail II) - VERSI MANDIRI
# **Jalur B: Digital/Jasa.** Satu berkas ini berisi seluruh kode inti: pembersihan data, fitur, split temporal anti-leakage,
# *math in code*, baseline, ANN, LSTM, GRU, eksperimen E1-E15, evaluasi, dan simulasi keputusan bisnis.
#
# **Cara menjalankan**
# - **Google Colab / Jupyter:** buka notebook ini (atau tempel isi `.py` ke sel), lalu *Run all*. Bila dataset belum ada, akan muncul tombol unggah `online_retail_II.xlsx`.
# - **Terminal:** `python uas_sdpm_standalone.py --data online_retail_II.xlsx` (opsi: `--seeds 1`, `--skip-experiments`).
# - Tidak membutuhkan folder `src/` atau berkas lain. Hanya pustaka umum: numpy, pandas, scikit-learn, tensorflow, matplotlib, scipy, openpyxl.
#
# Dataset: Chen, D. (2012). *Online Retail II*. UCI Machine Learning Repository. https://doi.org/10.24432/C5CG6D (CC BY 4.0 menurut halaman UCI). Tidak disertakan.
# Eksperimen memakai `seeds=(0,)` agar cepat; hasil berbeda sedikit dari laporan (3 seed). Hasil eksperimen disimpan di folder `uas_work/cache` sehingga menjalankan ulang dengan parameter yang sama instan; parameter baru dilatih ulang otomatis.

# %% 0. Setup, konfigurasi, dan versi
import os, sys, json, time, hashlib, random, argparse, platform, warnings
warnings.filterwarnings('ignore')
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
IN_NOTEBOOK = 'ipykernel' in sys.modules or 'google.colab' in sys.modules      # deteksi notebook/Colab (tanpa memakai __file__)

def _get_args():
    ap = argparse.ArgumentParser(description='UAS SDPM - prediksi churn (mandiri)')
    ap.add_argument('--data', default=None, help='path online_retail_II.xlsx')
    ap.add_argument('--seeds', type=int, default=3, help='jumlah seed model final Keras (laporan: 3)')
    ap.add_argument('--skip-experiments', action='store_true', help='lewati eksperimen E1-E15')
    ap.add_argument('--workdir', default='uas_work', help='folder cache dan keluaran')
    a, _ = ap.parse_known_args([] if IN_NOTEBOOK else sys.argv[1:])             # di notebook: abaikan argumen kernel
    return a
ARGS = _get_args()

import matplotlib
if not IN_NOTEBOOK: matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, regularizers, Model
import sklearn
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, GroupShuffleSplit
from sklearn.metrics import (roc_auc_score, average_precision_score, f1_score, precision_score, recall_score,
                             confusion_matrix, brier_score_loss, accuracy_score)
from scipy.stats import spearmanr
try:
    from IPython.display import display
except Exception:
    display = print

SEED = 42
WORK = ARGS.workdir; CACHE_DIR = os.path.join(WORK, 'cache'); OUT = os.path.join(WORK, 'output')
for _p in (CACHE_DIR, OUT): os.makedirs(_p, exist_ok=True)
SKIP_EXPERIMENTS = ARGS.skip_experiments
N_FINAL_SEEDS = ARGS.seeds

def set_seed(seed=SEED):
    random.seed(seed); np.random.seed(seed); tf.random.set_seed(seed)
set_seed()
print('Python', platform.python_version(), '| TensorFlow', tf.__version__, '| scikit-learn', sklearn.__version__, '| pandas', pd.__version__, '| numpy', np.__version__, '| seed', SEED)

def show(res, curves=True):
    """Tampilkan tabel hasil eksperimen (+ kurva belajar bila ada)."""
    if res is None: return
    if isinstance(res, dict) and 'table' in res: display(pd.DataFrame(res['table']).round(4))
    else: display(res)
    if curves and isinstance(res, dict) and 'curves' in res:
        fig, ax = plt.subplots(figsize=(7, 3.5))
        for lab, c in res['curves'].items():
            l, = ax.plot(c['val_loss'], label=lab + ' (val)'); ax.plot(c['loss'], ls='--', color=l.get_color(), alpha=.5)
        ax.set(xlabel='epoch', ylabel='BCE loss', title='Kurva belajar (putus-putus = train)'); ax.legend(fontsize=7); plt.show()

# %% [markdown]
# ## 1. Lokasi dataset
# Sel ini mencari `online_retail_II.xlsx` di beberapa lokasi umum. Di Google Colab, bila tidak ditemukan, akan muncul tombol **Choose Files** untuk mengunggahnya.

# %% 1. Mencari / mengunggah dataset
RAW_CACHE = os.path.join(WORK, 'raw_cache.pkl')

def find_data():
    cands = ([ARGS.data] if ARGS.data else []) + ['online_retail_II.xlsx', 'data/online_retail_II.xlsx', '../data/online_retail_II.xlsx',
             '/content/online_retail_II.xlsx', '/content/drive/MyDrive/online_retail_II.xlsx', os.path.join(WORK, 'online_retail_II.xlsx')]
    for c in cands:
        if c and os.path.exists(c): return c
    if os.path.exists(RAW_CACHE): return None                       # data mentah sudah di-cache
    try:
        from google.colab import files                              # hanya ada di Colab
        print('Dataset belum ada. Pilih berkas online_retail_II.xlsx dari komputermu:')
        up = files.upload()
        name = [n for n in up if n.lower().endswith('.xlsx')][0]
        return name
    except ImportError:
        raise FileNotFoundError('online_retail_II.xlsx tidak ditemukan. Unduh dari https://archive.ics.uci.edu/dataset/502/online+retail+ii '
                                'lalu letakkan di folder kerja atau beri --data PATH.')
DATA_PATH = find_data()
print('Dataset:', DATA_PATH or f'(memakai cache {RAW_CACHE})')

# %% [markdown]
# ## 2. Pembersihan data
# Temuan kualitas: dua sheet tumpang tindih (1-9 Des 2010), ~22,8% baris tanpa Customer ID, kode non-produk (ongkir, biaya bank), harga <= 0, dan invoice pembatalan (awalan `C`).
# Pembatalan tidak dihitung sebagai pembelian pada label, tetapi dipakai sebagai fitur.

# %% 2. Memuat dan membersihkan data
NON_PRODUCT = ['POST', 'DOT', 'M', 'C2', 'D', 'S', 'BANK CHARGES', 'ADJUST', 'ADJUST2', 'AMAZONFEE', 'PADS', 'B', 'CRUK', 'TEST001', 'TEST002', 'SP1002']

def load_raw(path, cache=RAW_CACHE):
    """Baca kedua sheet Excel dan gabungkan; hasil di-cache agar run berikutnya cepat."""
    if cache and os.path.exists(cache):
        df = pd.read_pickle(cache); df['Invoice'] = df['Invoice'].astype(str); return df
    x = pd.ExcelFile(path)
    df = pd.concat([pd.read_excel(x, sheet_name=s).assign(sheet=s) for s in x.sheet_names], ignore_index=True)
    df['Invoice'] = df['Invoice'].astype(str)
    if cache: df.to_pickle(cache)
    return df

def clean(df):
    """Kembalikan (data_bersih_semua, data_penjualan, log_langkah)."""
    log = [('Data mentah (2 sheet digabung)', len(df))]
    cols = [c for c in df.columns if c != 'sheet']
    s1 = df[df.sheet == 'Year 2009-2010'][cols].drop_duplicates(); s2 = df[df.sheet == 'Year 2010-2011']
    m = s2.reset_index().merge(s1, on=cols, how='left', indicator=True)
    df = df.drop(index=m.loc[m._merge == 'both', 'index']); log.append(('Hapus duplikat akibat sheet tumpang tindih', len(df)))
    df = df.drop_duplicates(subset=cols); log.append(('Hapus duplikat persis', len(df)))
    df = df.dropna(subset=['Customer ID']).copy(); df['cid'] = df['Customer ID'].astype(int); log.append(('Buang baris tanpa Customer ID', len(df)))
    df = df[~df.StockCode.astype(str).isin(NON_PRODUCT)]; log.append(('Buang kode non-produk', len(df)))
    df = df[df.Price > 0]; log.append(('Buang harga <= 0', len(df)))
    df['cancel'] = df.Invoice.str.startswith('C'); df['rev'] = df.Quantity * df.Price
    sale = df[(~df.cancel) & (df.Quantity > 0)].copy(); log.append(('Baris penjualan valid (bukan pembatalan, qty > 0)', len(sale)))
    return df, sale, pd.DataFrame(log, columns=['langkah', 'jumlah_baris'])

raw = load_raw(DATA_PATH)
df, sale, clean_log = clean(raw)
display(clean_log)
print('Pelanggan unik:', sale.cid.nunique(), '| invoice:', sale.Invoice.nunique(), '| produk:', sale.StockCode.nunique())

# %% [markdown]
# ## 3. Fitur, label, dan split temporal (anti-leakage)
# - **Unit analisis:** pelanggan pada tanggal cutoff (akhir bulan). **Riwayat:** 6 bulan. **Target:** `churn=1` bila tidak ada pembelian 90 hari setelah cutoff. **Populasi:** pelanggan dengan >=1 pembelian 6 bulan terakhir.
# - Fitur hanya dari transaksi <= cutoff. Label train selesai sebelum cutoff validasi, dan label validasi sebelum cutoff uji (*purging*). Scaler dipelajari dari **train** saja.

# %% 3. Fitur dan dataset snapshot
HIST_MONTHS, HORIZON_DAYS = 6, 90
DATA_END = pd.Timestamp('2011-12-09 12:50')
SEQ_CH = ['n_invoice', 'log_rev', 'log_qty', 'log_uniq_prod', 'log_cancel']
STATIC_BASE = ['recency_days', 'log_frequency', 'log_monetary', 'log_avg_basket', 'log_n_products', 'log_n_items',
               'active_months', 'tenure_days', 'cancel_ratio', 'is_uk', 'trend_inv']
STATIC_SEASON = ['month_sin', 'month_cos']
SPLIT = {'train': ['2010-05-31', '2010-06-30', '2010-07-31', '2010-08-31', '2010-09-30', '2010-10-31', '2010-11-30'],
         'val':   ['2011-02-28', '2011-03-31'],
         'test':  ['2011-06-30', '2011-07-31', '2011-08-31']}

def make_labels(sale, cutoff, hist_months=HIST_MONTHS, horizon_days=HORIZON_DAYS):
    cutoff = pd.Timestamp(cutoff)
    if cutoff + pd.Timedelta(days=horizon_days) > DATA_END: raise ValueError('Jendela label melewati akhir data')
    inv = sale.groupby(['cid', 'Invoice']).InvoiceDate.min().reset_index()
    hist = inv[(inv.InvoiceDate > cutoff - pd.DateOffset(months=hist_months)) & (inv.InvoiceDate <= cutoff)]
    fut = inv[(inv.InvoiceDate > cutoff) & (inv.InvoiceDate <= cutoff + pd.Timedelta(days=horizon_days))]
    active = pd.Index(hist.cid.unique(), name='cid')
    out = pd.DataFrame({'cid': active}); out['cutoff'] = cutoff; out['churn'] = (~active.isin(fut.cid.unique())).astype(int)
    return out

def snapshot_features(sale, canc, first_purchase, uk_ids, cutoff, hist=HIST_MONTHS):
    cutoff = pd.Timestamp(cutoff); lab = make_labels(sale, cutoff, hist); start = cutoff - pd.DateOffset(months=hist)
    s = sale[(sale.InvoiceDate > start) & (sale.InvoiceDate <= cutoff)].copy(); s = s[s.cid.isin(lab.cid)]
    s['b'] = np.minimum(((cutoff - s.InvoiceDate).dt.total_seconds() / 86400 // 30.4375).astype(int), hist - 1)
    inv = s.groupby(['cid', 'Invoice']).agg(d=('InvoiceDate', 'min'), rev=('rev', 'sum'), b=('b', 'first')).reset_index()
    g = inv.groupby('cid')
    f = pd.DataFrame({'recency_days': (cutoff - g.d.max()).dt.total_seconds() / 86400, 'frequency': g.size(), 'monetary': g.rev.sum()})
    f['avg_basket'] = f.monetary / f.frequency
    f['n_products'] = s.groupby('cid').StockCode.nunique(); f['n_items'] = s.groupby('cid').Quantity.sum()
    f['active_months'] = inv.groupby('cid').b.nunique()
    f['tenure_days'] = (cutoff - first_purchase.reindex(f.index)).dt.total_seconds() / 86400
    c = canc[(canc.InvoiceDate > start) & (canc.InvoiceDate <= cutoff)]
    cn = c.groupby('cid').Invoice.nunique().reindex(f.index).fillna(0)
    f['cancel_cnt'] = cn; f['cancel_ratio'] = cn / (cn + f.frequency); f['is_uk'] = f.index.isin(uk_ids).astype(float)
    recent = inv[inv.b < hist // 2].groupby('cid').size().reindex(f.index).fillna(0)
    f['trend_inv'] = recent - (f.frequency - recent)                 # 3 bulan terakhir - 3 bulan sebelumnya
    for col in ['frequency', 'monetary', 'avg_basket', 'n_products', 'n_items']: f['log_' + col] = np.log1p(f[col].clip(lower=0))
    f['month_sin'] = np.sin(2 * np.pi * cutoff.month / 12); f['month_cos'] = np.cos(2 * np.pi * cutoff.month / 12)
    idx = {cid: i for i, cid in enumerate(f.index)}
    X = np.zeros((len(f), hist, len(SEQ_CH)), dtype='float32')       # sekuens: indeks 0 = bulan tertua
    ii = inv.groupby(['cid', 'b']).agg(n=('Invoice', 'size'), rev=('rev', 'sum')).reset_index()
    ss = s.groupby(['cid', 'b']).agg(q=('Quantity', 'sum'), u=('StockCode', 'nunique')).reset_index()
    cc = c.assign(b=np.minimum(((cutoff - c.InvoiceDate).dt.total_seconds() / 86400 // 30.4375).astype(int), hist - 1)).groupby(['cid', 'b']).Invoice.nunique().reset_index(name='k')
    pos = lambda b: hist - 1 - b
    for r in ii.itertuples(): X[idx[r.cid], pos(r.b), 0] = r.n; X[idx[r.cid], pos(r.b), 1] = np.log1p(max(r.rev, 0))
    for r in ss.itertuples(): X[idx[r.cid], pos(r.b), 2] = np.log1p(max(r.q, 0)); X[idx[r.cid], pos(r.b), 3] = np.log1p(r.u)
    for r in cc[cc.cid.isin(f.index)].itertuples(): X[idx[r.cid], pos(r.b), 4] = np.log1p(r.k)
    return lab.set_index('cid').join(f).reset_index(), X

def build_dataset(df_clean, sale, cutoffs, hist=HIST_MONTHS):
    canc = df_clean[df_clean.cancel]; first = sale.groupby('cid').InvoiceDate.min(); uk = set(sale[sale.Country == 'United Kingdom'].cid.unique())
    tabs, seqs = [], []
    for c in cutoffs:
        t, X = snapshot_features(sale, canc, first, uk, c, hist); tabs.append(t); seqs.append(X)
    return pd.concat(tabs, ignore_index=True), np.concatenate(seqs)

def split_masks(tab): return {k: tab.cutoff.isin(pd.to_datetime(v)).values for k, v in SPLIT.items()}

TAB_CACHE, SEQ_CACHE = os.path.join(WORK, 'tab.pkl'), os.path.join(WORK, 'seq.npy')
if os.path.exists(TAB_CACHE) and os.path.exists(SEQ_CACHE):
    tab, seq = pd.read_pickle(TAB_CACHE), np.load(SEQ_CACHE)
else:
    tab, seq = build_dataset(df, sale, sum(SPLIT.values(), [])); tab.to_pickle(TAB_CACHE); np.save(SEQ_CACHE, seq)
print('snapshot:', tab.shape, '| sekuens:', seq.shape)

class Data:
    """Split temporal + scaling dengan parameter dari TRAIN saja."""
    def __init__(self, tab, seq, static_cols=STATIC_BASE, scale=True, mask=None):
        self.tab, self.seq, self.cols = tab, seq, list(static_cols)
        m = split_masks(tab)
        if mask is not None: m = {k: v & mask for k, v in m.items()}
        self.m = m; self.y = {k: tab.churn.values[v] for k, v in m.items()}
        S = tab[self.cols].values.astype('float32')
        if scale: self.sc = StandardScaler().fit(S[m['train']]); S = self.sc.transform(S).astype('float32')
        flat = seq[m['train']].reshape(-1, seq.shape[-1]); mu, sd = flat.mean(0), flat.std(0) + 1e-6
        Q = ((seq - mu) / sd).astype('float32') if scale else seq
        self.S = {k: S[v] for k, v in m.items()}; self.Q = {k: Q[v] for k, v in m.items()}
    def inputs(self, split, kind): return self.S[split] if kind in ('mlp', 'static') else [self.Q[split], self.S[split]]

d = Data(tab, seq)
display(pd.DataFrame({k: dict(n=len(v), churn_rate=round(float(v.mean()), 3), cutoff=f'{SPLIT[k][0]} .. {SPLIT[k][-1]}') for k, v in d.y.items()}).T)

# %% 3b. Eksplorasi singkat (EDA)
sale['month'] = sale.InvoiceDate.dt.to_period('M')
mon = sale.groupby('month').agg(revenue=('rev', 'sum'), pelanggan_aktif=('cid', 'nunique')).iloc[:-1]    # Des 2011 tidak lengkap (s/d 9 Des)
fig, ax = plt.subplots(1, 3, figsize=(16, 3.8))
mon.revenue.plot(ax=ax[0], marker='o', title='Pendapatan bulanan (GBP)')
mon.pelanggan_aktif.plot(ax=ax[1], marker='o', color='C1', title='Pelanggan aktif per bulan')
tab.groupby('cutoff').churn.mean().plot(ax=ax[2], marker='o', title='Churn rate per snapshot (horizon 90 hari)')
for a_ in ax: a_.set_xlabel('')
plt.tight_layout(); plt.savefig(os.path.join(OUT, 'eda.png'), dpi=120); plt.show()
cust = sale.groupby('cid').agg(n_invoice=('Invoice', 'nunique'), revenue=('rev', 'sum'))
top10 = cust.revenue.sort_values(ascending=False).head(int(len(cust) * .1)).sum() / cust.revenue.sum()
print(f'10% pelanggan teratas = {top10:.1%} pendapatan | pelanggan hanya 1 invoice = {(cust.n_invoice == 1).mean():.1%} | pelanggan pernah membatalkan = {df[df.cancel].cid.nunique() / sale.cid.nunique():.1%}')
print('Churn rate menurut recency (hari sejak pembelian terakhir):')
display(tab.groupby(pd.cut(tab.recency_days, [0, 30, 60, 90, 120, 150, 200]), observed=True).churn.agg(['mean', 'size']).round(3))

# %% [markdown]
# **Insight EDA:** (1) musiman kuat: pendapatan memuncak Okt-Nov lalu jatuh di Des, churn rate per snapshot berayun ~38%-63%; (2) pendapatan terkonsentrasi pada sedikit pelanggan; (3) recency sangat berkaitan dengan churn.

# %% [markdown]
# ## 4. Math in code: neuron, aktivasi, loss, gradient descent (NumPy murni)
# Neuron: $z=w^\top x+b,\ a=f(z)$. ReLU $=\max(0,z)$; sigmoid $=1/(1+e^{-z})$; softmax $p_k=e^{z_k}/\sum_j e^{z_j}$.
# BCE: $-\frac1n\sum[y\log p+(1-y)\log(1-p)]$. Untuk sigmoid+BCE, aturan rantai memberi $\partial L/\partial z=p-y$, jadi $\nabla_w L=(p-y)x$ dan $\partial L/\partial b=p-y$. Pembaruan: $w\leftarrow w-\eta\nabla_w L$.

# %% 4. Fungsi manual dan satu neuron dengan input nyata
def relu(z): return np.maximum(0, z)
def sigmoid(z): return 1 / (1 + np.exp(-z))
def softmax(z): e = np.exp(z - np.max(z)); return e / e.sum()
def bce(y, p, eps=1e-12): p = np.clip(p, eps, 1 - eps); return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))

def logistic_step(x, y, w, b, lr):
    """Satu langkah gradient descent untuk 1 neuron sigmoid + BCE."""
    z = float(w @ x + b); p = float(sigmoid(z)); loss = bce(np.array([y]), np.array([p]))
    gw, gb = (p - y) * x, p - y
    return dict(z=z, p=p, loss=loss, grad_w=gw, grad_b=gb, w_new=w - lr * gw, b_new=b - lr * gb)

x = d.S['val'][0].astype('float64'); y = float(d.y['val'][0])        # pelanggan pertama di validasi: 11 fitur ter-scale
w = np.full(x.shape, 0.1); b = 0.0                                    # dimensi: x (11,), w (11,), b skalar
st = logistic_step(x, y, w, b, lr=0.1)
print(f"z = w.x + b = {st['z']:.4f} | p = sigmoid(z) = {st['p']:.4f} | y = {y:.0f} | BCE = {st['loss']:.4f} | dL/db = p - y = {st['grad_b']:.4f}")
print('ReLU(-2,0,3)    =', relu(np.array([-2, 0, 3])))
print('sigmoid(-2,0,3) =', sigmoid(np.array([-2., 0, 3])).round(4))
print('softmax(2,1,0)  =', softmax(np.array([2., 1, 0])).round(4), '| jumlah =', softmax(np.array([2., 1, 0])).sum().round(4))
print('bobot[0] baru   =', round(float(st['w_new'][0]), 5))

# %% [markdown]
# ## 5. Arsitektur dan fungsi pelatihan
# Baseline: Logistic Regression. ANN: MLP `11 -> 32 -> 16 -> 1`. Deep learning: LSTM/GRU pada sekuens 6x5 **ditambah** vektor statis yang sama (agar perbandingan adil). CNN 1D dipakai di E11.

# %% 5. Model, pelatihan, dan evaluasi
def baseline_lr(C=1.0, seed=SEED): return LogisticRegression(C=C, max_iter=1000, random_state=seed)
def baseline_rf(n_estimators=200, max_depth=8, seed=SEED):
    return RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, min_samples_leaf=20, n_jobs=-1, random_state=seed)

def _dense_stack(x, units, act, dropout, l2):
    for u in units:
        x = layers.Dense(u, activation=act, kernel_regularizer=regularizers.l2(l2) if l2 else None)(x)
        if dropout: x = layers.Dropout(dropout)(x)
    return x

def build_mlp(n_static, units=(32, 16), act='relu', dropout=0.0, l2=0.0):
    inp = layers.Input((n_static,), name='static')
    return Model(inp, layers.Dense(1, activation='sigmoid')(_dense_stack(inp, units, act, dropout, l2)), name='MLP')

def build_seq(kind, n_static, hist, n_ch, rnn_units=16, units=(16,), act='relu', dropout=0.0, l2=0.0, filters=16, kernel=3):
    """kind: 'lstm' | 'gru' | 'cnn1d' (sekuens + vektor statis)."""
    s_in = layers.Input((hist, n_ch), name='seq'); f_in = layers.Input((n_static,), name='static')
    if kind == 'lstm': h = layers.LSTM(rnn_units)(s_in)
    elif kind == 'gru': h = layers.GRU(rnn_units)(s_in)
    elif kind == 'cnn1d': h = layers.GlobalMaxPooling1D()(layers.Conv1D(filters, kernel, padding='same', activation='relu')(s_in))
    else: raise ValueError(kind)
    out = layers.Dense(1, activation='sigmoid')(_dense_stack(layers.Concatenate()([h, f_in]), units, act, dropout, l2))
    return Model([s_in, f_in], out, name=kind.upper())

def make_optimizer(name, lr):
    if name == 'momentum': return tf.keras.optimizers.SGD(learning_rate=lr, momentum=0.9)
    return {'adam': tf.keras.optimizers.Adam, 'sgd': tf.keras.optimizers.SGD, 'rmsprop': tf.keras.optimizers.RMSprop}[name](learning_rate=lr)

def fit_keras(d, kind='mlp', seed=SEED, opt='adam', lr=1e-3, batch=256, epochs=30, early_stop=False, patience=5, **arch):
    set_seed(seed); ns = d.S['train'].shape[1]; hist, nch = d.Q['train'].shape[1:]
    model = build_mlp(ns, **arch) if kind == 'mlp' else build_seq(kind, ns, hist, nch, **arch)
    model.compile(optimizer=make_optimizer(opt, lr), loss='binary_crossentropy')
    cb = [tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=patience, restore_best_weights=True)] if early_stop else []
    t = time.time()
    h = model.fit(d.inputs('train', kind), d.y['train'], validation_data=(d.inputs('val', kind), d.y['val']), epochs=epochs, batch_size=batch, verbose=0, callbacks=cb, shuffle=True)
    sec = time.time() - t
    P = {k: model.predict(d.inputs(k, kind), verbose=0, batch_size=2048).ravel() for k in ('train', 'val', 'test')}
    return dict(model=model, hist=h.history, sec=sec, pred=P, n_params=int(model.count_params()), epochs_run=len(h.history['loss']))

def fit_sklearn(d, model):
    t = time.time(); model.fit(d.S['train'], d.y['train']); sec = time.time() - t
    return dict(model=model, pred={k: model.predict_proba(d.S[k])[:, 1] for k in ('train', 'val', 'test')}, sec=sec)

def metrics(y, p, thr=0.5):
    yhat = (p >= thr).astype(int); tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    return dict(roc_auc=roc_auc_score(y, p), pr_auc=average_precision_score(y, p), f1=f1_score(y, yhat), precision=precision_score(y, yhat, zero_division=0),
                recall=recall_score(y, yhat), accuracy=accuracy_score(y, yhat), brier=brier_score_loss(y, p), thr=thr, tp=int(tp), fp=int(fp), fn=int(fn), tn=int(tn))

def best_threshold(y, p, cost_fp=1.0, cost_fn=1.0):
    """Threshold yang meminimalkan cost_fp*FP + cost_fn*FN (dipilih di VALIDASI)."""
    ts = np.linspace(0.05, 0.95, 91); costs = [cost_fp * ((p >= t) & (y == 0)).sum() + cost_fn * ((p < t) & (y == 1)).sum() for t in ts]
    return float(ts[int(np.argmin(costs))])

def summarize(res, d, thr=0.5):
    out = {}
    for k in ('train', 'val'):
        m = metrics(d.y[k], res['pred'][k], thr); out.update({f'{k}_{a}': m[a] for a in ('roc_auc', 'pr_auc', 'f1')})
    out['sec'] = round(res['sec'], 1)
    if 'hist' in res:
        out.update(best_val_loss=float(np.min(res['hist']['val_loss'])), final_train_loss=float(res['hist']['loss'][-1]),
                   final_val_loss=float(res['hist']['val_loss'][-1]), epochs_run=res['epochs_run'], n_params=res['n_params'])
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out.items()}

def cached(name, params, fn, use_cache=True):
    """Cache hasil eksperimen. Parameter berubah (mis. saat live coding) -> hash berbeda -> dilatih ulang."""
    key = hashlib.md5(json.dumps(params, sort_keys=True, default=str).encode()).hexdigest()[:10]
    path = os.path.join(CACHE_DIR, f'{name}_{key}.json')
    if use_cache and os.path.exists(path): return json.load(open(path))
    out = fn(); json.dump(out, open(path, 'w'), default=float, indent=1); return out

# %% [markdown]
# ## 6. Baseline dan ANN/MLP
# Baseline: Logistic Regression (C=0,001, dipilih di validasi pada E4). MLP: `11 -> 32 (ReLU) -> 16 (ReLU) -> 1 (sigmoid)`, BCE, Adam 1e-3, batch 256, early stopping (patience 5). Parameter MLP: (11x32+32)+(32x16+16)+(16+1)=929.

# %% 6. Melatih baseline dan MLP
lr_res = fit_sklearn(d, baseline_lr(C=0.001)); print('LogReg', summarize(lr_res, d))
mlp_res = fit_keras(d, 'mlp', epochs=40, early_stop=True); print('MLP   ', summarize(mlp_res, d))
mlp_res['model'].summary()
plt.plot(mlp_res['hist']['loss'], label='train'); plt.plot(mlp_res['hist']['val_loss'], label='val'); plt.title('Kurva belajar MLP'); plt.xlabel('epoch'); plt.legend(); plt.show()

# %% [markdown]
# ## 7. Deep learning: LSTM dan GRU pada sekuens bulanan
# Tiap pelanggan punya urutan 6 bulan x 5 kanal. **LSTM:** cell state + gerbang forget/input/output. **GRU:** gerbang update/reset tanpa cell state terpisah (parameter lebih sedikit).

# %% 7. Melatih LSTM dan GRU
lstm_res = fit_keras(d, 'lstm', epochs=40, early_stop=True); print('LSTM', summarize(lstm_res, d))
gru_res = fit_keras(d, 'gru', epochs=40, early_stop=True); print('GRU ', summarize(gru_res, d)); gru_res['model'].summary()
print('Parameter: LogReg 12 | MLP', mlp_res['n_params'], '| LSTM', lstm_res['n_params'], '| GRU', gru_res['n_params'])

# %% [markdown]
# ## 8. Eksperimen dinamis (E1-E15)
# Tiap eksperimen: **pertanyaan -> parameter yang diubah -> hasil awal -> hasil baru -> interpretasi**. Metrik keputusan = *validasi*; data uji hanya dipakai sekali pada Bagian 9.
# **Cara live coding:** ubah argumen pada sel eksperimen lalu jalankan; parameter baru otomatis dilatih ulang (hasil lama dibaca dari cache). Tambahkan `use_cache=False` untuk memaksa latih ulang.
# *Saran:* jalankan semua sel sekali (Run all) sebelum merekam agar hasil "kondisi awal" sudah tersimpan di cache.

# %% 8. Definisi eksperimen
from types import SimpleNamespace

def experiment(fn):
    def wrapper(*a, **k):
        if SKIP_EXPERIMENTS: print(f'{fn.__name__} dilewati (--skip-experiments)'); return None
        return fn(*a, **k)
    wrapper.__name__ = fn.__name__; wrapper.__doc__ = fn.__doc__; return wrapper

def _mean_std(rows, keys=('val_roc_auc', 'val_pr_auc', 'final_val_loss', 'final_train_loss', 'sec')):
    out = {}
    for k in keys:
        v = [r[k] for r in rows if k in r]
        if v: out[k] = round(float(np.mean(v)), 4); out[k + '_sd'] = round(float(np.std(v)), 4)
    return out

def _runs(d, kind, seeds, **cfg): return [summarize(fit_keras(d, kind, seed=SEED + s, **cfg), d) for s in seeds]

@experiment
def E1(tab, seq, min_freq=2, use_cache=True):
    """Filter observasi: hanya pelanggan dengan >= min_freq invoice."""
    def run():
        rows = []
        for name, mask in [('semua pelanggan aktif', None), (f'frekuensi >= {min_freq} invoice', (tab.frequency >= min_freq).values)]:
            dd = Data(tab, seq, mask=mask); lr = summarize(fit_sklearn(dd, baseline_lr()), dd)
            rows.append(dict(populasi=name, n_train=int(len(dd.y['train'])), n_val=int(len(dd.y['val'])), churn_train=round(float(dd.y['train'].mean()), 3),
                             churn_val=round(float(dd.y['val'].mean()), 3), lr_val_auc=lr['val_roc_auc'], lr_val_pr_auc=lr['val_pr_auc']))
        return dict(table=rows)
    return cached('E1', dict(min_freq=min_freq), run, use_cache)

@experiment
def E2(tab, seq, seeds=(0,), use_cache=True):
    """Scaling: tanpa scaling vs StandardScaler (fit di train)."""
    def run():
        rows = []
        for sc in (False, True):
            dd = Data(tab, seq, scale=sc); rows.append(dict(scaling='StandardScaler(fit di train)' if sc else 'tanpa scaling', **_mean_std(_runs(dd, 'mlp', seeds))))
        return dict(table=rows)
    return cached('E2', dict(seeds=seeds), run, use_cache)

@experiment
def E3(tab, seq, seeds=(0,), use_cache=True):
    """Feature engineering: fitur dasar vs + musiman vs tanpa recency."""
    def run():
        rows = []
        for name, cols in [('fitur dasar (11)', STATIC_BASE), ('+ musiman sin/cos bulan (13)', STATIC_BASE + STATIC_SEASON), ('tanpa recency (10)', [c for c in STATIC_BASE if c != 'recency_days'])]:
            dd = Data(tab, seq, static_cols=cols); lr = summarize(fit_sklearn(dd, baseline_lr()), dd)
            rows.append(dict(fitur=name, lr_val_auc=lr['val_roc_auc'], lr_val_pr_auc=lr['val_pr_auc'], **{'mlp_' + k: v for k, v in _mean_std(_runs(dd, 'mlp', seeds), ('val_roc_auc', 'val_pr_auc')).items()}))
        return dict(table=rows)
    return cached('E3', dict(seeds=seeds), run, use_cache)

@experiment
def E4(tab, seq, Cs=(0.001, 0.01, 1.0, 100.0), depths=(2, 4, 8, 16), use_cache=True):
    """Parameter baseline: regularisasi LogReg (C) dan kedalaman Random Forest."""
    def run():
        dd = Data(tab, seq); rows = []
        for C in Cs: rows.append(dict(model='LogReg', param=f'C={C}', **summarize(fit_sklearn(dd, baseline_lr(C=C)), dd)))
        for dep in depths: rows.append(dict(model='RandomForest', param=f'max_depth={dep}', **summarize(fit_sklearn(dd, baseline_rf(max_depth=dep)), dd)))
        return dict(table=rows)
    return cached('E4', dict(Cs=Cs, depths=depths), run, use_cache)

BASE_MLP = dict(units=(32, 16), act='relu', opt='adam', lr=1e-3, batch=256, epochs=30)
BIG_MLP = dict(BASE_MLP, units=(256, 128, 64), epochs=60)

def _grid(name, tab, seq, variants, seeds, base, use_cache, params):
    def run():
        dd = Data(tab, seq); rows = []; curves = {}
        for label, cfg in variants:
            c = {**base, **cfg}; rs = []
            for i, s in enumerate(seeds):
                res = fit_keras(dd, 'mlp', seed=SEED + s, **c); rs.append(summarize(res, dd))
                if i == 0: curves[label] = dict(loss=res['hist']['loss'], val_loss=res['hist']['val_loss'])
            rows.append(dict(config=label, n_params=rs[0].get('n_params'), epochs_run=int(np.mean([r['epochs_run'] for r in rs])), **_mean_std(rs),
                             gap_loss=round(float(np.mean([r['final_val_loss'] - r['final_train_loss'] for r in rs])), 4)))
        return dict(table=rows, curves=curves)
    return cached(name, params, run, use_cache)

@experiment
def E5(tab, seq, archs=((8,), (32, 16), (128, 64, 32)), seeds=(0,), use_cache=True):
    """Jumlah layer/neuron MLP."""
    return _grid('E5', tab, seq, [(f'hidden={a}', dict(units=a)) for a in archs], seeds, BASE_MLP, use_cache, dict(archs=archs, seeds=seeds))

@experiment
def E6(tab, seq, acts=('relu', 'tanh', 'sigmoid'), seeds=(0,), use_cache=True):
    """Fungsi aktivasi layer tersembunyi."""
    return _grid('E6', tab, seq, [(f'activation={a}', dict(act=a)) for a in acts], seeds, BASE_MLP, use_cache, dict(acts=acts, seeds=seeds))

@experiment
def E7(tab, seq, opts=('sgd', 'momentum', 'rmsprop', 'adam'), seeds=(0,), use_cache=True):
    """Optimizer."""
    return _grid('E7', tab, seq, [(f'optimizer={o}', dict(opt=o)) for o in opts], seeds, BASE_MLP, use_cache, dict(opts=opts, seeds=seeds))

@experiment
def E8(tab, seq, lrs=(1e-4, 1e-3, 1e-2, 1e-1), seeds=(0,), use_cache=True):
    """Learning rate."""
    return _grid('E8', tab, seq, [(f'lr={l}', dict(lr=l)) for l in lrs], seeds, BASE_MLP, use_cache, dict(lrs=lrs, seeds=seeds))

@experiment
def E9(tab, seq, batches=(256, 1024), epochs_list=(10, 30, 100), use_cache=True):
    """Batch size dan jumlah epoch."""
    v = [(f'batch={b}, epoch=30', dict(batch=b, epochs=30)) for b in batches] + [(f'batch=256, epoch={e}', dict(batch=256, epochs=e)) for e in epochs_list if e != 30]
    return _grid('E9', tab, seq, v, (0,), BASE_MLP, use_cache, dict(batches=batches, epochs_list=epochs_list))

@experiment
def E10(tab, seq, seeds=(0,), use_cache=True):
    """Regularisasi pada MLP besar (256-128-64): tanpa reg vs dropout vs L2 vs early stopping."""
    v = [('tanpa regularisasi', {}), ('dropout=0.3', dict(dropout=0.3)), ('L2=1e-3', dict(l2=1e-3)), ('early stopping (patience=5)', dict(early_stop=True, epochs=60))]
    return _grid('E10', tab, seq, v, seeds, BIG_MLP, use_cache, dict(seeds=seeds, big=BIG_MLP))

@experiment
def E11(tab, seq, kinds=('mlp', 'lstm', 'gru', 'cnn1d'), seeds=(0,), use_cache=True):
    """Arsitektur: MLP vs LSTM vs GRU vs CNN 1D (early stopping)."""
    def run():
        dd = Data(tab, seq); rows = []
        for k in kinds:
            rs = _runs(dd, k, seeds, epochs=40, early_stop=True, patience=5)
            rows.append(dict(model=k.upper(), n_params=rs[0]['n_params'], epochs_run=int(np.mean([r['epochs_run'] for r in rs])), **_mean_std(rs)))
        return dict(table=rows)
    return cached('E11', dict(kinds=kinds, seeds=seeds), run, use_cache)

@experiment
def E13(tab, seq, use_cache=True):
    """Metode split: temporal vs random stratified vs per pelanggan (LogReg dan RandomForest)."""
    def run():
        y = tab.churn.values; S = tab[STATIC_BASE].values; idx = np.arange(len(tab))
        def auc_for(tr, te, scale, make_model):
            Xtr, Xte = S[tr], S[te]
            if scale: sc = StandardScaler().fit(Xtr); Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
            return round(roc_auc_score(y[te], make_model().fit(Xtr, y[tr]).predict_proba(Xte)[:, 1]), 4)
        tr_t = np.where(tab.cutoff.isin(pd.to_datetime(SPLIT['train'])))[0]; te_t = np.where(tab.cutoff.isin(pd.to_datetime(SPLIT['test'])))[0]
        tr_r, te_r = train_test_split(idx, test_size=0.23, stratify=y, random_state=SEED)
        tr_g, te_g = next(GroupShuffleSplit(n_splits=1, test_size=0.23, random_state=SEED).split(S, y, groups=tab.cid.values))
        rows = [dict(split=n, test_auc=auc_for(tr, te, True, baseline_lr), n_test=int(len(te)), rf_test_auc=auc_for(tr, te, False, baseline_rf))
                for n, tr, te in [('temporal (train->val->test, purging)', tr_t, te_t), ('random acak baris (stratified)', tr_r, te_r), ('group split per pelanggan', tr_g, te_g)]]
        return dict(table=rows)
    return cached('E13', {}, run, use_cache)

def permutation_importance(predict_fn, X, y, names, n_repeats=5, seed=0):
    rng = np.random.default_rng(seed); base = roc_auc_score(y, predict_fn(X)); res = {}
    for j, n in enumerate(names):
        drops = []
        for _ in range(n_repeats):
            Xp = X.copy(); Xp[:, j] = rng.permutation(Xp[:, j]); drops.append(base - roc_auc_score(y, predict_fn(Xp)))
        res[n] = (float(np.mean(drops)), float(np.std(drops)))
    return base, res

@experiment
def E14(tab, seq, use_cache=True):
    """Interpretasi: koefisien LogReg vs permutation importance (LogReg, MLP)."""
    def run():
        dd = Data(tab, seq); lr = baseline_lr(C=1.0).fit(dd.S['train'], dd.y['train']); res = fit_keras(dd, 'mlp', epochs=40, early_stop=True)
        pl = lambda X: lr.predict_proba(X)[:, 1]; pm = lambda X: res['model'].predict(X, verbose=0, batch_size=4096).ravel()
        _, i_lr = permutation_importance(pl, dd.S['val'], dd.y['val'], dd.cols); _, i_mlp = permutation_importance(pm, dd.S['val'], dd.y['val'], dd.cols)
        rows = [dict(fitur=c, coef_logreg=round(float(lr.coef_[0][j]), 3), perm_logreg=round(i_lr[c][0], 4), perm_mlp=round(i_mlp[c][0], 4), perm_mlp_sd=round(i_mlp[c][1], 4)) for j, c in enumerate(dd.cols)]
        rho = spearmanr([r['perm_logreg'] for r in rows], [r['perm_mlp'] for r in rows])[0]
        return dict(table=sorted(rows, key=lambda r: -r['perm_mlp']), spearman_lr_vs_mlp=round(float(rho), 3))
    return cached('E14', {}, run, use_cache)

def mlp_forward_numpy(model, X):
    """Forward pass MLP Keras (Dense relu ... Dense sigmoid) hanya dengan NumPy."""
    a = X; dense = [l for l in model.layers if l.__class__.__name__ == 'Dense']
    for l in dense[:-1]: W, b_ = l.get_weights(); a = relu(a @ W + b_)
    W, b_ = dense[-1].get_weights(); return sigmoid(a @ W + b_).ravel()

@experiment
def E15(tab, seq, n=5):
    """Math in code: forward pass dan gradien manual (NumPy) vs Keras / tf.GradientTape."""
    dd = Data(tab, seq); res = fit_keras(dd, 'mlp', epochs=5); X = dd.S['val'][:n]; yv = dd.y['val'][:n]
    kp = res['model'].predict(X, verbose=0).ravel(); npp = mlp_forward_numpy(res['model'], X)
    x0 = X[0].astype('float64'); w0 = np.full(x0.shape, 0.1); step = logistic_step(x0, float(yv[0]), w0, 0.0, 0.1)
    w = tf.Variable(w0); b_ = tf.Variable(0.0, dtype=tf.float64)
    with tf.GradientTape() as tape:
        p = tf.sigmoid(tf.tensordot(w, tf.constant(x0), 1) + b_); loss = -(yv[0] * tf.math.log(p) + (1 - yv[0]) * tf.math.log(1 - p))
    gw, gb = tape.gradient(loss, [w, b_])
    return dict(keras_p=kp.round(6).tolist(), numpy_p=npp.round(6).tolist(), max_abs_diff=float(np.max(np.abs(kp - npp))),
                bce_keras=float(tf.keras.losses.BinaryCrossentropy()(yv, kp).numpy()), bce_numpy=bce(yv, npp),
                manual=dict(p=step['p'], loss=step['loss'], grad_b=float(step['grad_b'])), tape=dict(p=float(p.numpy()), loss=float(loss.numpy()), grad_b=float(gb.numpy())),
                max_grad_w_diff=float(np.max(np.abs(step['grad_w'] - gw.numpy()))))

X = SimpleNamespace(E1=E1, E2=E2, E3=E3, E4=E4, E5=E5, E6=E6, E7=E7, E8=E8, E9=E9, E10=E10, E11=E11, E13=E13, E14=E14, E15=E15)
print('Eksperimen siap:', [k for k in vars(X)], '| dilewati' if SKIP_EXPERIMENTS else '')

# %% E1 - Filter observasi (frekuensi minimal)
res = X.E1(tab, seq, min_freq=2); show(res)
# %% E2 - Scaling
res = X.E2(tab, seq, seeds=(0,)); show(res)
# %% E3 - Feature engineering
res = X.E3(tab, seq, seeds=(0,)); show(res)
# %% E4 - Parameter baseline (UBAH Cs / depths)
res = X.E4(tab, seq, Cs=(0.001, 0.01, 1.0, 100.0), depths=(2, 4, 8, 16)); show(res)
# %% E5 - Ukuran jaringan (UBAH archs)
res = X.E5(tab, seq, archs=((8,), (32, 16), (128, 64, 32)), seeds=(0,)); show(res)
# %% E6 - Fungsi aktivasi (UBAH acts)
res = X.E6(tab, seq, acts=('relu', 'tanh', 'sigmoid'), seeds=(0,)); show(res)
# %% E7 - Optimizer (UBAH opts)
res = X.E7(tab, seq, opts=('sgd', 'momentum', 'rmsprop', 'adam'), seeds=(0,)); show(res)
# %% E8 - Learning rate (UBAH lrs)
res = X.E8(tab, seq, lrs=(1e-4, 1e-3, 1e-2, 1e-1), seeds=(0,)); show(res)
# %% E9 - Batch size dan epoch (UBAH batches / epochs_list)
res = X.E9(tab, seq, batches=(256, 1024), epochs_list=(10, 30, 100)); show(res, curves=False)
# %% E10 - Regularisasi pada MLP besar
res = X.E10(tab, seq, seeds=(0,)); show(res)
# %% E11 - Arsitektur MLP vs LSTM vs GRU vs CNN1D (UBAH kinds)
res = X.E11(tab, seq, kinds=('mlp', 'lstm', 'gru', 'cnn1d'), seeds=(0,)); show(res)
# %% E13 - Metode split
res = X.E13(tab, seq); show(res)
# %% E14 - Interpretasi fitur
res = X.E14(tab, seq); show(res)
if res: print('Spearman koefisien/importance LogReg vs MLP:', res['spearman_lr_vs_mlp'])
# %% E15 - Neuron manual vs Keras vs GradientTape
r15 = X.E15(tab, seq)
if r15:
    print('p Keras :', r15['keras_p'], '\np NumPy :', r15['numpy_p'], '\nselisih maks forward:', r15['max_abs_diff'])
    print('BCE Keras / NumPy:', round(r15['bce_keras'], 6), '/', round(r15['bce_numpy'], 6))
    print('manual :', {k: round(v, 5) for k, v in r15['manual'].items()}, '\nautograd:', {k: round(v, 5) for k, v in r15['tape'].items()}, '\nselisih maks gradien bobot:', r15['max_grad_w_diff'])

# %% [markdown]
# ## 9. Evaluasi akhir (data uji dipakai satu kali) dan pemilihan model
# Model Keras dilatih dengan beberapa seed (`--seeds`, default 3) dan prediksinya dirata-rata. **Threshold dipilih di validasi** dengan meminimalkan biaya (FP:FN = 1:1).

# %% 9. Perbandingan akhir empat model
REPORT_AUC = {'Baseline LogReg': 0.7539, 'ANN/MLP': 0.7543, 'DL-1 LSTM': 0.7544, 'DL-2 GRU': 0.7548}

def final_models(seeds, use_cache=True):
    def run():
        runs = {'Baseline LogReg': [fit_sklearn(d, baseline_lr(C=0.001))]}
        for k, name in [('mlp', 'ANN/MLP'), ('lstm', 'DL-1 LSTM'), ('gru', 'DL-2 GRU')]:
            runs[name] = [fit_keras(d, k, seed=SEED + s, epochs=40, early_stop=True, patience=5) for s in seeds]
        out = {'rows': [], 'pred': {}}
        for name, rs in runs.items():
            pv = np.mean([r['pred']['val'] for r in rs], axis=0); pt = np.mean([r['pred']['test'] for r in rs], axis=0)
            thr = best_threshold(d.y['val'], pv); mt = metrics(d.y['test'], pt, thr)
            aucs = [metrics(d.y['test'], r['pred']['test'])['roc_auc'] for r in rs]
            out['rows'].append(dict(model=name, n_params=int(rs[0].get('n_params', len(STATIC_BASE) + 1)), detik_latih=round(float(np.mean([r['sec'] for r in rs])), 1), thr=round(thr, 2),
                                    val_auc=round(metrics(d.y['val'], pv)['roc_auc'], 4), test_auc=round(mt['roc_auc'], 4), test_auc_sd_seed=round(float(np.std(aucs)), 4),
                                    test_pr_auc=round(mt['pr_auc'], 4), precision=round(mt['precision'], 3), recall=round(mt['recall'], 3), brier=round(mt['brier'], 3)))
            out['pred'][name] = dict(val=pv.tolist(), test=pt.tolist())
        return out
    return cached('FINAL', dict(seeds=tuple(seeds)), run, use_cache)

fin = final_models(tuple(range(N_FINAL_SEEDS)))
cmp_df = pd.DataFrame(fin['rows']); cmp_df['selisih_vs_laporan'] = (cmp_df.test_auc - cmp_df.model.map(REPORT_AUC)).round(4)
display(cmp_df); cmp_df.to_csv(os.path.join(OUT, 'model_comparison.csv'), index=False)
print('Catatan: selisih_vs_laporan wajar <= 0,005 untuk Keras bila jumlah seed/versi/perangkat berbeda; LogReg harus ~0.')
yv, yt = d.y['val'], d.y['test']
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
from sklearn.metrics import roc_curve, precision_recall_curve
for n in fin['pred']:
    p = np.array(fin['pred'][n]['test']); f_, t_, _ = roc_curve(yt, p); ax[0].plot(f_, t_, label=n); pr_, rc_, _ = precision_recall_curve(yt, p); ax[1].plot(rc_, pr_, label=n)
ax[0].plot([0, 1], [0, 1], 'k:'); ax[0].set(title='ROC (data uji)', xlabel='FPR', ylabel='TPR'); ax[0].legend(fontsize=8)
ax[1].axhline(yt.mean(), color='k', ls=':'); ax[1].set(title='Precision-Recall (garis = prevalensi)', xlabel='Recall', ylabel='Precision')
plt.tight_layout(); plt.savefig(os.path.join(OUT, 'roc_pr.png'), dpi=130); plt.show()

# %% [markdown]
# **Membaca tabel:** keempat model memberi ROC-AUC uji hampir sama (selisih lebih kecil dari simpangan baku antar-seed). Model terpilih: **Logistic Regression** (12 parameter, latih < 1 detik, dapat dijelaskan). MLP/GRU menjadi penantang.
# Threshold bukan 0,5: ia diturunkan dari validasi berdasarkan biaya (E12 di bawah).

# %% 9b. E12 - Threshold dan biaya, lift top-K, audit kelompok (model terpilih: LogReg)
SEL = 'Baseline LogReg'; pv_sel, pt_sel = np.array(fin['pred'][SEL]['val']), np.array(fin['pred'][SEL]['test'])
rows = []
for cfp, cfn in [(1, 1), (1, 3), (3, 1)]:
    thr = best_threshold(yv, pv_sel, cfp, cfn); m_ = metrics(yt, pt_sel, thr); m5 = metrics(yt, pt_sel, 0.5)
    rows.append(dict(FP_FN=f'{cfp}:{cfn}', thr_dari_val=round(thr, 2), precision=round(m_['precision'], 3), recall=round(m_['recall'], 3), fp=m_['fp'], fn=m_['fn'],
                     biaya_uji=int(cfp * m_['fp'] + cfn * m_['fn']), biaya_thr_0_5=int(cfp * m5['fp'] + cfn * m5['fn'])))
print('E12 - threshold berbasis biaya (data uji):'); e12 = pd.DataFrame(rows); display(e12); e12.to_csv(os.path.join(OUT, 'E12_threshold.csv'), index=False)
THR = best_threshold(yv, pv_sel); ts = np.linspace(0.05, 0.95, 91)
for cfp, cfn in [(1, 1), (1, 3), (3, 1)]:
    plt.plot(ts, [cfp * ((pt_sel >= t) & (yt == 0)).sum() + cfn * ((pt_sel < t) & (yt == 1)).sum() for t in ts], label=f'FP:FN = {cfp}:{cfn}')
plt.title('E12: total biaya vs threshold (data uji)'); plt.xlabel('threshold'); plt.ylabel('biaya (relatif)'); plt.legend(); plt.show()
print(f'Threshold keputusan = {THR:.2f}; confusion matrix:'); display(pd.DataFrame(confusion_matrix(yt, (pt_sel >= THR).astype(int)), index=['aktual 0', 'aktual 1'], columns=['pred 0', 'pred 1']))

o = np.argsort(-pt_sel); base_rate = yt.mean(); tk = []
for k in (0.1, 0.2, 0.3, 0.5):
    n_ = int(len(pt_sel) * k); sel_ = o[:n_]
    tk.append(dict(top_k=f'{int(k * 100)}%', dihubungi=n_, precision=round(float(yt[sel_].mean()), 3), lift=round(float(yt[sel_].mean() / base_rate), 2), churner_tertangkap=round(float(yt[sel_].sum() / yt.sum()), 3)))
print('Lift top-K berdasarkan P(churn):'); display(pd.DataFrame(tk))

tt = tab[d.m['test']].reset_index(drop=True); tt['seg_nilai'] = pd.qcut(tt.monetary.rank(method='first'), 3, labels=['nilai rendah', 'nilai sedang', 'nilai tinggi'])
aud = []
for nama, mk in [('UK', tt.is_uk == 1), ('non-UK', tt.is_uk == 0)] + [(s_, tt.seg_nilai == s_) for s_ in ['nilai rendah', 'nilai sedang', 'nilai tinggi']]:
    mk = mk.values; mm = metrics(yt[mk], pt_sel[mk], THR)
    aud.append(dict(kelompok=nama, n=int(mk.sum()), churn_rate=round(float(yt[mk].mean()), 3), roc_auc=round(mm['roc_auc'], 3), recall=round(mm['recall'], 3), precision=round(mm['precision'], 3)))
print('Audit per kelompok (threshold keputusan):'); display(pd.DataFrame(aud)); pd.DataFrame(aud).to_csv(os.path.join(OUT, 'group_audit.csv'), index=False)

# %% [markdown]
# ## 10. Keputusan bisnis dan simulasi (SIMULASI berbasis asumsi, bukan dampak terukur)
# Asumsi: uplift 15% churner yang dihubungi bertahan, biaya kontak GBP 3, margin 30%. Nilai belanja 90 hari diestimasi dari rata-rata riwayat pelanggan sendiri (`monetary/6*3`).
# **Tiga keputusan:** D1 prioritas kampanye retensi (peringkat *nilai terancam* = P(churn) x nilai), D2 tinjauan manusia untuk akun bernilai tinggi, D3 pembatasan diskon massal untuk pelanggan berisiko rendah.

# %% 10. Simulasi kebijakan retensi
ASSUME = dict(contact_cost=3.0, uplift=0.15, margin=0.30)
tt['p'] = pt_sel; tt['y'] = yt; tt['value90'] = tt.monetary / 6 * 3

def policy_net(t_, sel, uplift, cost, margin):
    gain = (t_.y.values[sel] * uplift * t_.value90.values[sel] * margin).sum(); spend = cost * len(sel)
    return dict(kontak=len(sel), perolehan=round(float(gain)), biaya=round(float(spend)), bersih=round(float(gain - spend)))

def policies(t_, k=0.3, uplift=ASSUME['uplift'], cost=ASSUME['contact_cost'], margin=ASSUME['margin'], seed=SEED):
    n_ = int(len(t_) * k); rng = np.random.default_rng(seed)
    P_ = {'Hubungi semua': np.arange(len(t_)), f'Acak {int(k * 100)}%': rng.choice(len(t_), n_, replace=False),
          f'Top-{int(k * 100)}% skor P(churn)': np.argsort(-t_.p.values)[:n_], f'Top-{int(k * 100)}% nilai terancam (P x nilai)': np.argsort(-(t_.p * t_.value90).values)[:n_]}
    return pd.DataFrame([dict(kebijakan=nm, **policy_net(t_, s_, uplift, cost, margin)) for nm, s_ in P_.items()])

print(f'rata-rata nilai 90 hari GBP {tt.value90.mean():.0f} | median GBP {tt.value90.median():.0f}')
print('Skenario dasar (uplift 15%, GBP 3/kontak):'); pol = policies(tt); display(pol); pol.to_csv(os.path.join(OUT, 'business_policies.csv'), index=False)
print('Skenario pesimistis (uplift 5%, GBP 5/kontak):'); display(policies(tt, uplift=0.05, cost=5.0))
sel_ = np.argsort(-(tt.p * tt.value90).values)[:int(len(tt) * 0.3)]
sens = pd.DataFrame([[policy_net(tt, sel_, u, c, ASSUME['margin'])['bersih'] for u in (0.05, 0.10, 0.15, 0.20)] for c in (1.0, 3.0, 5.0)],
                    index=[f'biaya kontak GBP {c:g}' for c in (1, 3, 5)], columns=[f'uplift {u}%' for u in (5, 10, 15, 20)])
print('Sensitivitas nilai bersih (kebijakan nilai terancam, top-30%):'); display(sens)

# %% [markdown]
# **Temuan:** (1) memilih pelanggan hanya dari P(churn) tertinggi bisa kalah dari acak, karena pelanggan paling berisiko umumnya berbelanja kecil; (2) peringkat nilai terancam mempertahankan sebagian besar nilai bersih dengan jauh lebih sedikit kontak; (3) pada skenario pesimistis semua kebijakan merugi, sehingga uplift nyata harus diukur lewat **uji A/B** sebelum skala penuh.
# **Keterbatasan:** satu peritel UK (2 tahun, satu siklus musim); baris tanpa Customer ID dibuang; model sekuensial tidak mengungguli baseline; nilai bisnis adalah simulasi berbasis asumsi.

# %% [markdown]
# ## 11. Tren teknologi
# | Tren | Ringkasan, potensi, dan risiko |
# |---|---|
# | Generative AI & LLM | Menghasilkan teks/kode/ringkasan. Potensi: ringkas keluhan, draf pesan retensi. Risiko: halusinasi, kebocoran data jika memasukkan data pelanggan. Berbeda dari model supervised proyek ini yang memprediksi label terukur. |
# | Agentic AI | Sistem yang merencanakan dan menjalankan langkah dengan alat. Risiko: tindakan berantai tanpa persetujuan, hak akses berlebih, injeksi instruksi, audit sulit. |
# | Explainable & Responsible AI | Penjelasan global/lokal, keadilan, akuntabilitas, privasi. Feature importance/SHAP bukan bukti kausalitas. |
# | AutoML | Otomatisasi pemilihan model/tuning. Tidak menggantikan perumusan masalah, validasi, dan pemeriksaan leakage; risiko overfitting akibat banyak percobaan. |
# | MLOps & deployment | Versioning, pipeline, monitoring drift, rollback. Model eksperimen belum tentu siap operasional. |
# | Federated & privacy-preserving ML | Pelatihan tanpa memusatkan data mentah; tantangan komunikasi, heterogenitas, kebocoran gradien. Tidak otomatis menjamin privasi. |
# | Edge AI | Inferensi dekat sumber data: latensi rendah; tantangan perangkat, pembaruan, keamanan. |
# | Foundation models & Transformer | Model pralatih dengan attention; perlu cek lisensi, domain fit, biaya, privasi, bias. |
#
# ### Tiga tren yang dianalisis lebih dalam
# **MLOps & monitoring drift.** Bukti dari data: churn rate per snapshot berayun 38%-63% menurut musim (Gambar EDA). Model yang dilatih Mei-Nov 2010 menghadapi validasi dengan prevalensi 57% dan uji 44%. Rekomendasi: pantau churn rate dan AUC bulanan, retrain terjadwal, simpan versi data/model, definisikan ambang peringatan dan prosedur rollback. Kesiapan: tinggi (biaya rendah). Risiko: alert fatigue, drift label karena label baru diketahui 90 hari kemudian.
#
# **Explainable & Responsible AI.** Bukti dari proyek: E14 menunjukkan penjelasan tidak stabil pada fitur berkorelasi (Spearman 0,40); audit kelompok menunjukkan AUC 0,597 untuk pelanggan bernilai rendah vs 0,771 untuk bernilai tinggi, dan recall 33% pada pelanggan bernilai tinggi. Rekomendasi: laporkan performa per segmen, jangan beri label permanen pada individu, sediakan jalur koreksi manusia (D2). Kesiapan: tinggi.
#
# **Generative AI/LLM dan Agentic AI untuk operasi CRM.** Potensi: draf pesan retensi dan ringkasan keluhan. Kebutuhan: data teks (tidak ada di dataset ini), biaya inferensi, kebijakan privasi. Risiko: halusinasi, prompt injection, tindakan otomatis tanpa persetujuan. Rekomendasi: pakai hanya sebagai asisten penyusun draf dengan human approval, tanpa mengirim data pelanggan mentah ke layanan eksternal; belum direkomendasikan untuk agen otonom. Kesiapan: sedang.
#
# ## 12. Cybersecurity, AI security, dan Responsible AI (defensif)
# **Threat model sederhana.** Skala kualitatif (bukan hasil pengukuran): Kemungkinan Rendah = jarang pada konteks ini; Sedang = dapat terjadi dalam setahun; Tinggi = sering/sulit dihindari. Dampak Rendah = gangguan kecil; Sedang = keputusan/biaya terganggu; Tinggi = kebocoran data atau kerugian besar. Risiko = kombinasi keduanya, ditetapkan oleh penulis.
#
# | Ancaman | Aset | Kemungkinan | Dampak | Risiko | Kontrol | Residual |
# |---|---|---|---|---|---|---|
# | Data poisoning | Dataset transaksi/label churn | Sedang | Tinggi | Tinggi | Provenance & hash dataset, validasi skema, deteksi anomali distribusi sebelum retrain, review perubahan | Sedang: manipulasi halus di sumber tetap sulit terdeteksi |
# | Privacy exposure / re-identifikasi | Customer ID, riwayat belanja | Sedang | Tinggi | Tinggi | Data minimization (ID anonim), akses berbasis peran, retensi terbatas, tidak mengunggah data mentah ke repo publik | Rendah-sedang |
# | API abuse | Endpoint skoring (bila di-deploy) | Sedang | Sedang | Sedang | AuthN/AuthZ, rate limit & kuota, logging, rotasi secret di secret manager | Rendah |
# | Model theft / model inversion | Berkas model (.keras), parameter | Rendah | Sedang | Rendah-sedang | Penyimpanan artefak terkontrol, pembatasan query, output berupa skor kasar/peringkat | Rendah |
# | Adversarial / gaming input | Fitur perilaku pelanggan | Rendah | Sedang | Rendah-sedang | Validasi rentang input, monitoring distribusi, human review untuk keputusan bernilai besar | Sedang: manipulasi perilaku murni sulit dibedakan |
# | Supply-chain | Paket pip (TensorFlow, pandas, dll.) | Sedang | Sedang | Sedang | requirements.txt dengan versi terkunci, sumber resmi PyPI, pembaruan keamanan berkala | Rendah-sedang |
# | Risiko Generative AI / prompt injection | Teks kampanye berbasis LLM (jika ditambahkan) | Sedang | Sedang | Sedang | Pisahkan instruksi dari data pelanggan, batasi alat, human approval sebelum kirim, uji halusinasi | Sedang |
# | Drift / ketidaksesuaian model (risiko operasional) | Performa model di produksi | Tinggi | Sedang | Tinggi | Monitoring churn rate & AUC bulanan, retrain terjadwal, rollback, ambang peringatan | Sedang |
#
# **Dua prioritas mitigasi:** (1) integritas dan asal-usul data + akses minimal ke Customer ID (hash dataset, validasi skema, akses berbasis peran); (2) pemantauan drift dengan prosedur rollback. **Risiko residual:** manipulasi halus di sumber data, drift yang terlambat terdeteksi (label baru diketahui 90 hari kemudian), dan batas privasi data perilaku. Akurasi tinggi tidak membenarkan penggunaan bila sumber data tidak sah atau keputusan tidak dapat diaudit.
#
# ## 13. Keterbatasan dan kesimpulan
# - Satu perusahaan ritel online UK, 2 tahun data; hanya satu siklus musiman sehingga efek musim tidak dapat divalidasi.
# - Baris tanpa Customer ID (±23%) dibuang: pelanggan tamu tidak terwakili.
# - Tenure tersensor kiri (data mulai 1 Des 2009). Fitur hanya perilaku pembelian; tanpa demografi, harga/promosi, atau data keluhan.
# - Perbedaan prevalensi churn train/val/test (48%/57%/44%) menunjukkan pergeseran periode; metrik tidak sepenuhnya sebanding antar periode.
# - Model sekuensial tidak mengungguli baseline: selisih AUC di bawah satu standar deviasi antar-seed; data kecil dengan 6 langkah waktu.
# - Simulasi nilai bisnis memakai asumsi (uplift, biaya kontak, margin) dan estimasi nilai dari riwayat pelanggan sendiri; bukan dampak terukur. Distribusi nilai berekor berat sehingga hasil sensitif terhadap beberapa pelanggan besar.
# - Lisensi dataset berbeda antar mirror (UCI: CC BY 4.0); rujukan resmi dipakai adalah halaman UCI.
#
# **Kesimpulan.** (a) Perilaku pembelian 6 bulan memprediksi churn 90 hari dengan ROC-AUC uji sekitar 0,75 pada periode yang lebih baru. (b) Deep learning sekuensial (LSTM/GRU) tidak mengungguli Logistic Regression pada data ini; model dipilih berdasarkan kesederhanaan dan keterjelasan. (c) Nilai bisnis datang dari cara memilih sasaran (nilai terancam) dan threshold berbasis biaya, bukan kompleksitas model. (d) Langkah lanjut: uji A/B kampanye, data lebih dari satu tahun, pemantauan drift.

# %% Selesai
print(f'Selesai. Keluaran tersimpan di: {os.path.abspath(OUT)}'); print(sorted(os.listdir(OUT)))
