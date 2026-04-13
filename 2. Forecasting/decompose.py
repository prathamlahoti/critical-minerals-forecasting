import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PyEMD import EEMD
from vmdpy import VMD
import scipy.signal
from scipy.stats import pearsonr

def load_y(y_name, xls_name):
    df_y = pd.read_excel(xls_name,sheet_name='CEA',usecols = ['date','close'])

    df_y['date'] = pd.to_datetime(df_y['date'].astype(str)) 
    df_no_duplicates = df_y.drop_duplicates(subset=['date'],inplace=True)
    df_y.rename(columns={'close': y_name}, inplace=True)

    if len(df_y)%2:
        df_y = df_y.iloc[1:].reset_index(drop=True)

    series = df_y[y_name].values
    return df_y, series


def EEMD_decompose(series):
    eemd = EEMD(trials = 100, noise_width=0.1)
    eIMFs = eemd.eemd(series) 
    nIMFs = eIMFs.shape[0]

    (imfs, residue) = eemd.get_imfs_and_residue()
    imfs = np.vstack((imfs, residue))

    plt.figure()
    for i in range(nIMFs):
        ax = plt.subplot(nIMFs,1,i+1)
        ax.plot(imfs[i, :]) 
    plt.show()

    return nIMFs


def VMD_decompose(series, K):
    u, u_hat, omega = VMD(series,alpha=3000,tau=0,K=K,DC=0,init=1,tol=1e-6)
    res = series-np.sum(u,axis=0)
    plt.figure()
    for i in range(K):
        ax = plt.subplot(K,1,i+1)
        ax.plot(u[i, :])
    plt.show()
    
    return u


def compute_imf_feature(series, matrix):
    num_imf = matrix.shape[0]
    num_sample = matrix.shape[1]
    freq, avgper, varr, corr = [],[],[],[]
    for i in range(num_imf):
        imf = matrix[i, :]
        peaks, _ = scipy.signal.find_peaks(imf)
        valleys, _ = scipy.signal.find_peaks(-imf)
        num_peaks = len(peaks)
        num_valleys = len(valleys)
        a = num_sample/num_peaks
        f = 1/a
        v = np.var(imf, ddof=1)/np.var(series, ddof=1)
        c = pearsonr(series, imf)[0]
        freq.append(f)
        avgper.append(a)
        varr.append(v)
        corr.append(c)
    df_feature = pd.DataFrame({'frequency':freq,'average period': avgper, 'variance ratio': varr, 'correlation': corr}, columns=['frequency','average period', 'variance ratio', 'correlation'])
    return df_feature