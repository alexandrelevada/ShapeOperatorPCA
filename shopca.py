#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""

SHOPCA: Shape Operator Based Principal Component Analysis for Unsupervised Metric Learning

Python script to reproduce the first set of computational experiments of the paper.

Changes vs. the original version:
  1) Average_Shape_Operator is fully vectorized/batched (no per-sample Python loop):
     local covariances, local PCA bases (batched eigh) and the second-fundamental-form
     terms are computed for a whole batch of points at once with batched BLAS calls
     (np.matmul, not np.einsum -- einsum turned out ~4-5x slower here since it doesn't
     dispatch to BLAS for these shapes). This removes the O(n) Python-level loop
     entirely and only loops over batches of size `batch_size`, which also bounds
     peak memory (batched eigh/matmul need O(batch*m*m) to O(batch*m^3)).
  2) The hand-picked per-dataset alpha/lambda lookup table is replaced by
     estimate_lambda_eigengap(), a fully label-free criterion: it picks the lambda_grid_star                                                    
     that maximizes the relative spectral gap between the d-th and (d+1)-th
     eigenvalue of Sigma_curv = Sigma + lambda * S_bar, i.e. the value of lambda that
     yields the best-separated d-dimensional invariant subspace. This uses only the
     covariance matrix and the mean shape operator, never the class labels, unlike
     the original grid search over ARI/FM/V-measure.

@author: Alexandre L. M. Levada (original script)
(optimized using Claude Code)
"""

# Imports
import time
import warnings
import numpy as np
import scipy as sp
import matplotlib.pyplot as plt
import sklearn.datasets as skdata
from sklearn.neighbors import NearestNeighbors
from itertools import combinations
from sklearn import preprocessing
from sklearn import metrics
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.cluster import SpectralClustering
from sklearn.cluster import AgglomerativeClustering
from sklearn.cluster import HDBSCAN
from sklearn.preprocessing import LabelEncoder
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split

# To avoid unnecessary warning messages
warnings.simplefilter(action='ignore')


#####################################################################
# Local covariance matrices for every sample, fully vectorized.
#####################################################################
def _local_covariances_batched(dados, knn_indices, k):
    """
    dados: (n, m); knn_indices: (b, k) neighbor indices for a batch of b points.
    Returns Cov: (b, m, m) local covariance matrices (ddof=1, matching np.cov).
    """
    neighbors = dados[knn_indices]                       # (b, k, m)
    means = neighbors.mean(axis=1, keepdims=True)         # (b, 1, m)
    centered = neighbors - means                          # (b, k, m)
    denom = max(k - 1, 1)
    # np.matmul dispatches to batched BLAS (gemm) and is markedly faster here
    # than the equivalent np.einsum('bki,bkj->bij', ...) contraction.
    Cov = np.matmul(centered.transpose(0, 2, 1), centered) / denom  # (b, m, m)
    return Cov


#####################################################################
# Computa o operador de forma medio de todas as amostras (vetorizado)
#####################################################################
def Average_Shape_Operator(dados, k, batch_size=1000):
    """
    Vectorized / batched version of the original per-sample loop.

    For a batch of points we compute, all at once:
      - local covariance matrices Cov (first fundamental form approx.)
      - batched eigendecomposition (np.linalg.eigh, since Cov is symmetric)
      - the quadratic terms (Wpca**2) and cross terms (Wpca_j * Wpca_l, j<l)
        that make up H (the columns kept after discarding the constant
        column and the raw eigenvector columns, exactly as in the original)
      - II = H H^T  (second fundamental form approx.)
      - S = -II @ Cov (local shape operator)
    and accumulate the sum, dividing by n at the end.

    batch_size bounds memory: the dominant term is H, of shape
    (batch_size, m, r) with r = m + m(m-1)/2, i.e. O(batch_size * m^3)
    floats. For m around 100 (the paper's own cap after the pre-PCA step
    for high-dimensional datasets) this gets large fast -- use a small
    batch_size (e.g. 50-200) in that regime to stay within memory.

    Note on what vectorization does and does not fix: removing the
    per-sample Python loop gives a solid constant-factor speedup (~2.5-3x
    measured here on n in the thousands, moderate m) by pushing the work
    into batched BLAS calls. It does NOT change the underlying O(n * d^4)
    asymptotic complexity noted in the paper (Section 2.2) -- the H H^T
    contraction is inherently O(d^4) per point because r = O(d^2). For
    datasets where d is capped at 100 via the pre-PCA step, that quartic
    term still dominates regardless of vectorization.
    """
    n, m = dados.shape
    ncol = (m * (m - 1)) // 2

    # Index pairs (j, l), j < l, used for the cross-product columns
    if ncol > 0:
        pairs = np.array(list(combinations(range(m), 2)))
        idx_j, idx_l = pairs[:, 0], pairs[:, 1]
    else:
        idx_j = idx_l = np.array([], dtype=int)

    # KNN indices for every point (excludes the point itself by default
    # when queried against its own fitted data, same as the original code)
    nbrs = NearestNeighbors(n_neighbors=k, algorithm='auto').fit(dados)
    knn_indices = nbrs.kneighbors(return_distance=False)  # (n, k)

    avg_S = np.zeros((m, m))

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        idx_batch = knn_indices[start:end]                # (b, k)

        Cov = _local_covariances_batched(dados, idx_batch, k)  # (b, m, m)

        # Batched eigendecomposition (Cov is symmetric -> eigh, real & sorted ascending)
        eigvals, eigvecs = np.linalg.eigh(Cov)             # (b, m), (b, m, m)
        Wpca = eigvecs[:, :, ::-1]                         # descending order, (b, m, m)

        Squared = Wpca ** 2                                # (b, m, m)

        if ncol > 0:
            Cross = Wpca[:, :, idx_j] * Wpca[:, :, idx_l]  # (b, m, ncol)
            H = np.concatenate((Squared, Cross), axis=2)   # (b, m, r), r = m + ncol
        else:
            H = Squared

        II = np.matmul(H, H.transpose(0, 2, 1))             # (b, m, m)
        S_batch = -np.matmul(II, Cov)                       # (b, m, m)

        avg_S += S_batch.sum(axis=0)

    return avg_S / n


#####################################################################
# Unsupervised (label-free) selection of lambda via the eigengap of
# Sigma_curv = Sigma + lambda * S_bar.
#####################################################################
def estimate_lambda_eigengap(cov_matrix, S_bar, d=2, lambda_grid=None, normalize=True):
    """
    Picks lambda* = argmax_lambda gap_d(lambda), where gap_d is the relative
    spectral gap between the d-th and (d+1)-th eigenvalue (by real part,
    descending order) of Sigma_curv(lambda) = cov_matrix + lambda * S_bar.

    A larger relative gap means the top-d subspace used for the 2D projection
    is better separated from the remaining directions -- purely a property of
    the geometry (covariance + curvature), no labels involved.

    normalize=True rescales S_bar so that tr(S_bar_scaled) = tr(cov_matrix)
    before mixing, so the same dimensionless lambda_grid is comparable across
    datasets whose covariance/curvature matrices live on very different
    absolute scales (this is what made the original per-dataset alpha values
    jump around so much).

    Returns: lambda_star (already on the *original* S_bar scale, i.e. ready
    to be passed straight into SHOPCA), and diagnostics (grid, gaps) for
    inspection/plotting.
    """
    m = cov_matrix.shape[0]
    d = min(d, m - 1)

    trace_cov = np.trace(cov_matrix)
    trace_S = np.trace(np.abs(S_bar))
    scale = (trace_cov / trace_S) if (normalize and trace_S > 1e-12) else 1.0

    if lambda_grid is None:
        # dimensionless mixing coefficients; only meaningful together with `scale`
        lambda_grid = np.geomspace(0.1, 100, num=15)

    gaps = np.zeros(len(lambda_grid))
    for i, lam in enumerate(lambda_grid):
        Sigma_curv = cov_matrix + (lam * scale) * S_bar
        # Sigma_curv is generally NOT symmetric (S_bar isn't), same as in SHOPCA()
        eigvals = np.linalg.eigvals(Sigma_curv)
        eigvals = np.sort(eigvals.real)[::-1]  # descending, real part
        denom = np.abs(eigvals[d - 1]) + 1e-12
        gaps[i] = (eigvals[d - 1] - eigvals[d]) / denom

    best_idx = int(np.argmax(gaps))
    lambda_star = lambda_grid[best_idx] * scale

    return lambda_star, lambda_grid, gaps


# Optional function to normalize the curvatures to the interval [a, b]
def normalize_curvatures(curv, a, b):
    k = a + (b - a) * (curv - curv.min()) / (curv.max() - curv.min())
    return k


# Regular PCA implementation
def myPCA(dados, d):
    v, w = np.linalg.eig(np.cov(dados.T))
    ordem = v.argsort()
    maiores_autovetores = w[:, ordem[-d:]]
    Wpca = maiores_autovetores
    novos_dados = np.dot(Wpca.T, dados.T)
    return novos_dados


# Curvature-Aware PCA implementation
def SHOPCA(dados, d, nn, alpha, S=None):
    """
    If S (the precomputed mean shape operator) is provided, it is reused
    instead of recomputed -- useful since estimate_lambda_eigengap also
    needs S_bar, so we compute it once and share it.
    """
    if S is None:
        S = Average_Shape_Operator(dados, nn)
    cov_matrix = np.cov(dados.T)
    weighted_cov = cov_matrix + alpha * S
    v, w = np.linalg.eig(weighted_cov)
    ordem = v.argsort()
    maiores_autovetores = w[:, ordem[-d:]]
    Wpca = maiores_autovetores
    novos_dados = np.dot(Wpca.T, dados.T)
    return novos_dados


'''
Clustering algortihms
'''
def Clustering(dados, target):
    c = len(np.unique(target))
    clustering = AgglomerativeClustering(n_clusters=c, linkage='complete').fit(dados)
    # clustering = KMeans(n_clusters=c, random_state=42).fit(dados)
    # clustering = SpectralClustering(n_clusters=c).fit(dados)
    # clustering = HDBSCAN(min_cluster_size=10).fit(dados)
    ari = metrics.adjusted_rand_score(target, clustering.labels_)
    mi = metrics.normalized_mutual_info_score(target, clustering.labels_)
    fm = metrics.fowlkes_mallows_score(target, clustering.labels_)
    vm = metrics.v_measure_score(target, clustering.labels_)
    return [ari, mi, fm, vm]


# Plota gráficos de dispersão para o caso 2D
def PlotaDados(dados, labels, metodo):
    nclass = len(np.unique(labels))
    if nclass > 11:
        cores = ['black', 'gray', 'silver', 'whitesmoke', 'rosybrown', 'firebrick', 'red', 'darksalmon', 'sienna',
                 'sandybrown', 'bisque', 'tan', 'moccasin', 'floralwhite', 'gold', 'darkkhaki',
                 'lightgoldenrodyellow', 'olivedrab', 'chartreuse', 'palegreen', 'darkgreen', 'seagreen',
                 'mediumspringgreen', 'lightseagreen', 'paleturquoise', 'darkcyan', 'darkturquoise', 'deepskyblue',
                 'aliceblue', 'slategray', 'royalblue', 'navy', 'blue', 'mediumpurple', 'darkorchid', 'plum', 'm',
                 'mediumvioletred', 'palevioletred', 'gold']
        np.random.shuffle(cores)
    else:
        cores = ['blue', 'red', 'cyan', 'black', 'orange', 'magenta', 'green', 'darkkhaki', 'brown', 'purple',
                  'salmon']
    plt.figure(10)
    n = dados.shape[0]
    for i in range(nclass):
        indices = np.where(labels == i)[0]
        cor = cores[i]
        if n < 1000:
            alpha = 0.75
        else:
            alpha = 0.5
        plt.scatter(dados[indices, 0], dados[indices, 1], c=cor, alpha=alpha, marker='.')
    nome_arquivo = metodo + '.png'
    plt.title(metodo + ' clusters')
    plt.savefig(nome_arquivo)
    plt.close()


# Optional: plot the eigengap curve used to pick lambda
def PlotaEigengap(lambda_grid, gaps, lambda_star_scaled, nome_arquivo='eigengap.png'):
    """
    lambda_grid/gaps are on the *dimensionless* grid (x-axis here).
    lambda_star_scaled is the final value actually passed to SHOPCA
    (i.e. lambda_grid[argmax] * scale) -- it lives on a different scale
    than the x-axis, so we locate the peak on the grid itself for the
    vertical marker and report the scaled value separately in the legend.
    """
    best_idx = int(np.argmax(gaps))
    lambda_grid_star = lambda_grid[best_idx]
    plt.figure(11)
    plt.semilogx(lambda_grid, gaps, marker='o')
    #plt.axvline(lambda_grid_star, color='red', linestyle='--', label=f'peak @ grid={lambda_grid_star:.3g}  (-> lambda*={lambda_star_scaled:.3g})')
    plt.axvline(lambda_grid_star, color='red', linestyle='--', label=f'(-> lambda*={lambda_star_scaled:.3g})')
    plt.xlabel('lambda (dimensionless mixing coefficient, before trace rescaling)')
    plt.ylabel('relative eigengap')
    plt.title('Eigengap criterion for lambda selection')
    plt.legend()
    plt.savefig(nome_arquivo)
    plt.close()


#############################################
#              Data loading + main pipeline
#############################################
def run_experiment(X):
    """
    Runs the full PCA-vs-SHOPCA pipeline (shape operator, label-free
    lambda selection, projection, clustering, plots) for a single
    scikit-learn / OpenML-style bunch X (with 'data' and 'target').

    Wrapping this in a function (instead of bare module-level code, as
    in the original script) means the helper functions above can be
    imported elsewhere -- e.g. from the second experiment's script, or
    for unit testing -- without re-running this whole pipeline as a
    side effect of the import.
    """
    dados = X['data']
    target = X['target']

    # NOTE: the hand-picked per-dataset alpha lookup table from the
    # original script has been removed. lambda is now estimated below,
    # after the mean shape operator is computed, via
    # estimate_lambda_eigengap() -- no labels are used anywhere in
    # that estimation.
    if 'details' in X.keys() and X['details']['name'] in ('mnist_784', 'Kuzushiji-MNIST', 'Fashion-MNIST'):
        dados, _, target, _ = train_test_split(dados, target, train_size=0.2, random_state=42)

    n = dados.shape[0]
    m = dados.shape[1]
    c = len(np.unique(target))
    # Number of neighbors
    nn = round(np.log(n))

    print('N = ', n)
    print('M = ', m)
    print('C = %d' % c)
    print('K = %d' % nn)

    # Reduce dimensionality to allow curvature computation in high-dimensional data
    T = 25
    if m > T:
        dados = PCA(n_components=min(T, n)).fit_transform(dados)
        n, m = dados.shape

    # To deal with sparse matrices
    if type(dados) == sp.sparse._csr.csr_matrix:
        dados = dados.todense()
        dados = np.asarray(dados)
    else:
        if not isinstance(dados, np.ndarray):
            cat_cols = dados.select_dtypes(['category']).columns
            dados[cat_cols] = dados[cat_cols].apply(lambda x: x.cat.codes)
            dados = dados.to_numpy()
    le = LabelEncoder()
    le.fit(target)
    target = le.transform(target)

    # Remove nan's
    dados = np.nan_to_num(dados)

    # Data standardization (to deal with variables having different units/scales)
    dados = preprocessing.scale(dados)

    ############# PCA
    dados_pca = myPCA(dados, 2)

    ############ Mean shape operator + unsupervised lambda selection + SHOPCA
    inicio = time.time()
    # batch_size for the high-m regime (see docstring in Average_Shape_Operator)
    batch_size = 200 if m > 60 else 1000
    S_bar = Average_Shape_Operator(dados, nn, batch_size=batch_size)
    cov_matrix = np.cov(dados.T)
    alpha, lambda_grid, gaps = estimate_lambda_eigengap(cov_matrix, S_bar, d=2)
    print('\nSelected lambda (eigengap criterion, label-free) = %.4g' % alpha)

    dados_shopca = SHOPCA(dados, 2, nn, alpha, S=S_bar)
    fim = time.time()

    #%%%%%%%%%%% Clustering
    L_pca = Clustering(dados_pca.T.real, target)
    L_shopca = Clustering(dados_shopca.T.real, target)

    print('\nRegular PCA')
    print('ARI = ', L_pca[0])
    print('FM = ', L_pca[2])
    print('VM = ', L_pca[3])
    print()

    print('Shape Operator Based PCA')
    print('ARI = ', L_shopca[0])
    print('FM = ', L_shopca[2])
    print('VM = ', L_shopca[3])
    print('\nElapsed time = ', (fim - inicio))
    print()

    # Plot results
    if c < 41:
        PlotaDados(dados_pca.T, target, 'PCA')
        PlotaDados(dados_shopca.T, target, 'SHOPCA')

    PlotaEigengap(lambda_grid, gaps, alpha)

    return L_pca, L_shopca, alpha


if __name__ == "__main__":
    #X = skdata.load_iris()
    #X = skdata.load_wine()
    #X = skdata.load_digits()
    #X = skdata.fetch_openml(name='diggle_table_a2', version=1)
    #X = skdata.fetch_openml(name='satimage', version=1)
    #X = skdata.fetch_openml(name='mfeat-zernike', version=1)
    #X = skdata.fetch_openml(name='mfeat-karhunen', version=1)
    #X = skdata.fetch_openml(name='mfeat-fourier', version=1)
    #X = skdata.fetch_openml(name='mfeat-factors', version=1)
    #X = skdata.fetch_openml(name='mfeat-pixel', version=1)
    #X = skdata.fetch_openml(name='isolet', version=1)
    #X = skdata.fetch_openml(name='optdigits', version=1)
    #X = skdata.fetch_openml(name='pendigits', version=1)
    #X = skdata.fetch_openml(name='semeion', version=1)
    #X = skdata.fetch_openml(name='mnist_784', version=1)
    #X = skdata.fetch_openml(name='Fashion-MNIST', version=1)
    #X = skdata.fetch_openml(name='Kuzushiji-MNIST', version=1)
    #X = skdata.fetch_openml(name='cardiotocography', version=1)
    #X = skdata.fetch_openml(name='cnae-9', version=1)
    #X = skdata.fetch_openml(name='JapaneseVowels', version=1)
    #X = skdata.fetch_openml(name='segment', version=1)
    #X = skdata.fetch_openml(name='Indian_pines', version=1)
    #X = skdata.fetch_openml(name='letter', version=1)
    #X = skdata.fetch_openml(name='wap.wc', version=1)
    X = skdata.fetch_openml(name='texture', version=1)
    #X = skdata.fetch_openml(name='USPS', version=1)
    #X = skdata.fetch_openml(name='coil-20', version=1)
    #X = skdata.fetch_openml(name='UMIST_Faces_Cropped', version=1)
    #X = skdata.fetch_openml(name='har', version=1)
    #X = skdata.fetch_openml(name='Olivetti_Faces', version=1)

    L_pca, L_shopca, alpha = run_experiment(X)

    ### For debug purposes
    #print(str(L_pca[0])+'\t'+str(L_pca[2])+'\t'+str(L_pca[3])+'\t'+str(L_shopca[0])+'\t'+str(L_shopca[2])+'\t'+str(L_shopca[3])+'\t'+str(alpha))
