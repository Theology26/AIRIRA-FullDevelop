import numpy as np
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
    r2_score,
)


def hitung_metrik_regresi(y_true, y_pred, n_features=None):
    """
    Menghitung metrik evaluasi regresi lengkap di luar R2 dan MAE:
    MAE, RMSE, MedAE, R2, Adjusted R2, MAPE, MdAPE, sMAPE, RMSLE,
    P95 Absolute Error, akurasi toleransi +/-15% dan +/-20%, serta MBE.
    """
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()

    err = yp - yt
    abs_err = np.abs(err)

    mae = float(mean_absolute_error(yt, yp))
    rmse = float(np.sqrt(mean_squared_error(yt, yp)))
    medae = float(median_absolute_error(yt, yp))
    r2 = float(r2_score(yt, yp))
    mbe = float(np.mean(err))
    p95_err = float(np.percentile(abs_err, 95))

    n = len(yt)
    if n_features is not None and n > n_features + 1:
        adj_r2 = float(1.0 - (1.0 - r2) * (n - 1) / (n - n_features - 1))
    else:
        adj_r2 = r2

    mask_pos = yt > 0
    if np.any(mask_pos):
        rel_err = abs_err[mask_pos] / yt[mask_pos]
        mape_pct = float(np.mean(rel_err) * 100.0)
        mdape_pct = float(np.median(rel_err) * 100.0)
        within_15_pct = float(np.mean(rel_err <= 0.15) * 100.0)
        within_20_pct = float(np.mean(rel_err <= 0.20) * 100.0)
    else:
        mape_pct = 0.0
        mdape_pct = 0.0
        within_15_pct = 0.0
        within_20_pct = 0.0

    denom = np.abs(yt) + np.abs(yp)
    mask_smape = denom > 0
    if np.any(mask_smape):
        smape_pct = float(np.mean(200.0 * abs_err[mask_smape] / denom[mask_smape]))
    else:
        smape_pct = 0.0

    yt_nonneg = np.maximum(0.0, yt)
    yp_nonneg = np.maximum(0.0, yp)
    rmsle = float(np.sqrt(np.mean((np.log1p(yp_nonneg) - np.log1p(yt_nonneg)) ** 2)))

    return {
        "mae": round(mae, 2),
        "rmse": round(rmse, 2),
        "medae": round(medae, 2),
        "r2": round(r2, 4),
        "adj_r2": round(adj_r2, 4),
        "mape_pct": round(mape_pct, 2),
        "mdape_pct": round(mdape_pct, 2),
        "smape_pct": round(smape_pct, 2),
        "rmsle": round(rmsle, 4),
        "p95_error": round(p95_err, 2),
        "within_15_pct": round(within_15_pct, 2),
        "within_20_pct": round(within_20_pct, 2),
        "mbe": round(mbe, 2),
    }


def hitung_pinball_loss(y_true, y_pred_q, alpha):
    """Menghitung pinball loss untuk prediksi kuantil pada tingkat alpha."""
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yq = np.asarray(y_pred_q, dtype=np.float64).ravel()
    diff = yt - yq
    return float(np.mean(np.maximum(alpha * diff, (alpha - 1.0) * diff)))


def hitung_metrik_kuantil(y_true, pred_q10, pred_q90):
    """Menghitung metrik interval kuantil 90%: cakupan, lebar rata-rata, dan pinball loss."""
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    q10 = np.minimum(np.asarray(pred_q10, dtype=np.float64).ravel(), np.asarray(pred_q90, dtype=np.float64).ravel())
    q90 = np.maximum(np.asarray(pred_q10, dtype=np.float64).ravel(), np.asarray(pred_q90, dtype=np.float64).ravel())
    cakupan = float(np.mean((yt >= q10) & (yt <= q90)) * 100.0)
    lebar = float(np.mean(q90 - q10))
    return {
        "cakupan_90": round(cakupan, 2),
        "lebar_rentang_usd": round(lebar, 2),
        "pinball_q10": round(hitung_pinball_loss(yt, q10, 0.10), 2),
        "pinball_q90": round(hitung_pinball_loss(yt, q90, 0.90), 2),
    }
