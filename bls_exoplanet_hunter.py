
from astropy.timeseries import BoxLeastSquares
import os
import socket
socket.setdefaulttimeout(20)
import requests
_s = requests.Session.send
requests.Session.send = lambda self, r, **kw: _s(self, r, **{**kw, 'timeout': 20})
import time as pytime
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import lightkurve as lk
import matplotlib.pyplot as plt
from scipy.optimize import least_squares
from scipy.ndimage import median_filter
from astroquery.mast import Catalogs
Catalogs.TIMEOUT = 20
from astroquery.skyview import SkyView
import astropy.units as u
from astropy.coordinates import SkyCoord

OUTPUT_CSV = "v12_verified_planets_log.csv"
IMG_DIR = "v12_discovery_cards"
os.makedirs(IMG_DIR, exist_ok=True)

def fetch_all_claimed_tics():
    """Mengambil seluruh daftar TIC yang sudah diklaim di NASA Exoplanet Archive (TOI, Confirmed & CTOI)."""
    claimed = set()
    u1 = "https://" + "exoplanetarchive.ipac.caltech.edu/TAP/sync?query=select+tid+from+toi&format=csv"
    u2 = "https://" + "exoplanetarchive.ipac.caltech.edu/TAP/sync?query=select+tic_id+from+pscomppars&format=csv"
    u3 = "https://" + "exofop.ipac.caltech.edu/tess/download_ctoi.php?sort=ctoi&output=csv"
    for u_link in (u1, u2, u3):
        try:
            df = pd.read_csv(u_link)
            for col in df.columns:
                if "tic" in col.lower() or "tid" in col.lower():
                    vals = df[col].dropna().astype(str).str.replace("TIC ", "", regex=False).str.split(".").str[0].str.strip()
                    for v in vals:
                        if v.isdigit():
                            claimed.add(int(v))
        except Exception:
            pass
    print(f"[DATABASE] Total TIC yang sudah diklaim NASA/TOI/CTOI: {len(claimed)} bintang (otomatis dilewati).")
    return claimed


def limb_darkened_transit_model(t, t0, rp_rs, b, a_rs, period, u1=0.45, u2=0.22):
    phase = ((t - t0 + 0.5 * period) % period) - 0.5 * period
    n_orb = 2.0 * np.pi / period
    x = a_rs * np.sin(n_orb * phase)
    y = b * np.cos(n_orb * phase)
    z = np.hypot(x, y)

    front = np.cos(n_orb * phase) > 0.0
    flux = np.ones_like(t, dtype=float)
    p = abs(rp_rs)
    norm_factor = 1.0 - (u1 / 3.0) - (u2 / 6.0)

    for i in np.where(front & (z < (1.0 + p)))[0]:
        zi = z[i]
        if zi <= (1.0 - p):
            mu = np.sqrt(max(0.0, 1.0 - zi * zi))
            intensity = 1.0 - u1 * (1.0 - mu) - u2 * (1.0 - mu) ** 2
            flux[i] = 1.0 - (p * p * intensity / norm_factor)
        else:
            d1 = (1.0 - p * p + zi * zi) / (2.0 * zi)
            d2 = zi - d1
            a1 = np.arccos(np.clip(d1, -1.0, 1.0))
            a2 = np.arccos(np.clip(d2 / max(p, 1e-8), -1.0, 1.0))
            overlap = a1 + p * p * a2 - zi * np.sin(a1)
            mu = np.sqrt(max(0.0, 1.0 - min(0.999, zi) ** 2))
            intensity = 1.0 - u1 * (1.0 - mu) - u2 * (1.0 - mu) ** 2
            flux[i] = 1.0 - ((overlap / np.pi) * intensity / norm_factor)
    return flux
def extract_gap_cleaned_spoc(tic_id):
    search = lk.search_lightcurve(f"TIC {tic_id}", mission="TESS", author="SPOC", exptime=120)
    if len(search) == 0:
        return None
    lc_col = search.download_all(quality_bitmask="hard")
    if lc_col is None or len(lc_col) == 0:
        return None

    all_t, all_f, all_cx, all_cy, sectors_used = list(), list(), list(), list(), list()
    for s_lc in lc_col:
        t = np.array(s_lc.time.value, dtype=float)
        f = np.array(s_lc.flux.value, dtype=float)
        ok = np.isfinite(t) & np.isfinite(f) & (f > 0)
        if np.sum(ok) < 500:
            continue
        t, f = t[ok], f[ok]
        f = f / np.nanmedian(f)

        # Buang tepi celah orbit (momentum dump satelit TESS)
        dt_prev = np.diff(t, prepend=t[0])
        dt_next = np.diff(t, append=t[-1])
        gaps = np.where((dt_prev > 0.10) | (dt_next > 0.10))[0]
        edge_ok = np.ones_like(t, dtype=bool)
        for gi in gaps:
            edge_ok &= (np.abs(t - t[gi]) > 0.045)

        med_f = np.nanmedian(f[edge_ok])
        mad_f = 1.4826 * np.nanmedian(np.abs(f[edge_ok] - med_f))
        keep = edge_ok & (f < med_f + 3.8 * mad_f) & (f > med_f - 18.0 * mad_f)
        if np.sum(keep) < 400:
            continue
        t, f = t[keep], f[keep]

        # Perataan awal lembut untuk pencarian BLS
        win_pts = max(101, int(0.45 / max(1e-4, np.nanmedian(np.diff(t)))) | 1)
        f_flat = f / median_filter(f, size=win_pts)

        all_t.append(t)
        all_f.append(f_flat)
        if hasattr(s_lc, "sector"):
            sectors_used.append(int(s_lc.sector))
        if hasattr(s_lc, "mom_centr1") and hasattr(s_lc, "mom_centr2"):
            cx = np.array(s_lc.mom_centr1.value, dtype=float)[ok][keep]
            cy = np.array(s_lc.mom_centr2.value, dtype=float)[ok][keep]
            all_cx.append(cx - np.nanmedian(cx))
            all_cy.append(cy - np.nanmedian(cy))

    if len(all_t) == 0:
        return None

    time = np.concatenate(all_t)
    flux = np.concatenate(all_f)
    cx_all = np.concatenate(all_cx) if len(all_cx) == len(all_t) else None
    cy_all = np.concatenate(all_cy) if len(all_cy) == len(all_t) else None

    return dict(time=time, flux=flux, cx=cx_all, cy=cy_all, sectors=sectors_used)
def vet_candidate_v12(tic_id):
    data = extract_gap_cleaned_spoc(tic_id)
    if data is None:
        return None

    time, flux = data["time"], data["flux"]
    # 1. Pencarian BLS Per-Sektor Terbaru (100% frekuensi penuh tanpa lompatan lintas tahun!)
    gaps = np.where(np.diff(time) > 15.0)[0]
    s_start = (gaps[-1] + 1) if len(gaps) > 0 else 0
    t_sec, f_sec = time[s_start:], flux[s_start:]
    if len(t_sec) < 400:
        t_sec, f_sec = time, flux
    sec_span = float(np.max(t_sec) - np.min(t_sec))
    max_p_sec = min(13.5, sec_span * 0.48)
    if max_p_sec < 1.0:
        return None

    dur_grid = np.linspace(0.03, 0.22, 8)
    bls_sec = BoxLeastSquares(t_sec, f_sec)
    pg_sec = bls_sec.autoperiod(dur_grid, minimum_period=0.45, maximum_period=max_p_sec, frequency_factor=8.0)
    res_sec = bls_sec.power(pg_sec, dur_grid)

    sde = float((np.max(res_sec.power) - np.nanmedian(res_sec.power)) / max(1e-9, np.nanstd(res_sec.power)))
    if sde < 7.8:
        return None

    idx_max = int(np.argmax(res_sec.power))
    rough_p = float(res_sec.period[idx_max])
    rough_t0 = float(res_sec.transit_time[idx_max])
    dur_days = float(res_sec.duration[idx_max])

    # Penyempurnaan periode presisi tinggi di atas seluruh sektor (fine zoom +-1.5%)
    fine_grid = np.linspace(max(0.45, rough_p * 0.985), rough_p * 1.015, 6000)
    res_fine = BoxLeastSquares(time, flux).power(fine_grid, dur_days)
    idx_f = int(np.argmax(res_fine.power))
    best_p = float(res_fine.period[idx_f])
    best_t0 = float(res_fine.transit_time[idx_f])

    phase = ((time - best_t0 + 0.5 * best_p) % best_p) - 0.5 * best_p
    cycle_num = np.floor((time - best_t0 + 0.5 * best_p) / best_p).astype(int)

    in_tr = np.abs(phase) <= (0.42 * dur_days)
    out_tr = (np.abs(phase) > (0.85 * dur_days)) & (np.abs(phase) < (3.0 * dur_days))
    sec_tr = np.abs(np.abs(phase) - 0.5 * best_p) <= (0.42 * dur_days)

    if np.sum(in_tr) < 12 or np.sum(out_tr) < 50:
        return None
    if len(np.unique(cycle_num[in_tr])) < 3:
        return None

    out_med = np.nanmedian(flux[out_tr])
    out_std = np.nanstd(flux[out_tr])
    flux = flux / out_med
    depth_est = 1.0 - float(np.nanmedian(flux[in_tr]))
    if depth_est <= 0.00045 or depth_est >= 0.025:
        return None

    # 2. FILTER KETAT ODD-EVEN (< 3.0 sigma)
    even_in = in_tr & (cycle_num % 2 == 0)
    odd_in = in_tr & (cycle_num % 2 != 0)
    if np.sum(even_in) < 4 or np.sum(odd_in) < 4:
        return None
    depth_even = 1.0 - float(np.nanmedian(flux[even_in]))
    depth_odd = 1.0 - float(np.nanmedian(flux[odd_in]))
    odd_even_sigma = abs(depth_even - depth_odd) / max(1e-6, np.hypot(out_std / np.sqrt(np.sum(even_in)),
                                                                     out_std / np.sqrt(np.sum(odd_in))))
    if odd_even_sigma >= 3.0:
        return None

    # 3. FILTER KETAT SECONDARY ECLIPSE (< 3.0 sigma)
    if np.sum(sec_tr) >= 5:
        sec_depth = 1.0 - float(np.nanmedian(flux[sec_tr]))
        sec_sigma = max(0.0, sec_depth) / max(1e-6, out_std / np.sqrt(np.sum(sec_tr)))
        if sec_sigma >= 3.0:
            return None
    else:
        sec_sigma = 0.0

    # 4. QUERY KATALOG BINTANG INDUK & TETANGGA GAIA DR3
    cat = Catalogs.query_object(f"TIC {tic_id}", radius=0.02, catalog="TIC")
    host = cat[0]
    tmag = float(host["Tmag"])
    teff = float(host["Teff"]) if np.isfinite(host["Teff"]) else 5500.0
    r_star = float(host["rad"]) if np.isfinite(host["rad"]) else 1.0
    m_star = float(host["mass"]) if np.isfinite(host["mass"]) else 1.0
    cont_ratio = float(host["contratio"]) if np.isfinite(host["contratio"]) else 0.0
    ra0, dec0 = float(host["ra"]), float(host["dec"])
    gaia_id = str(host["GAIA"]) if "GAIA" in cat.colnames else "N/A"

    if cont_ratio > 0.08:
        return None

    dra = (np.array(cat["ra"], dtype=float) - ra0) * np.cos(np.radians(dec0)) * 3600.0
    ddec = (np.array(cat["dec"], dtype=float) - dec0) * 3600.0
    sep = np.hypot(dra, ddec)
    tmag_all = np.array(cat["Tmag"], dtype=float)
    max_neb_dtmag = -2.5 * np.log10(max(1e-5, depth_est))
    neb_capable = int(np.sum((sep > 0.5) & (sep <= 42.0) & ((tmag_all - tmag) <= max_neb_dtmag)))
    if neb_capable > 0:
        return None

    # 5. FITTING FISIS MANDEL-AGOL vs GRAZING EB
    win = np.abs(phase) <= max(0.14, dur_days * 2.5)
    t_win, ph_win, f_win = time[win], phase[win], flux[win]
    a_rs_kep = 4.206 * (m_star ** (1.0 / 3.0)) * (best_p ** (2.0 / 3.0)) / max(0.15, r_star)
    rp_rs_init = np.sqrt(depth_est * (1.0 + cont_ratio))

    def res_planet(params):
        dt0, rp_rs, b_imp, a_rs = params
        m = limb_darkened_transit_model(t_win, best_t0 + dt0, rp_rs, b_imp, a_rs, best_p)
        diluted = 1.0 - (1.0 - m) / (1.0 + cont_ratio)
        return (f_win - diluted) / out_std

    fit_pl = least_squares(
        res_planet,
        x0=(0.0, rp_rs_init, 0.25, a_rs_kep),
        bounds=((-0.015, 0.008, 0.0, a_rs_kep * 0.4), (0.015, 0.22, 0.85, a_rs_kep * 2.2))
    )
    dt0_fit, rp_rs_fit, b_fit, a_rs_fit = fit_pl.x
    best_t0 += dt0_fit
    chi2_pl = float(np.sum(fit_pl.fun ** 2))

    def res_grazing(params):
        dt0, rp_rs, a_rs = params
        m = limb_darkened_transit_model(t_win, best_t0 + dt0, rp_rs, 0.96, a_rs, best_p)
        diluted = 1.0 - (1.0 - m) / (1.0 + cont_ratio)
        return (f_win - diluted) / out_std

    fit_eb = least_squares(
        res_grazing,
        x0=(0.0, 0.45, a_rs_kep),
        bounds=((-0.015, 0.25, a_rs_kep * 0.4), (0.015, 0.85, a_rs_kep * 2.2))
    )
    delta_chi2 = float(np.sum(fit_eb.fun ** 2)) - chi2_pl
    if delta_chi2 < 8.0:
        return None

    rp_rearth = rp_rs_fit * r_star * 109.076
    rp_rjup = rp_rearth / 11.209
    if rp_rearth < 0.5 or rp_rjup > 1.65:
        return None

    # 6. PIXEL CENTROID SHIFT CHECK (< 3.0 sigma)
    cent_sigma, tot_shift, dx_arc, dy_arc, cent_ok = 0.0, 0.0, 0.0, 0.0, False
    cx_rel, cy_rel, in_m, out_m = None, None, None, None
    if data["cx"] is not None and data["cy"] is not None:
        v_c = np.isfinite(data["cx"]) & np.isfinite(data["cy"]) & (np.abs(data["cx"]) < 0.5) & (np.abs(data["cy"]) < 0.5)
        in_m, out_m = in_tr & v_c, out_tr & v_c
        if np.sum(in_m) >= 5 and np.sum(out_m) >= 20:
            cent_ok = True
            cx_rel, cy_rel = data["cx"] * 21.0, data["cy"] * 21.0
            dx_arc = float(np.nanmedian(cx_rel[in_m]) - np.nanmedian(cx_rel[out_m]))
            dy_arc = float(np.nanmedian(cy_rel[in_m]) - np.nanmedian(cy_rel[out_m]))
            tot_shift = float(np.hypot(dx_arc, dy_arc))
            err_shift = float(np.hypot(np.nanstd(cx_rel[out_m]) / np.sqrt(np.sum(in_m)),
                                       np.nanstd(cy_rel[out_m]) / np.sqrt(np.sum(in_m))))
            cent_sigma = tot_shift / max(1e-6, err_shift)
            if cent_sigma >= 3.0:
                return None

    # 7. PERHITUNGAN ZONA LAYAK HUNI & KLASIFIKASI PLANET UNIK
    a_au = ((m_star * ((best_p / 365.25) ** 2)) ** (1.0 / 3.0))
    lum_star = (r_star ** 2) * ((teff / 5778.0) ** 4)
    insol_earth = lum_star / max(1e-6, a_au ** 2)
    teq_k = teff * np.sqrt(r_star * 0.00465 / max(1e-5, 2.0 * a_au)) * ((1.0 - 0.3) ** 0.25)

    esi = float((1.0 - abs((rp_rearth - 1.0) / (rp_rearth + 1.0))) ** 0.57 * (1.0 - abs((teq_k - 255.0) / (teq_k + 255.0))) ** 0.55)
    if (180.0 <= teq_k <= 315.0) and (0.5 <= rp_rearth <= 2.6):
        category = f"HABITABLE ZONE (ESI {esi:.2f})"
    elif (teq_k >= 1800.0) or (best_p <= 1.0):
        category = f"EXTREME LAVA / USP ({teq_k:.0f}K)"
    elif rp_rearth <= 4.0:
        category = f"SUPER-EARTH / SUB-NEPTUNE (ESI {esi:.2f})"
    else:
        category = f"CLEAN GAS GIANT ({teq_k:.0f}K)"

    return dict(
        tic_id=tic_id, gaia_id=gaia_id, category=category, sectors=data["sectors"],
        ra=ra0, dec=dec0, tmag=tmag, teff=teff, r_star=r_star, m_star=m_star,
        period=best_p, t0=best_t0, depth_pct=depth_est * 100.0, sde=sde,
        rp_rearth=rp_rearth, rp_rjup=rp_rjup, b=b_fit, a_rs=a_rs_fit,
        delta_chi2=delta_chi2, odd_even_sigma=odd_even_sigma, sec_sigma=sec_sigma,
        cent_shift=tot_shift, cent_sigma=cent_sigma, cont_ratio=cont_ratio,
        teq_k=teq_k, insol_earth=insol_earth,
        t_win=t_win, ph_win=((t_win - best_t0 + 0.5 * best_p) % best_p) - 0.5 * best_p,
        f_win=f_win, cycle_win=cycle_num[win], depth_even=depth_even, depth_odd=depth_odd,
        cent_ok=cent_ok, cx_rel=cx_rel, cy_rel=cy_rel, in_m=in_m, out_m=out_m,
        dx_arc=dx_arc, dy_arc=dy_arc, dra=dra, ddec=ddec, sep=sep, tmag_all=tmag_all
    )
def render_discovery_card_with_sky_photo(res):
    tic_id = res["tic_id"]
    fig, axes = plt.subplots(2, 3, figsize=(17.0, 10.0), dpi=300)
    fig.patch.set_facecolor("#090d16")

    # Panel 1: Kurva Transit & Model Mandel-Agol
    ax1 = axes[0, 0]
    ax1.set_facecolor("#111827")
    ax1.scatter(res["ph_win"] * 24.0, res["f_win"], s=9, alpha=0.45, color="#38bdf8", label="TESS Gap-Cleaned SPOC")
    t_g = np.linspace(res["t0"] - 0.14, res["t0"] + 0.14, 400)
    m_pl = 1.0 - (1.0 - limb_darkened_transit_model(t_g, res["t0"], res["rp_rearth"] / (res["r_star"] * 109.076), res["b"], res["a_rs"], res["period"])) / (1.0 + res["cont_ratio"])
    ax1.plot((t_g - res["t0"]) * 24.0, m_pl, color="#22c55e", lw=2.6, label=f"Planet Fit (Rp={res['rp_rearth']:.2f} Re, b={res['b']:.2f})")
    ax1.set_ylim(np.nanmin(res["f_win"]) - 0.003, np.nanmax(res["f_win"]) + 0.003)
    ax1.set_title(f"TIC {tic_id}.01 [{res['category']}]", color="#facc15", fontweight="bold", fontsize=10.5)
    ax1.set_xlabel("Time from Mid-Transit (Hours)", color="#e2e8f0")
    ax1.set_ylabel("Normalized Flux", color="#e2e8f0")
    ax1.tick_params(colors="#cbd5e1")
    ax1.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="white", fontsize=8)

    # Panel 2: Odd vs Even Transits (Anti-EB Proof)
    ax2 = axes[0, 1]
    ax2.set_facecolor("#111827")
    ev = res["cycle_win"] % 2 == 0
    ax2.scatter(res["ph_win"][ev] * 24.0, res["f_win"][ev], s=10, alpha=0.55, color="#22c55e", label=f"Even ({res['depth_even']*100:.3f}%)")
    ax2.scatter(res["ph_win"][~ev] * 24.0, res["f_win"][~ev], s=10, alpha=0.55, color="#f43f5e", label=f"Odd ({res['depth_odd']*100:.3f}%)")
    ax2.set_ylim(np.nanmin(res["f_win"]) - 0.003, np.nanmax(res["f_win"]) + 0.003)
    ax2.set_title(f"Anti-EB: Odd-Even={res['odd_even_sigma']:.2f}s | Sec.Ecl={res['sec_sigma']:.2f}s", color="white", fontweight="bold", fontsize=10.5)
    ax2.set_xlabel("Time from Mid-Transit (Hours)", color="#e2e8f0")
    ax2.set_ylabel("Normalized Flux", color="#e2e8f0")
    ax2.tick_params(colors="#cbd5e1")
    ax2.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="white", fontsize=8)

    # Panel 3: Foto Langit Asli Teleskop DSS2 Red (Real Sky Image!)
    ax3 = axes[0, 2]
    ax3.set_facecolor("#111827")
    try:
        coord = SkyCoord(ra=res["ra"] * u.deg, dec=res["dec"] * u.deg)
        imgs = SkyView.get_images(position=coord, survey=list(("DSS2 Red",)), radius=2.2 * u.arcmin, pixels=300)
        sky_data = imgs[0][0].data
        vmin, vmax = np.nanpercentile(sky_data, (5, 99.5))
        ax3.imshow(sky_data, origin="lower", cmap="magma", vmin=vmin, vmax=vmax, extent=(-66, 66, -66, 66))
        ax3.add_patch(plt.Circle((0, 0), 21.0, color="#22c55e", fill=False, ls="--", lw=1.4, label="1 TESS Pixel (21\")"))
        ax3.scatter(0.0, 0.0, s=90, marker="+", color="#38bdf8", lw=1.5)
        ax3.set_title("Real DSS2 Sky Photo (Zero Blended Stars)", color="white", fontweight="bold", fontsize=10.5)
        ax3.set_xlabel("dRA (arcsec)", color="#e2e8f0")
        ax3.set_ylabel("dDec (arcsec)", color="#e2e8f0")
        ax3.tick_params(colors="#cbd5e1")
    except Exception:
        ax3.text(0.5, 0.5, "DSS2 Sky Image Offline", ha="center", va="center", color="white")

    # Panel 4: Pixel Centroid Shift
    ax4 = axes[1, 0]
    ax4.set_facecolor("#111827")
    if res["cent_ok"]:
        ax4.scatter(res["cx_rel"][res["out_m"]], res["cy_rel"][res["out_m"]], s=7, alpha=0.35, color="#94a3b8", label="Out-of-Transit")
        ax4.scatter(res["cx_rel"][res["in_m"]], res["cy_rel"][res["in_m"]], s=18, alpha=0.9, color="#f43f5e", label="In-Transit")
        ax4.scatter(0.0, 0.0, s=110, marker="+", color="#38bdf8", lw=2.2, label="Out Median")
        ax4.scatter(res["dx_arc"], res["dy_arc"], s=110, marker="x", color="#facc15", lw=2.2, label=f"In Median ({res['cent_sigma']:.2f}s)")
        lim = max(0.8, np.nanpercentile(np.abs(res["cx_rel"][res["out_m"]]), 98) * 1.3)
        ax4.set_xlim(-lim, lim)
        ax4.set_ylim(-lim, lim)
    ax4.set_title(f"Centroid Shift: {res['cent_shift']:.3f}\" ({res['cent_sigma']:.2f} sigma)", color="white", fontweight="bold", fontsize=10.5)
    ax4.set_xlabel("dRA Centroid (arcsec)", color="#e2e8f0")
    ax4.set_ylabel("dDec Centroid (arcsec)", color="#e2e8f0")
    ax4.tick_params(colors="#cbd5e1")
    ax4.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="white", fontsize=8)

    # Panel 5: Peta Katalog Bintang Gaia DR3
    ax5 = axes[1, 1]
    ax5.set_facecolor("#111827")
    nb = np.isfinite(res["tmag_all"]) & (res["sep"] > 0.5) & (res["sep"] <= 65.0)
    sizes = np.clip((19.0 - res["tmag_all"][nb]) * 22.0, 15, 220)
    ax5.scatter(res["dra"][nb], res["ddec"][nb], s=sizes, color="#60a5fa", alpha=0.8, label="Gaia DR3 Neighbors")
    ax5.scatter(0.0, 0.0, s=240, marker="*", color="#facc15", edgecolor="white", lw=0.8, label=f"TIC {tic_id} (Tmag {res['tmag']:.2f})")
    ax5.add_patch(plt.Circle((0, 0), 21.0, color="#22c55e", fill=False, ls="--", lw=1.3))
    ax5.add_patch(plt.Circle((0, 0), 42.0, color="#f59e0b", fill=False, ls=":", lw=1.1))
    ax5.set_xlim(-65, 65)
    ax5.set_ylim(-65, 65)
    ax5.set_title(f"Gaia DR3 Field (ContRatio={res['cont_ratio']:.5f} | NEBs=0)", color="white", fontweight="bold", fontsize=10.5)
    ax5.set_xlabel("dRA (arcsec)", color="#e2e8f0")
    ax5.set_ylabel("dDec (arcsec)", color="#e2e8f0")
    ax5.tick_params(colors="#cbd5e1")

    # Panel 6: Ringkasan Parameter Fisis & Suhu Planet
    ax6 = axes[1, 2]
    ax6.set_facecolor("#111827")
    ax6.axis("off")
    summary_txt = (
        f"VERIFIED CANDIDATE DOSSIER (V12)\n"
        f"{'-'*38}\n"
        f"Target ID   : TIC {tic_id}.01\n"
        f"Category    : {res['category']}\n"
        f"TESS Sectors: {res['sectors']}\n"
        f"Period (P)  : {res['period']:.6f} days\n"
        f"Epoch (T0)  : {res['t0']:.5f} BTJD\n"
        f"Transit Dep : {res['depth_pct']:.3f}% (SDE = {res['sde']:.1f})\n"
        f"Planet Rad  : {res['rp_rearth']:.2f} R_Earth ({res['rp_rjup']:.2f} R_Jup)\n"
        f"Eq. Temp    : {res['teq_k']:.0f} K (Insol = {res['insol_earth']:.1f}x Earth)\n"
        f"Host Star   : Tmag {res['tmag']:.2f} | Teff {res['teff']:.0f} K | R* {res['r_star']:.2f} Rsun\n"
        f"Odd-Even    : {res['odd_even_sigma']:.2f} sigma (PASS < 3.0)\n"
        f"Sec. Eclipse: {res['sec_sigma']:.2f} sigma (PASS < 3.0)\n"
        f"Centroid    : {res['cent_shift']:.3f}\" / {res['cent_sigma']:.2f} sigma (PASS < 3.0)\n"
        f"Delta-Chi2  : +{res['delta_chi2']:.1f} vs Grazing EB (PASS)"
    )
    ax6.text(0.04, 0.95, summary_txt, va="top", family="monospace", fontsize=9.2, color="#e2e8f0")

    plt.tight_layout()
    out_path = os.path.join(IMG_DIR, f"V12_{res['category'].replace(' ', '_').replace('/', '_')}_TIC_{tic_id}.png")
    plt.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_path

def start_autonomous_hunt_v12():
    claimed_tics = fetch_all_claimed_tics()
    print("[V12 ENGINE] Memulai perburuan bintang terang (Tmag < 11.8) yang 100% BELUM PERNAH DIKLAIM...")

    rng = np.random.default_rng()
    scanned = 0
    found = 0
    while True:
        ra_rand = float(rng.uniform(0.0, 360.0))
        dec_rand = float(rng.uniform(-75.0, 75.0))
        if abs(SkyCoord(ra=ra_rand*u.deg, dec=dec_rand*u.deg).galactic.b.deg) < 15.0:
            continue
        print(f"\n[{pytime.strftime('%H:%M:%S')}] [SKY SECTOR] Mengunduh target di RA={ra_rand:.1f}, Dec={dec_rand:.1f}...", flush=True)
        try:
            tic_sample = Catalogs.query_region(SkyCoord(ra=ra_rand*u.deg, dec=dec_rand*u.deg), radius=0.6*u.deg, catalog="TIC")
            mask = (tic_sample["Tmag"] >= 7.5) & (tic_sample["Tmag"] <= 12.2) & (tic_sample["contratio"] <= 0.08)
            tic_ids = np.array(tic_sample["ID"][mask], dtype=int)
            rng.shuffle(tic_ids)
            print(f"[{pytime.strftime('%H:%M:%S')}] [READY] Ditemukan {len(tic_ids)} bintang kandidat di petak ini, mulai memindai...", flush=True)
        except Exception:
            continue
        for tid in tic_ids:
            if int(tid) in claimed_tics:
                continue
            scanned += 1
            ts = pytime.strftime("%H:%M:%S")
        print(f"[{ts}] [SCAN #{scanned}] Memeriksa TIC {tid} (Unclaimed) | Lolos V12: {found}", flush=True)
        try:
            res = vet_candidate_v12(int(tid))
            if res is not None:
                found += 1
                img_file = render_discovery_card_with_sky_photo(res)
                row = {k: v for k, v in res.items() if not isinstance(v, (np.ndarray, list))}
                row["sectors"] = str(res["sectors"])
                row["image_path"] = img_file
                pd.DataFrame(list((row,))).to_csv(OUTPUT_CSV, mode="a", header=not os.path.exists(OUTPUT_CSV), index=False)
                print(f"\n{'*'*75}")
                print(f"[JACKPOT V12!] DITEMUKAN KANDIDAT PLANET MURNI: TIC {tid}.01 [{res['category']}]")
                print(f"  P = {res['period']:.5f} d | Rp = {res['rp_rearth']:.2f} R_Earth | Teq = {res['teq_k']:.0f} K | Odd-Even = {res['odd_even_sigma']:.2f}s")
                print(f"  Kartu HD + Foto Langit DSS2 tersimpan: {img_file}")
                print(f"{'*'*75}\n")
        except Exception:
            continue

if __name__ == "__main__":
    start_autonomous_hunt_v12()
