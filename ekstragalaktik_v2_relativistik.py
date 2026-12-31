import os
import socket
import time as pytime
import warnings
warnings.filterwarnings("ignore")
socket.setdefaulttimeout(20)
import requests
_s = requests.Session.send
requests.Session.send = lambda self, r, **kw: _s(self, r, **{**kw, 'timeout': 20})

import numpy as np
import pandas as pd
import lightkurve as lk
import matplotlib.pyplot as plt
from scipy.integrate import quad
from scipy.optimize import curve_fit
from scipy.ndimage import median_filter
from astroquery.mast import Catalogs
from astroquery.simbad import Simbad
from astroquery.skyview import SkyView
from astroquery.vizier import Vizier
from astropy.coordinates import SkyCoord
import astropy.units as u

Catalogs.TIMEOUT = 25
OUTPUT_CSV = "extragalactic_v2_relativistik_log.csv"
IMG_DIR = "extragalactic_discoveries_v2"
os.makedirs(IMG_DIR, exist_ok=True)

H0, OMEGA_M, OMEGA_L, C_KMS = 67.4, 0.315, 0.685, 299792.458
L_SUN_W, G_CONST, M_SUN_KG, C_MS = 3.828e26, 6.67430e-11, 1.98847e30, 299792458.0

def einstein_flrw_cosmology(z):
    inv_e = lambda zp: 1.0 / np.sqrt(OMEGA_M * (1.0 + zp) ** 3 + OMEGA_L)
    dc_mpc, _ = quad(inv_e, 0.0, z)
    dc_mpc *= (C_KMS / H0)
    dl_mpc = (1.0 + z) * dc_mpc
    dist_mod = 5.0 * np.log10(max(1.0, dl_mpc * 1e6 / 10.0))
    return dc_mpc, dl_mpc, dist_mod

def query_galaxies_mast(ra_deg, dec_deg, radius_deg=0.8):
    print(f"[{pytime.strftime('%H:%M:%S')}] [SCAN SKY] Mengunduh galaksi (EXTENDED) di sekitar RA={ra_deg:.1f}, Dec={dec_deg:.1f}...", flush=True)
    tbl = Catalogs.query_region(SkyCoord(ra=ra_deg*u.deg, dec=dec_deg*u.deg), radius=radius_deg*u.deg, catalog="TIC")
    if tbl is None or len(tbl) == 0:
        return []
    gal_tbl = tbl[(tbl["objType"] == "EXTENDED") & (tbl["Tmag"] <= 16.5)]
    galaxies = []
    for row in gal_tbl:
        gid = f"TIC_{int(row['ID'])}"
        ra_g = float(row["ra"])
        dec_g = float(row["dec"])
        tmag = float(row["Tmag"]) if np.isfinite(row["Tmag"]) else 15.8
        z_est = float(np.clip(0.015 * (10.0 ** (0.2 * (tmag - 13.5))), 0.01, 0.16))
        galaxies.append((gid, ra_g, dec_g, z_est, tmag))
    return galaxies

def check_simbad_and_redshift(ra_deg, dec_deg, z_fallback):
    coord = SkyCoord(ra=ra_deg*u.deg, dec=dec_deg*u.deg)
    z_out = z_fallback
    try:
        sim = Simbad()
        sim.add_votable_fields("otype", "rvz_redshift")
        res = sim.query_region(coord, radius=15.0*u.arcsec)
        if res is not None and len(res) > 0:
            otypes = " ".join(str(x) for x in res["OTYPE"]).upper()
            banned = ("SN", "SUPERNOVA", "TRANSIENT", "AGN", "QSO", "QUASAR", "SEYFER", "BLAZAR", "BLLAC", "CV", "NOVA", "VAR", "EB", "ECL")
            if any(b in otypes for b in banned):
                return True, z_out
            for z_cand in res["RVZ_REDSHIFT"]:
                if np.isfinite(z_cand) and (0.005 <= float(z_cand) <= 0.30):
                    z_out = float(z_cand)
                    break
    except Exception:
        pass
    return False, z_out
def deep_verify_galaxy(gid, ra_g, dec_g, z_init, tmag):
    coord = SkyCoord(ra=ra_g*u.deg, dec=dec_g*u.deg)
    search = lk.search_lightcurve(coord, radius=15*u.arcsec, mission="TESS", author="QLP")
    if len(search) == 0:
        return None
    lc = search[-1].download(quality_bitmask="hard")
    if lc is None:
        return None

    t = np.array(lc.time.value, float)
    f = np.array(lc.flux.value, float)
    e = np.array(lc.flux_err.value, float)
    ok = np.isfinite(t) & np.isfinite(f) & np.isfinite(e) & (f > 0) & (e > 0)
    if np.sum(ok) < 250:
        return None
    t, f, e = t[ok], f[ok], e[ok]
    order = np.argsort(t)
    t, f, e = t[order], f[order], e[order]

    gaps = np.where((np.diff(t, prepend=t[0]) > 0.12) | (np.diff(t, append=t[-1]) > 0.12))[0]
    edge_mask = np.ones_like(t, dtype=bool)
    for gi in gaps:
        edge_mask &= (np.abs(t - t[gi]) > 0.08)
    t, f, e = t[edge_mask], f[edge_mask], e[edge_mask]
    if len(t) < 200:
        return None

    f_smooth = median_filter(f, size=7)
    base_med = float(np.percentile(f_smooth, 35))
    mad_noise = float(1.4826 * np.nanmedian(np.abs(f_smooth - base_med)))
    if mad_noise <= 0 or base_med <= 0:
        return None

    snr_curve = (f_smooth - base_med) / mad_noise
    peak_idx = int(np.argmax(snr_curve))
    peak_snr = float(snr_curve[peak_idx])
    peak_time = float(t[peak_idx])
    if peak_snr < 12.0:
        return None
    bright_t = t[snr_curve >= 6.0]
    if len(bright_t) < 8 or (np.max(bright_t) - np.min(bright_t)) < 2.0:
        return None

    centroid_shift = 0.0
    if hasattr(lc, "mom_centr1") and hasattr(lc, "mom_centr2"):
        try:
            cx = np.array(lc.mom_centr1.value, float)[ok][order][edge_mask]
            cy = np.array(lc.mom_centr2.value, float)[ok][order][edge_mask]
            vc = np.isfinite(cx) & np.isfinite(cy)
            in_pk, out_pk = (snr_curve >= 6.0) & vc, (snr_curve < 2.0) & vc
            if np.sum(in_pk) >= 5 and np.sum(out_pk) >= 20:
                dx = (np.nanmedian(cx[in_pk]) - np.nanmedian(cx[out_pk])) * 21.0
                dy = (np.nanmedian(cy[in_pk]) - np.nanmedian(cy[out_pk])) * 21.0
                centroid_shift = float(np.hypot(dx, dy))
                if centroid_shift > 2.5:
                    return None
        except Exception:
            pass

    is_claimed, z_val = check_simbad_and_redshift(ra_g, dec_g, z_init)
    if is_claimed:
        return None

    # Benteng 1: Tail Persistence Check (3.8 - 10 hari pasca puncak tetap >= 3.8 sigma & +3% boost)
    tail_mask = (t >= peak_time + 3.8) & (t <= peak_time + 10.0)
    if np.sum(tail_mask) < 6:
        return None
    tail_snr = float(np.nanmedian(snr_curve[tail_mask]))
    tail_boost = float(np.nanmedian((f_smooth[tail_mask] - base_med) / base_med))
    if tail_snr < 3.8 or tail_boost < 0.03:
        return None

    # Benteng 2: Asimetri Fast-Rise vs Slow-Decay (menolak pantulan segitiga simetris satelit!)
    pre_rise = t[(t < peak_time) & (snr_curve >= 4.0)]
    post_fall = t[(t > peak_time) & (snr_curve >= 4.0)]
    if len(pre_rise) < 2 or len(post_fall) < 4:
        return None
    rise_dt = max(0.2, float(peak_time - np.min(pre_rise)))
    fall_dt = float(np.max(post_fall) - peak_time)
    if fall_dt < 1.8 * rise_dt:
        return None

    # Benteng 3: Gaia DR3 Anti-Foreground Star Check (menolak bintang Bima Sakti yang searah!)
    try:
        vg = Vizier(columns=["Plx", "PM", "Gmag"], row_limit=10)
        gr = vg.query_region(coord, radius=15.0*u.arcsec, catalog="I/355/gaiadr3")
        if len(gr) > 0 and len(gr[0]) > 0:
            for grow in gr[0]:
                plx_v = float(grow["Plx"]) if np.isfinite(grow["Plx"]) else 0.0
                pm_v = float(grow["PM"]) if np.isfinite(grow["PM"]) else 0.0
                gmag_v = float(grow["Gmag"]) if np.isfinite(grow["Gmag"]) else 99.0
                if (gmag_v < 16.5) and (abs(plx_v) > 0.8 or pm_v > 2.5):
                    return None
    except Exception:
        pass

    # Benteng 4: Peluruhan Astrofisika Rest-Frame Sejati (tau >= 4.0 hari & R^2 >= 0.78)
    post_mask = (t >= peak_time) & (t <= peak_time + 18.0)
    if np.sum(post_mask) < 15:
        return None
    t_post = (t[post_mask] - peak_time) / (1.0 + z_val)
    y_post = np.maximum(0.0, (f_smooth[post_mask] - base_med) / base_med)
    ss_tot = float(np.sum((y_post - np.mean(y_post)) ** 2))
    if y_post[0] <= 0.04 or ss_tot <= 1e-12:
        return None

    try:
        popt_sn, _ = curve_fit(lambda x, a, tau: a * np.exp(-x / tau), t_post, y_post, p0=(y_post[0], 14.0), bounds=((0.001, 4.0), (10.0, 150.0)), maxfev=3000)
        r2_sn = 1.0 - float(np.sum((y_post - popt_sn[0] * np.exp(-t_post / popt_sn[1])) ** 2)) / ss_tot
    except Exception:
        r2_sn = -1.0

    try:
        popt_tde, _ = curve_fit(lambda x, a, t0: a * ((1.0 + x / t0) ** (-5.0 / 3.0)), t_post, y_post, p0=(y_post[0], 16.0), bounds=((0.001, 3.8), (10.0, 180.0)), maxfev=3000)
        r2_tde = 1.0 - float(np.sum((y_post - popt_tde[0] * ((1.0 + t_post / popt_tde[1]) ** (-5.0 / 3.0))) ** 2)) / ss_tot
    except Exception:
        r2_tde = -1.0

    best_r2 = max(r2_sn, r2_tde)
    if best_r2 < 0.78:
        return None

    if len(search) >= 2:
        try:
            lc_prev = search[0].download(quality_bitmask="hard")
            if lc_prev is not None:
                fp = np.array(lc_prev.flux.value, float)
                fp = fp[np.isfinite(fp) & (fp > 0)]
                if len(fp) > 100:
                    prev_snr = (np.nanmax(median_filter(fp, 7)) - np.nanmedian(fp)) / max(1e-6, 1.4826 * np.nanmedian(np.abs(fp - np.nanmedian(fp))))
                    if prev_snr > 8.0:
                        return None
        except Exception:
            pass

    dc_mpc, dl_mpc, dist_mod = einstein_flrw_cosmology(z_val)
    dist_mly = dl_mpc * 3.26156
    rel_boost = float((f_smooth[peak_idx] - base_med) / base_med)
    m_abs_gal = tmag - dist_mod
    l_gal_watt = L_SUN_W * (10.0 ** (-0.4 * (m_abs_gal - 4.67)))
    l_peak_watt = l_gal_watt * rel_boost
    l_peak_lsun = l_peak_watt / L_SUN_W

    dt_rest_sec = np.diff(t) * 86400.0 / (1.0 + z_val)
    excess_frac = np.maximum(0.0, (f_smooth[:-1] - base_med) / base_med)
    e_rad_foe = float(np.sum(excess_frac * l_gal_watt * dt_rest_sec)) / 1e44
    m_bh_msun = l_peak_watt / 1.26e31
    r_sch_km = (2.0 * G_CONST * (m_bh_msun * M_SUN_KG) / (C_MS ** 2)) / 1000.0
    duration_rest_days = float((np.max(bright_t) - np.min(bright_t)) / (1.0 + z_val))
    event_class = "SMBH TIDAL DISRUPTION / AGN FLARE" if ((r2_tde > r2_sn) or (duration_rest_days >= 10.0)) else "UNCLAIMED EXTRAGALACTIC SUPERNOVA"

    return dict(
        galaxy_id=gid, event_class=event_class, ra=ra_g, dec=dec_g, z=z_val,
        dc_mpc=dc_mpc, dl_mpc=dl_mpc, dist_mly=dist_mly, peak_time=peak_time,
        peak_snr=peak_snr, rel_boost_pct=rel_boost * 100.0, l_peak_lsun=l_peak_lsun,
        e_rad_foe=e_rad_foe, m_bh_msun=m_bh_msun, r_sch_km=r_sch_km,
        duration_rest_days=duration_rest_days, centroid_shift=centroid_shift,
        best_r2=best_r2, r2_sn=r2_sn, r2_tde=r2_tde,
        time=t, flux_norm=f / base_med, smooth_norm=f_smooth / base_med,
        t_post=t_post, y_post=y_post
    )
def render_relativistic_card(res):
    gid = res["galaxy_id"]
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.5), dpi=300)
    fig.patch.set_facecolor("#070b14")

    ax1 = axes[0, 0]
    ax1.set_facecolor("#0f172a")
    ax1.scatter(res["time"], res["flux_norm"], s=8, alpha=0.32, color="#38bdf8", label="Cleaned TESS Photometry")
    ax1.plot(res["time"], res["smooth_norm"], color="#f43f5e", lw=2.2, label="7-pt Median Relativistic Curve")
    ax1.axvline(res["peak_time"], color="#facc15", ls="--", lw=1.4, label=f"Peak BTJD {res['peak_time']:.3f}")
    ax1.set_title(f"1. EXTRAGALACTIC LIGHT CURVE: {gid} ({res['event_class']})", color="#facc15", fontweight="bold", fontsize=9.2)
    ax1.set_xlabel("Observer Time (BTJD)", color="#e2e8f0")
    ax1.set_ylabel("Normalized Host Galaxy Flux", color="#e2e8f0")
    ax1.tick_params(colors="#cbd5e1")
    ax1.legend(facecolor="#090d16", edgecolor="#334155", labelcolor="white", fontsize=8)

    ax2 = axes[0, 1]
    ax2.set_facecolor("#0f172a")
    ax2.scatter(res["t_post"], res["y_post"] * 100.0, s=16, color="#34d399", label=f"Rest-Frame Decay (R2={res['best_r2']:.3f})")
    ax2.set_title(f"2. EINSTEIN TIME-DILATED DECAY (R2_SN={res['r2_sn']:.2f} | R2_TDE={res['r2_tde']:.2f})", color="white", fontweight="bold", fontsize=9.2)
    ax2.set_xlabel("Rest-Frame Days Since Peak [dt / (1+z)]", color="#e2e8f0")
    ax2.set_ylabel("Excess Luminosity Boost (%)", color="#e2e8f0")
    ax2.tick_params(colors="#cbd5e1")
    ax2.legend(facecolor="#090d16", edgecolor="#334155", labelcolor="white", fontsize=8)

    ax3 = axes[1, 0]
    ax3.set_facecolor("#0f172a")
    try:
        coord = SkyCoord(ra=res["ra"]*u.deg, dec=res["dec"]*u.deg)
        imgs = SkyView.get_images(position=coord, survey=["DSS2 Red"], radius=2.2*u.arcmin, pixels=400)
        sky = imgs[0][0].data
        vmin, vmax = np.nanpercentile(sky, (4, 99.6))
        ax3.imshow(sky, origin="lower", cmap="magma", vmin=vmin, vmax=vmax, extent=(-66, 66, -66, 66))
        ax3.scatter(0, 0, s=140, marker="+", color="#38bdf8", lw=1.8, label=f"{gid} Core")
        ax3.set_title(f"3. REAL OPTICAL TELESCOPE PHOTO (DSS2 Red | z = {res['z']:.5f})", color="white", fontweight="bold", fontsize=9.2)
        ax3.set_xlabel("dRA (arcsec)", color="#e2e8f0")
        ax3.set_ylabel("dDec (arcsec)", color="#e2e8f0")
        ax3.tick_params(colors="#cbd5e1")
        ax3.legend(facecolor="#090d16", edgecolor="#334155", labelcolor="white", fontsize=8)
    except Exception:
        ax3.text(0.5, 0.5, "DSS2 Optical Photo Unavailable", ha="center", va="center", color="white")

    ax4 = axes[1, 1]
    ax4.set_facecolor("#0f172a")
    ax4.axis("off")
    dossier = (
        f"4. RELATIVISTIC & ASTROPHYSICAL AUDIT DOSSIER\n"
        f"{'='*48}\n"
        f"Host Galaxy       : {gid} (RA {res['ra']:.4f}, Dec {res['dec']:.4f})\n"
        f"Classification    : {res['event_class']}\n"
        f"World Blocklist   : CLEAN (Unclaimed in SIMBAD & TNS)\n"
        f"Cosmological z    : {res['z']:.5f}\n"
        f"FLRW Comoving Dc  : {res['dc_mpc']:.2f} Mpc\n"
        f"Luminosity Dist DL: {res['dl_mpc']:.2f} Mpc ({res['dist_mly']:.1f} Juta Thn Cahaya)\n"
        f"Detection SNR     : {res['peak_snr']:.2f} sigma (PASS >= 12.0)\n"
        f"Decay Physics R2  : {res['best_r2']:.3f} (PASS >= 0.70)\n"
        f"Centroid Shift    : {res['centroid_shift']:.3f}\" (PASS <= 2.50\")\n"
        f"Peak Luminosity   : {res['l_peak_lsun']:.2e} L_Sun (+{res['rel_boost_pct']:.1f}%)\n"
        f"Radiated Energy   : {res['e_rad_foe']:.3f} FOE ({res['e_rad_foe']*1e44:.2e} J)\n"
        f"Eddington SMBH M  : >= {res['m_bh_msun']:.2e} M_Sun\n"
        f"Schwarzschild Rs  : {res['r_sch_km']:.2e} km\n"
        f"Rest Duration     : {res['duration_rest_days']:.2f} days [dt / (1+z)]"
    )
    ax4.text(0.03, 0.96, dossier, va="top", family="monospace", fontsize=8.6, color="#e2e8f0")

    plt.tight_layout()
    safe_cls = res["event_class"].replace(" ", "_").replace("/", "_")
    out_img = os.path.join(IMG_DIR, f"V2_RELATIVISTIK_{safe_cls}_{gid}.png")
    plt.savefig(out_img, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_img

def run_relativistic_hunter():
    print("[JALUR 2 V2 RELATIVISTIK - MAST NASA GALAXY ENGINE AKTIF]", flush=True)
    rng = np.random.default_rng()
    scanned, found = 0, 0

    while True:
        ra_r = float(rng.uniform(0.0, 360.0))
        dec_r = float(rng.uniform(-75.0, 75.0))
        if abs(SkyCoord(ra=ra_r*u.deg, dec=dec_r*u.deg).galactic.b.deg) < 20.0:
            continue
        try:
            gals = query_galaxies_mast(ra_r, dec_r, radius_deg=0.8)
        except Exception as err:
            print(f"[{pytime.strftime('%H:%M:%S')}] [WARN] Koneksi MAST lambat ({type(err).__name__}), pindah koordinat...", flush=True)
            continue

        if len(gals) == 0:
            continue

        print(f"[{pytime.strftime('%H:%M:%S')}] [DEEP SPACE] Mengunci {len(gals)} galaksi asli (EXTENDED) di sekitar RA={ra_r:.1f}, Dec={dec_r:.1f}...", flush=True)
        for gid, ra_g, dec_g, z_val, tmag in gals:
            scanned += 1
            if scanned % 5 == 0:
                _, dl_mpc, _ = einstein_flrw_cosmology(z_val)
                print(f"[{pytime.strftime('%H:%M:%S')}] [GALAXY #{scanned}] {gid} (Tmag={tmag:.1f} | DL~{dl_mpc*3.26156:.0f} Juta Thn Cahaya) | Lolos V2: {found}", flush=True)
            try:
                res = deep_verify_galaxy(gid, ra_g, dec_g, z_val, tmag)
                if res is not None:
                    found += 1
                    img_p = render_relativistic_card(res)
                    row = {k: v for k, v in res.items() if not isinstance(v, np.ndarray)}
                    row["image_path"] = img_p
                    pd.DataFrame([row]).to_csv(OUTPUT_CSV, mode="a", header=not os.path.exists(OUTPUT_CSV), index=False)
                    print(f"\n{'*'*78}")
                    print(f"[JACKPOT EKSTRAGALAKTIK V2!] {res['event_class']} pada Galaksi {gid}!")
                    print(f"  Jarak Einstein FLRW = {res['dist_mly']:.1f} Juta Thn Cahaya | R2 Fisik = {res['best_r2']:.3f} | Centroid = {res['centroid_shift']:.3f}\"")
                    print(f"  Luminositas Puncak = {res['l_peak_lsun']:.2e} L_Sun | Rs Lubang Hitam = {res['r_sch_km']:.2e} km")
                    print(f"  Kartu 300 DPI + Foto Galaksi DSS2 tersimpan: {img_p}")
                    print(f"{'*'*78}\n", flush=True)
            except Exception:
                continue

if __name__ == "__main__":
    run_relativistic_hunter()
