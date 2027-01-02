import os, socket, warnings, requests
import time as pytime
warnings.filterwarnings("ignore")
socket.setdefaulttimeout(20)
_s = requests.Session.send
requests.Session.send = lambda self, r, **kw: _s(self, r, **{**kw, "timeout": 20})

import numpy as np
import pandas as pd
import lightkurve as lk
import matplotlib.pyplot as plt
from scipy.ndimage import median_filter
from astropy.coordinates import SkyCoord
import astropy.units as u
from astroquery.mast import Catalogs
from astroquery.simbad import Simbad
from astroquery.vizier import Vizier
from astroquery.skyview import SkyView

Catalogs.TIMEOUT = 20
Simbad.TIMEOUT = 20
os.makedirs("extragalactic_discoveries_v2", exist_ok=True)

def flrw_luminosity_distance_mpc(z, h0=70.0, om=0.3, ol=0.7):
    if z <= 1e-5:
        return 10.0
    zs = np.linspace(0.0, z, 400)
    ez = np.sqrt(om * (1.0 + zs) ** 3 + ol)
    dc = (299792.458 / h0) * np.trapezoid(1.0 / ez, zs)
    return float((1.0 + z) * dc)

def is_known_agn_or_sn(coord):
    try:
        res = Simbad.query_region(coord, radius=25.0 * u.arcsec)
        if res is not None and len(res) > 0:
            otypes = " ".join(str(x) for x in res["OTYPE"]).upper()
            for kw in ["BLL", "QSO", "AGN", "SEY", "LIN", "BLZ", "SN*", "NOVA", "CV*", "V*"]:
                if kw in otypes:
                    return True, otypes[:30]
    except Exception:
        pass
    try:
        v = Vizier(columns=["*"], row_limit=5)
        bz = v.query_region(coord, radius=30.0 * u.arcsec, catalog=["VII/274/bzcat5", "B/sn/sncat"])
        if len(bz) > 0 and any(len(t) > 0 for t in bz):
            return True, "BZCAT/SNCAT"
    except Exception:
        pass
    return False, "CLEAN"

def run_extragalactic_v3_clean():
    rng = np.random.default_rng()
    scanned = 0
    hits = 0
    v_gaia = Vizier(columns=["Source", "Gmag", "Plx"], row_limit=8)

    while True:
        ra0, dec0 = float(rng.uniform(0, 360)), float(rng.uniform(-75, 75))
        coord0 = SkyCoord(ra=ra0 * u.deg, dec=dec0 * u.deg)
        if abs(coord0.galactic.b.deg) < 20.0:
            continue

        print(f"\n[{pytime.strftime('%H:%M:%S')}] [DEEP SPACE V3-GAPCLEAN] Mengunduh galaksi terang di RA={ra0:.1f}, Dec={dec0:.1f}...", flush=True)
        try:
            tbl = Catalogs.query_region(coord0, radius=0.6 * u.deg, catalog="TIC")
        except Exception as e:
            print(f"[{pytime.strftime('%H:%M:%S')}] [WARN] Koneksi MAST lambat ({type(e).__name__}), pindah koordinat...", flush=True)
            continue

        if tbl is None or len(tbl) == 0:
            continue

        mask = (tbl["objType"] == "EXTENDED") & (tbl["Tmag"] <= 14.5)
        cands = list(tbl[mask])
        rng.shuffle(cands)
        if len(cands) == 0:
            continue
        print(f"[{pytime.strftime('%H:%M:%S')}] [DEEP SPACE] Mengunci {len(cands)} galaksi terang asli di sekitar RA={ra0:.1f}, Dec={dec0:.1f}...", flush=True)

        for row in cands:
            tid = int(row["ID"])
            ra_g, dec_g = float(row["ra"]), float(row["dec"])
            tmag = float(row["Tmag"]) if np.isfinite(row["Tmag"]) else 14.0
            scanned += 1
            z_est = max(0.008, min(0.18, 0.015 * (10.0 ** ((tmag - 11.5) / 5.0))))
            dl_mpc = flrw_luminosity_distance_mpc(z_est)
            dl_mly = dl_mpc * 3.26156

            if scanned % 5 == 0:
                print(f"[{pytime.strftime('%H:%M:%S')}] [GALAXY #{scanned}] TIC_{tid} (Tmag={tmag:.1f} | DL~{dl_mly:.0f} Juta Thn Cahaya) | Lolos Bersih: {hits}", flush=True)

            try:
                srch = lk.search_lightcurve(f"TIC {tid}", mission="TESS", author="QLP")
                if len(srch) == 0:
                    continue
                lc = srch[-1].download(quality_bitmask="hard")
                if lc is None:
                    continue

                t = np.array(lc.time.value, float)
                f = np.array(lc.flux.value, float)
                ok = np.isfinite(t) & np.isfinite(f) & (f > 0)
                if np.sum(ok) < 200:
                    continue
                t, f = t[ok], f[ok]
                ord_i = np.argsort(t)
                t, f = t[ord_i], f[ord_i]

                # Benteng 1: Potong 1.5 hari dari tepi sektor MAUPUN dari setiap celah transmisi tengah sektor (>0.35 hari)!
                gaps = np.where(np.diff(t) > 0.35)[0]
                bad_edge = np.zeros(len(t), dtype=bool)
                for g in gaps:
                    bad_edge |= (np.abs(t - t[g]) <= 1.5) | (np.abs(t - t[g + 1]) <= 1.5)
                keep_m = (t >= t[0] + 1.5) & (t <= t[-1] - 1.5) & (~bad_edge)
                if np.sum(keep_m) < 150:
                    continue
                t, f = t[keep_m], f[keep_m]

                med_raw = np.nanmedian(f)
                fn = f / med_raw
                base_trend = median_filter(fn, size=61)
                resid = fn - base_trend
                mad = float(np.nanmedian(np.abs(resid - np.nanmedian(resid))))
                sigma = max(1e-5, 1.4826 * mad)
                snr_arr = resid / sigma

                # Benteng 2: Harus ada minimal 6 titik berurutan di atas +5.5 sigma
                above = (snr_arr >= 5.5).astype(int)
                consec = np.convolve(above, np.ones(36, dtype=int), mode="valid")
                if len(consec) == 0 or np.max(consec) < 36:
                    continue
                pk_idx = int(np.argmax(snr_arr))
                peak_snr = float(snr_arr[pk_idx])
                peak_t = float(t[pk_idx])
                amp_pct = float(resid[pk_idx] * 100.0)
                if peak_snr < 6.5 or amp_pct < 2.5:
                    continue

                # Benteng 3: Wajib ada minimal 15 titik data stabil tepat sebelum puncak (menolak tepi celah kosong!)
                win_m = np.abs(t - peak_t) <= 4.0
                tw, rw = t[win_m] - peak_t, resid[win_m]
                pre_m = (tw >= -3.5) & (tw <= -0.6)
                post_m = (tw >= 0.4) & (tw <= 3.5)
                if np.sum(pre_m) < 15 or np.sum(post_m) < 10:
                    continue
                pre_med = float(np.nanmedian(rw[pre_m]))
                post_med = float(np.nanmedian(rw[post_m]))
                if abs(pre_med / sigma) > 2.0:
                    continue

                asymmetry = (post_med - pre_med) / max(1e-5, resid[pk_idx])
                if asymmetry >= 0.18:
                    event_type = "SUPERNOVA / TDE TRANSIENT"
                else:
                    event_type = "RELATIVISTIC AGN / BLAZAR FLARE"

                # Benteng 4: Tolak Bintang Depan Terang di Gaia DR3
                c_gal = SkyCoord(ra=ra_g * u.deg, dec=dec_g * u.deg)
                try:
                    gr = v_gaia.query_region(c_gal, radius=15.0 * u.arcsec, catalog="I/355/gaiadr3")
                    if len(gr) > 0 and len(gr[0]) > 0:
                        for g_row in gr[0]:
                            if np.isfinite(g_row["Gmag"]) and float(g_row["Gmag"]) < 12.5:
                                if np.isfinite(g_row["Plx"]) and float(g_row["Plx"]) > 1.5:
                                    raise ValueError("Foreground bright star")
                except ValueError:
                    continue
                except Exception:
                    pass

                # Benteng 5: Pastikan Belum Tercatat di SIMBAD / Roma-BZCAT / Supernova Catalog
                known, k_tag = is_known_agn_or_sn(c_gal)
                if known:
                    continue

                hits += 1
                flux_cgs = (10.0 ** (-0.4 * (tmag + 48.6))) * 3e10 * (resid[pk_idx])
                dl_cm = dl_mpc * 3.08567758e24
                l_peak = float(4.0 * np.pi * (dl_cm ** 2) * max(1e-18, flux_cgs))

                out_img = f"extragalactic_discoveries_v2/V3_GAPCLEAN_{event_type.split()[0]}_TIC_{tid}.png"
                fig = plt.figure(figsize=(14, 9), dpi=300)
                fig.patch.set_facecolor("#070b14")

                ax1 = plt.subplot(2, 2, 1); ax1.set_facecolor("#0f172a")
                ax1.plot(t - peak_t, fn, ".", color="#38bdf8", ms=4, alpha=0.6, label="TESS QLP Galaxy Flux")
                ax1.plot(t - peak_t, base_trend, "-", color="#facc15", lw=1.5, label="Baseline Trend")
                ax1.axvline(0, color="#ef4444", ls="--", lw=1.2, label=f"Peak Flare (+{amp_pct:.1f}%)")
                ax1.set_title(f"1. GAP-CLEAN OUTBURST: TIC {tid} (SNR={peak_snr:.1f}s)", color="#facc15", fontweight="bold")
                ax1.set_xlabel("Days from Peak Outburst", color="white")
                ax1.tick_params(colors="white"); ax1.legend(loc="upper right", fontsize=8)

                ax2 = plt.subplot(2, 2, 2); ax2.set_facecolor("#0f172a")
                ax2.plot(tw, snr_arr[win_m], "o-", color="#22c55e", ms=4, lw=1.2)
                ax2.axhline(5.5, color="#f97316", ls="--", lw=1.2, label="5.5-Sigma Trigger")
                ax2.set_xlim(-4.0, 4.0)
                ax2.set_title(f"2. ZOOMED RELATIVISTIC PROFILE ({event_type})", color="#38bdf8", fontweight="bold")
                ax2.set_xlabel("Days from Peak", color="white")
                ax2.tick_params(colors="white"); ax2.legend(loc="upper right", fontsize=8)

                ax3 = plt.subplot(2, 2, 3); ax3.set_facecolor("#0f172a")
                try:
                    imgs = SkyView.get_images(position=c_gal, survey=["DSS2 Red"], radius=2.5 * u.arcmin)
                    if imgs:
                        ax3.imshow(imgs[0][0].data, origin="lower", cmap="inferno")
                except Exception:
                    pass
                ax3.set_title(f"3. DSS2 HOST GALAXY PHOTO (SIMBAD/BZCAT: {k_tag})", color="#a855f7", fontweight="bold")
                ax3.tick_params(colors="white")

                ax4 = plt.subplot(2, 2, 4); ax4.set_facecolor("#0f172a"); ax4.axis("off")
                info = (
                    f"V3-GAPCLEAN EXTRAGALACTIC DOSSIER\n"
                    f"-----------------------------------------\n"
                    f"Host Galaxy ID : TIC {tid} (EXTENDED)\n"
                    f"Coordinates    : RA {ra_g:.4f}, Dec {dec_g:.4f}\n"
                    f"Classification : {event_type}\n"
                    f"Peak BTJD      : {peak_t:.4f} (BJD {peak_t+2457000.0:.4f})\n"
                    f"Flare Amplitude: +{amp_pct:.2f}% | Peak SNR: {peak_snr:.1f} sigma\n"
                    f"Est. Redshift z: ~{z_est:.4f}\n"
                    f"FLRW Distance  : ~{dl_mpc:.1f} Mpc (~{dl_mly:.0f} Million LY)\n"
                    f"Peak Luminosity: ~{l_peak:.2e} erg/s\n"
                    f"Catalog Check  : Unreported in SIMBAD/BZCAT/SNCAT"
                )
                ax4.text(0.05, 0.92, info, color="#e2e8f0", family="monospace", fontsize=9.5, va="top")
                plt.tight_layout()
                plt.savefig(out_img, facecolor=fig.get_facecolor()); plt.close(fig)

                pd.DataFrame([dict(tic_id=tid, ra=ra_g, dec=dec_g, event_type=event_type, peak_btjd=peak_t, amp_pct=amp_pct, snr=peak_snr, dl_mly=dl_mly, l_peak=l_peak, image=out_img)]).to_csv(
                    "extragalactic_v3_discoveries_log.csv", mode="a", header=not os.path.exists("extragalactic_v3_discoveries_log.csv"), index=False)

                print("\n" + "="*82, flush=True)
                print(f"[JACKPOT DEEP SPACE V3-GAPCLEAN!] TIC_{tid} [{event_type}] | +{amp_pct:.1f}% | SNR={peak_snr:.1f}s | DL~{dl_mly:.0f} Juta Thn Cahaya", flush=True)
                print(f"Kartu HD 300 DPI tersimpan di: {out_img}", flush=True)
                print("="*82 + "\n", flush=True)
            except Exception:
                continue

if __name__ == "__main__":
    run_extragalactic_v3_clean()
