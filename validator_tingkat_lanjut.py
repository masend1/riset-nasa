import os
import socket
import warnings
warnings.filterwarnings("ignore")
socket.setdefaulttimeout(20)

import numpy as np
import pandas as pd
import lightkurve as lk
from scipy.optimize import curve_fit
from scipy.ndimage import median_filter
from astroquery.simbad import Simbad
from astroquery.ipac.ned import Ned
from astroquery.vizier import Vizier
from astropy.coordinates import SkyCoord
import astropy.units as u

def compute_bic(n_pts, rss, k_params):
    rss_safe = max(float(rss), 1e-15)
    return float(n_pts * np.log(rss_safe / n_pts) + k_params * np.log(n_pts))

def audit_exoplanets():
    csv_p = "v12_verified_planets_log.csv"
    if not os.path.exists(csv_p):
        print("[JALUR 1 - EKSOPLANET] Belum ada tangkapan V12 di log (masih berburu).")
        return
    df = pd.read_csv(csv_p)
    if len(df) == 0:
        print("[JALUR 1 - EKSOPLANET] Log V12 masih kosong.")
        return

    print(f"\n{'='*86}")
    print(f"MATHEMATICAL & ASTROPHYSICAL DEEP VALIDATOR LEVEL-3: EKSOPLANET ({len(df)} KANDIDAT)")
    print(f"{'='*86}")
    for idx, r in df.iterrows():
        tid = int(r["tic_id"])
        ra0, dec0 = float(r["ra"]), float(r["dec"])
        p_val = float(r["period"])
        t0_val = float(r.get("t0", 0.0))
        dur_hr = float(r.get("dur_hr", 2.5))
        rp_val = float(r.get("rp_re", r.get("radius_re", r.get("Rp", 0.0))))
        coord = SkyCoord(ra=ra0*u.deg, dec=dec0*u.deg)

        print(f"\n[KANDIDAT #{idx+1}] TIC {tid}.01 | P={p_val:.5f} d | Rp={rp_val:.2f} R_Earth | SDE={float(r['sde']):.2f}")

        # 1. Uji Alias Harmonik Orbit Satelit TESS (13.7 hari)
        alias_flag = any(abs(p_val - k * 13.7) < 0.25 or abs(p_val - 13.7 / k) < 0.15 for k in (1, 2, 3))
        print(f"  -> [1] Alias Orbit TESS (13.7d)     : {'TOLAK: Dekat siklus orbit satelit!' if alias_flag else 'LOLOS (Bebas harmonik satelit)'}")

        # 2. Audit Gaia DR3 RUWE (Bintang Ganda Astrometrik Tersembunyi)
        try:
            vg = Vizier(columns=["Source", "RUWE", "Plx", "Gmag"], row_limit=5)
            gr = vg.query_region(coord, radius=5.0*u.arcsec, catalog="I/355/gaiadr3")
            if len(gr) > 0 and len(gr[0]) > 0:
                ruwe = float(gr[0][0]["RUWE"]) if np.isfinite(gr[0][0]["RUWE"]) else 1.0
                print(f"  -> [2] Gaia DR3 Astrometric RUWE    : {ruwe:.3f} {'(LOLOS: Bintang Tunggal Murni <= 1.40)' if ruwe <= 1.40 else '(TOLAK: Bintang Ganda Tersembunyi > 1.40!)'}")
            else:
                print("  -> [2] Gaia DR3 Astrometric RUWE    : Tidak tersedia di radius 5\"")
        except Exception as e:
            print(f"  -> [2] Gaia DR3 Astrometric RUWE    : Lewat ({type(e).__name__})")

        # 3. Matematika Bayesian (Delta BIC) & Geometri U-Shape vs V-Shape dari Kurva Cahaya Asli
        try:
            srch = lk.search_lightcurve(f"TIC {tid}", mission="TESS", author="SPOC", exptime=120)
            if len(srch) > 0 and t0_val > 0:
                lc = srch[-1].download(quality_bitmask="hard")
                t = np.array(lc.time.value, float)
                f = np.array(lc.flux.value, float)
                e = np.array(lc.flux_err.value, float)
                ok = np.isfinite(t) & np.isfinite(f) & np.isfinite(e) & (f > 0)
                t, f, e = t[ok], f[ok], e[ok]
                tr = median_filter(f / np.nanmedian(f), size=151)
                fn = (f / np.nanmedian(f)) / tr
                en = (e / np.nanmedian(f)) / tr

                ph_hr = (((t - t0_val + 0.5 * p_val) % p_val) - 0.5 * p_val) * 24.0
                win = np.abs(ph_hr) <= max(5.0, dur_hr * 2.5)
                xw, yw, ew = ph_hr[win], fn[win], en[win]

                # Null Model (garis datar = 1.0) vs Box Transit Model
                rss_null = float(np.sum(((yw - 1.0) / ew) ** 2))
                in_box = np.abs(xw) <= (0.5 * dur_hr)
                depth_fit = max(0.0, 1.0 - float(np.nanmedian(yw[in_box]))) if np.sum(in_box) > 3 else 0.0
                ymod = np.where(in_box, 1.0 - depth_fit, 1.0)
                rss_box = float(np.sum(((yw - ymod) / ew) ** 2))
                delta_bic = compute_bic(len(yw), rss_null, 1) - compute_bic(len(yw), rss_box, 4)

                # Rasio U-Shape vs V-Shape (kedalaman inti 25% durasi vs pinggir 45% durasi)
                core_m = np.abs(xw) <= (0.20 * dur_hr)
                wing_m = (np.abs(xw) > (0.30 * dur_hr)) & (np.abs(xw) <= (0.48 * dur_hr))
                if np.sum(core_m) >= 3 and np.sum(wing_m) >= 3 and depth_fit > 0:
                    d_core = 1.0 - float(np.nanmedian(yw[core_m]))
                    d_wing = 1.0 - float(np.nanmedian(yw[wing_m]))
                    flat_ratio = d_wing / max(1e-6, d_core)
                    shape_txt = f"U-SHAPE PLANET (Flatness={flat_ratio:.2f})" if flat_ratio >= 0.55 else f"V-SHAPE GRAZING EB (Flatness={flat_ratio:.2f})"
                else:
                    shape_txt = "Titik dalam lembah belum cukup"

                print(f"  -> [3] Bukti Statistik Delta-BIC    : {delta_bic:.1f} {'(SANGAT KUAT >= 25.0)' if delta_bic >= 25.0 else '(LEMAH < 25.0)'}")
                print(f"  -> [4] Geometri Lembah Transit      : {shape_txt}")
        except Exception as e:
            print(f"  -> [3-4] Analisis Matematika Kurva  : Lewat ({type(e).__name__})")

        # 4. Audit SIMBAD
        try:
            s_res = Simbad.query_region(coord, radius=15.0*u.arcsec)
            if s_res is not None and len(s_res) > 0:
                print(f"  -> [5] SIMBAD Cross-Match           : Tercatat sebagai {s_res[0]['MAIN_ID']}")
            else:
                print("  -> [5] SIMBAD Cross-Match           : BERSIH (Belum tercatat)")
        except Exception:
            print("  -> [5] SIMBAD Cross-Match           : Timeout")

def audit_extragalactic():
    csv_e = "extragalactic_v2_relativistik_log.csv"
    if not os.path.exists(csv_e):
        print("\n[JALUR 2 - EKSTRAGALAKTIK] Belum ada tangkapan baru di log (masih berburu).")
        return
    df = pd.read_csv(csv_e)
    if len(df) == 0:
        print("\n[JALUR 2 - EKSTRAGALAKTIK] Log masih kosong.")
        return

    print(f"\n{'='*86}")
    print(f"MATHEMATICAL & RELATIVISTIC DEEP VALIDATOR LEVEL-3: EKSTRAGALAKTIK ({len(df)} KANDIDAT)")
    print(f"{'='*86}")
    v_chk = Vizier(row_limit=5)
    for idx, r in df.iterrows():
        gid = str(r["galaxy_id"])
        ra0, dec0 = float(r["ra"]), float(r["dec"])
        coord = SkyCoord(ra=ra0*u.deg, dec=dec0*u.deg)
        print(f"\n[KANDIDAT #{idx+1}] {gid} | Kelas: {r['event_class']} | DL={float(r['dist_mly']):.1f} Mly | R2={float(r['best_r2']):.3f}")

        # 1. Audit NASA/IPAC NED
        try:
            ned_r = Ned.query_region(coord, radius=15.0*u.arcsec)
            if ned_r is not None and len(ned_r) > 0:
                print(f"  -> [1] NASA/IPAC NED Host Galaxy    : {ned_r[0]['Object Name']} (Tipe={ned_r[0]['Type']}, z={ned_r[0]['Redshift']})")
            else:
                print("  -> [1] NASA/IPAC NED Host Galaxy    : Tidak ada entri NED dalam 15\"")
        except Exception as e:
            print(f"  -> [1] NASA/IPAC NED Host Galaxy    : {type(e).__name__}")

        # 2. Audit Katalog Supernova, Quasar/AGN, & Variabel Dunia
        for label, cid in [("IAU/TNS Supernova", "B/sn/sncat"), ("Milliquas AGN/QSO", "VII/294/catalog"), ("AAVSO Variable", "B/vsx/vsx")]:
            try:
                vr = v_chk.query_region(coord, radius=15.0*u.arcsec, catalog=cid)
                cnt = len(vr[0]) if len(vr) > 0 else 0
                print(f"  -> [2] {label:<22} : {cnt} kecocokan {'(BERSIH - UNCLAIMED!)' if cnt == 0 else '(TOLAK: SUDAH TERCATAT!)'}")
            except Exception:
                print(f"  -> [2] {label:<22} : Timeout")

if __name__ == "__main__":
    print("[MATHEMATICAL VALIDATOR LEVEL-3 AKTIF] Menjalankan audit Bayesian, Geometri, & Katalog...")
    audit_exoplanets()
    audit_extragalactic()
    print(f"\n{'='*86}\nAUDIT MATEMATIKA TINGKAT LANJUT SELESAI.\n{'='*86}")
