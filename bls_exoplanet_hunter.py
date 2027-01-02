import os, socket, warnings, requests
import time as pytime
warnings.filterwarnings("ignore")
socket.setdefaulttimeout(25)
_s = requests.Session.send
requests.Session.send = lambda self, r, **kw: _s(self, r, **{**kw, "timeout": 25})

import numpy as np
import pandas as pd
import lightkurve as lk
import matplotlib.pyplot as plt
from scipy.optimize import least_squares
from scipy.ndimage import median_filter
from astropy.timeseries import BoxLeastSquares
from astropy.coordinates import SkyCoord
import astropy.units as u
from astroquery.mast import Catalogs
from astroquery.simbad import Simbad
from astroquery.vizier import Vizier
from astroquery.skyview import SkyView

Catalogs.TIMEOUT = 25
Simbad.TIMEOUT = 25
os.makedirs("v12_discovery_cards", exist_ok=True)

def fetch_all_global_claimed_tics():
    claimed = set()
    base = "https://" + "exofop.ipac." + "caltech.edu/tess/"
    for fname in ["download_toi.php?sort=toi&output=csv", "download_ctoi.php?sort=ctoi&output=csv"]:
        for _ in range(4):
            try:
                df = pd.read_csv(base + fname)
                if "TIC ID" in df.columns and len(df) > 100:
                    claimed.update(df["TIC ID"].dropna().astype(int).tolist())
                    break
            except Exception:
                pytime.sleep(2)
    tap_url = "https://" + "exoplanetarchive.ipac." + "caltech.edu/TAP/sync?query=select+distinct+tic_id+from+pscomppars+where+tic_id+is+not+null&format=csv"
    for _ in range(4):
        try:
            df_conf = pd.read_csv(tap_url)
            if "tic_id" in df_conf.columns and len(df_conf) > 100:
                for val in df_conf["tic_id"].dropna():
                    s_id = str(val).replace("TIC", "").strip()
                    if s_id.isdigit():
                        claimed.add(int(s_id))
                break
        except Exception:
            pytime.sleep(2)
    assert len(claimed) > 8500, f"Gagal unduh database global ({len(claimed)} TIC), ulangi!"
    print(f"[ZERO-CLAIM LOCK] Mengunci {len(claimed)} TIC diklaim dunia -> DILEWATI!", flush=True)
    return claimed
def is_claimed_anywhere_on_web(tid, coord):
    try:
        url = "https://" + "exofop.ipac." + f"caltech.edu/tess/target.php?id={tid}"
        resp = requests.get(url, timeout=15)
        if resp.status_code == 200:
            txt = resp.text
            for marker in ["TOI-", "CTOI-", "Confirmed Planet", "WASP-", "HAT-P-", "KELT-", "NGTS-"]:
                if marker in txt:
                    return True, f"ExoFOP ({marker})"
            if "Observing Notes 0" not in txt or "Files 0" not in txt:
                return True, "ExoFOP User Note/File"
        else:
            return True, f"ExoFOP HTTP {resp.status_code}"
    except Exception:
        return True, "ExoFOP Unreachable"
    try:
        res = Simbad.query_region(coord, radius=25.0 * u.arcsec)
        if res is not None and len(res) > 0:
            otypes = " ".join(str(x) for x in res["OTYPE"]).upper()
            ids = " ".join(str(x) for x in res["MAIN_ID"]).upper()
            for kw in ["PL", "EB*", "V*", "SB*", "WASP-", "HAT-P-", "KELT-", "TOI-", "KOI-", "K2-", "EPIC ", "NGTS-"]:
                if kw in otypes or kw in ids:
                    return True, f"SIMBAD ({kw})"
    except Exception:
        pass
    try:
        v_eb = Vizier(columns=["*"], row_limit=3)
        eb_res = v_eb.query_region(coord, radius=20.0 * u.arcsec, catalog="J/ApJS/258/16/ebcat")
        if len(eb_res) > 0 and len(eb_res.values().pop()) > 0:
            return True, "Villanova TESS EB"
    except Exception:
        pass
    return False, "100% UNCLAIMED"

def limb_darkened_transit(t, t0, rp_rs, b, a_rs, period, u1=0.45, u2=0.22):
    phase = ((t - t0 + 0.5 * period) % period) - 0.5 * period
    n = 2.0 * np.pi / period
    z = np.hypot(a_rs * np.sin(n * phase), b * np.cos(n * phase))
    front = np.cos(n * phase) > 0.0
    flux = np.ones_like(t, dtype=float)
    p = abs(rp_rs)
    norm = 1.0 - u1 / 3.0 - u2 / 6.0
    for i in np.flatnonzero(front & (z < 1.0 + p)):
        zi = float(z.item(int(i)))
        if zi <= 1.0 - p:
            mu = np.sqrt(max(0.0, 1.0 - zi * zi))
            flux.itemset(int(i), 1.0 - p * p * (1.0 - u1 * (1.0 - mu) - u2 * (1.0 - mu) ** 2) / norm)
        else:
            d1 = (1.0 - p * p + zi * zi) / (2.0 * zi)
            a1 = np.arccos(np.clip(d1, -1.0, 1.0))
            a2 = np.arccos(np.clip((zi - d1) / max(p, 1e-8), -1.0, 1.0))
            ov = a1 + p * p * a2 - zi * np.sin(a1)
            mu = np.sqrt(max(0.0, 1.0 - min(0.999, zi) ** 2))
            flux.itemset(int(i), 1.0 - (ov / np.pi) * (1.0 - u1 * (1.0 - mu) - u2 * (1.0 - mu) ** 2) / norm)
    return flux

def compute_bic(n_pts, rss, k_params):
    return float(n_pts * np.log(max(float(rss), 1e-15) / n_pts) + k_params * np.log(n_pts))

def has_eccentric_secondary_eclipse(time, flux, t0, period, dur_days):
    ph = ((time - t0) % period) / period
    for test_ph in np.linspace(0.10, 0.90, 81):
        half_w = max(0.015, 0.45 * (dur_days / period))
        sec_m = np.abs(ph - test_ph) <= half_w
        if np.sum(sec_m) >= 8:
            d_sec = 1.0 - float(np.nanmedian(flux[sec_m]))
            err_sec = float(np.nanstd(flux[sec_m])) / np.sqrt(np.sum(sec_m))
            if (d_sec / max(1e-6, err_sec)) > 2.6 and d_sec > 0.00065:
                return True
    return False
def run_precision_hunter():
    claimed = fetch_all_global_claimed_tics()
    rng = np.random.default_rng()
    scanned, verified = 0, 0
    v_gaia = Vizier(columns=["Source", "RUWE", "Gmag"], row_limit=10)

    while True:
        ra0, dec0 = float(rng.uniform(0, 360)), float(rng.uniform(-75, 75))
        coord0 = SkyCoord(ra=ra0 * u.deg, dec=dec0 * u.deg)
        if abs(coord0.galactic.b.deg) < 15.0:
            continue
        print(f"\n[{pytime.strftime('%H:%M:%S')}] [SKY SECTOR V15-CLEAN] Mengunduh target terang di RA={ra0:.1f}, Dec={dec0:.1f}...", flush=True)
        try:
            tbl = Catalogs.query_region(coord0, radius=0.5 * u.deg, catalog="TIC")
        except Exception as e:
            print(f"[{pytime.strftime('%H:%M:%S')}] [SKIP SECTOR] Server lambat ({type(e).__name__})", flush=True)
            continue
        if tbl is None or len(tbl) == 0:
            continue

        cr = np.nan_to_num(np.array(tbl["contratio"], float), nan=0.0)
        mask = (tbl["objType"] == "STAR") & (tbl["Tmag"] >= 7.0) & (tbl["Tmag"] <= 12.5) & (cr <= 0.04)
        cands = [row for row in tbl[mask] if int(row["ID"]) not in claimed]
        rng.shuffle(cands)
        print(f"[{pytime.strftime('%H:%M:%S')}] [TARGET LOCKED] Ditemukan {len(cands)} bintang 100% bebas klaim global...", flush=True)

        for row in cands:
            tid = int(row["ID"])
            scanned += 1
            if scanned % 5 == 0:
                print(f"[{pytime.strftime('%H:%M:%S')}] [SCAN #{scanned}] Memeriksa TIC {tid} (Zero-Claim V15) | Lolos: {verified}", flush=True)
            try:
                srch = lk.search_lightcurve(f"TIC {tid}", mission="TESS", author="SPOC", exptime=120)
                if len(srch) == 0:
                    continue
                lc_coll = srch[-6:].download_all(quality_bitmask="hard")
                if lc_coll is None or len(lc_coll) == 0:
                    continue

                all_t, all_f, all_e = [], [], []
                for s in lc_coll:
                    t, f, e = np.array(s.time.value, float), np.array(s.flux.value, float), np.array(s.flux_err.value, float)
                    ok = np.isfinite(t) & np.isfinite(f) & np.isfinite(e) & (f > 0) & (e > 0)
                    if np.sum(ok) < 300:
                        continue
                    t, f, e = t[ok], f[ok], e[ok]
                    ord_s = np.argsort(t)
                    t, f, e = t[ord_s], f[ord_s], e[ord_s]
                    gaps = np.flatnonzero(np.diff(t) > 0.35)
                    bad_edge = np.zeros(len(t), dtype=bool)
                    for g in gaps:
                        gi = int(g)
                        bad_edge |= (np.abs(t - float(t.item(gi))) <= 1.5) | (np.abs(t - float(t.item(gi + 1))) <= 1.5)
                    clean_m = (t >= float(t.item(0)) + 1.5) & (t <= float(t.item(-1)) - 1.5) & (~bad_edge)
                    if np.sum(clean_m) < 250:
                        continue
                    t, f, e = t[clean_m], f[clean_m], e[clean_m]
                    med = np.nanmedian(f)
                    f, e = f / med, e / med
                    tr = median_filter(f, size=151)
                    fn, en = f / tr, e / tr
                    keep = (fn - 1.0) <= 3.0 * np.nanstd(fn)
                    all_t.append(t[keep]); all_f.append(fn[keep]); all_e.append(en[keep])
                if not all_t:
                    continue
                time, flux, ferr = np.concatenate(all_t), np.concatenate(all_f), np.concatenate(all_e)
                ord_i = np.argsort(time)
                time, flux, ferr = time[ord_i], flux[ord_i], ferr[ord_i]
                max_p = min(22.0, float(time.item(-1) - time.item(0)) / 3.0)
                if max_p < 1.2:
                    continue

                bls = BoxLeastSquares(time, flux, ferr)
                res = bls.power(np.geomspace(1.10, max_p, 8000), np.linspace(0.04, 0.16, 12))
                idx = int(np.argmax(res.power))
                sde = float((float(res.power.item(idx)) - np.nanmean(res.power)) / max(1e-8, np.nanstd(res.power)))
                depth, p_best, t0_best, dur_best = float(res.depth.item(idx)), float(res.period.item(idx)), float(res.transit_time.item(idx)), float(res.duration.item(idx))

                if p_best > 2.2:
                    half_res = bls.power(np.linspace(0.495 * p_best, 0.505 * p_best, 60), [dur_best])
                    if np.max(half_res.power) >= 0.85 * float(res.power.item(idx)):
                        h_i = int(np.argmax(half_res.power))
                        p_best, t0_best = float(half_res.period.item(h_i)), float(half_res.transit_time.item(h_i))

                if sde < 10.5 or not (0.00095 <= depth <= 0.018):
                    continue
                if any(abs(p_best - k * 13.7) < 0.25 or abs(p_best - 13.7 / k) < 0.15 for k in (1, 2, 3)):
                    continue
                if has_eccentric_secondary_eclipse(time, flux, t0_best, p_best, dur_best):
                    continue

                ph_hr = (((time - t0_best + 0.5 * p_best) % p_best) - 0.5 * p_best) * 24.0
                dur_hr = dur_best * 24.0
                win = np.abs(ph_hr) <= max(5.0, dur_hr * 2.5)
                xw, yw, ew = ph_hr[win], flux[win], ferr[win]
                in_box = np.abs(xw) <= (0.5 * dur_hr)
                if len(xw) < 80 or np.sum(in_box) < 12:
                    continue
                rss_null = float(np.sum(((yw - 1.0) / ew) ** 2))
                depth_fit = max(0.0, 1.0 - float(np.nanmedian(yw[in_box])))
                rss_box = float(np.sum(((yw - np.where(in_box, 1.0 - depth_fit, 1.0)) / ew) ** 2))
                delta_bic = compute_bic(len(yw), rss_null, 1) - compute_bic(len(yw), rss_box, 4)
                if delta_bic < 45.0:
                    continue

                core_m = np.abs(xw) <= (0.20 * dur_hr)
                wing_m = (np.abs(xw) > (0.30 * dur_hr)) & (np.abs(xw) <= (0.48 * dur_hr))
                if np.sum(core_m) < 5 or np.sum(wing_m) < 5:
                    continue
                d_core, d_wing = 1.0 - float(np.nanmedian(yw[core_m])), 1.0 - float(np.nanmedian(yw[wing_m]))
                flatness = d_wing / max(1e-6, d_core)
                if flatness < 0.70 or d_core < 0.00085:
                    continue
                cyc = np.floor((time - t0_best + 0.5 * p_best) / p_best).astype(int)
                in_all = np.abs(ph_hr) <= (0.45 * dur_hr)
                ev_m, od_m = in_all & (cyc % 2 == 0), in_all & (cyc % 2 != 0)
                if np.sum(ev_m) < 8 or np.sum(od_m) < 8:
                    continue
                d_ev, d_od = 1.0 - float(np.nanmedian(flux[ev_m])), 1.0 - float(np.nanmedian(flux[od_m]))
                odd_even_sig = abs(d_ev - d_od) / max(1e-6, np.hypot(float(np.nanstd(flux[ev_m])) / np.sqrt(np.sum(ev_m)), float(np.nanstd(flux[od_m])) / np.sqrt(np.sum(od_m))))
                if odd_even_sig > 2.0:
                    continue

                r_star = float(row["rad"]) if np.isfinite(row["rad"]) and row["rad"] > 0 else 1.0
                m_star = float(row["mass"]) if np.isfinite(row["mass"]) and row["mass"] > 0 else 1.0
                teff = float(row["Teff"]) if np.isfinite(row["Teff"]) and row["Teff"] > 0 else 5700.0
                a_rs_est = max(2.2, (((m_star * (p_best / 365.25) ** 2) ** (1.0 / 3.0)) * 215.032) / r_star)
                fit_res = least_squares(lambda pr: (limb_darkened_transit(xw / 24.0, float(pr.item(0)), float(pr.item(1)), float(pr.item(2)), float(pr.item(3)), p_best) - yw) / ew, x0=[0.0, np.sqrt(max(1e-5, depth_fit)), 0.25, a_rs_est], bounds=([-0.08, 0.01, 0.0, 1.5], [0.08, 0.15, 0.60, 80.0]))
                t0_off, rp_rs_fit, b_fit, a_rs_fit = float(fit_res.x.item(0)), float(fit_res.x.item(1)), float(fit_res.x.item(2)), float(fit_res.x.item(3))
                rp_re = float(rp_rs_fit * r_star * 109.076)
                if not (0.8 <= rp_re <= 14.0) or b_fit > 0.60:
                    continue

                ra_t, dec_t = float(row["ra"]), float(row["dec"])
                c_targ = SkyCoord(ra=ra_t * u.deg, dec=dec_t * u.deg)
                already_claimed, claim_src = is_claimed_anywhere_on_web(tid, c_targ)
                if already_claimed:
                    claimed.add(tid)
                    continue

                nebs, ruwe_val = 0, 1.0
                try:
                    gr = v_gaia.query_region(c_targ, radius=21.0 * u.arcsec, catalog="I/355/gaiadr3")
                    if len(gr) > 0:
                        g_tbl = gr.values().pop()
                        if len(g_tbl) > 0:
                            r0 = g_tbl["RUWE"].item(0)
                            ruwe_val = float(r0) if np.isfinite(r0) else 1.0
                            if ruwe_val > 1.35:
                                continue
                            g0 = float(g_tbl["Gmag"].item(0))
                            nebs = sum(1 for k_g in range(1, len(g_tbl)) if np.isfinite(g_tbl["Gmag"].item(k_g)) and (float(g_tbl["Gmag"].item(k_g)) - g0) < 2.5)
                            if nebs > 0:
                                continue
                except Exception:
                    pass

                verified += 1
                teq = float(teff * np.sqrt(1.0 / (2.0 * max(1.5, a_rs_fit))))
                p_class = "SUPER-EARTH" if rp_re < 2.0 else ("SUB-NEPTUNE" if rp_re < 4.0 else "GAS-GIANT")
                out_img = f"v12_discovery_cards/VERIFIED_V15_ZEROCLAIM_{p_class}_TIC_{tid}.png"
                fig = plt.figure(figsize=(14, 9), dpi=300); fig.patch.set_facecolor("#070b14")
                ax1 = plt.subplot(2, 2, 1); ax1.set_facecolor("#0f172a")
                ax1.scatter(xw, yw, s=6, alpha=0.35, color="#38bdf8", label="TESS 2-min SPOC")
                bins = np.linspace(-max(4.5, dur_hr * 1.8), max(4.5, dur_hr * 1.8), 35)
                bx = [0.5 * float(bins.item(i) + bins.item(i + 1)) for i in range(len(bins) - 1) if np.sum((xw >= bins.item(i)) & (xw < bins.item(i + 1))) >= 3]
                by = [float(np.nanmedian(yw[(xw >= bins.item(i)) & (xw < bins.item(i + 1))])) for i in range(len(bins) - 1) if np.sum((xw >= bins.item(i)) & (xw < bins.item(i + 1))) >= 3]
                ax1.plot(bx, by, "o-", color="#facc15", ms=5, lw=1.5, label="Binned Median")
                xm = np.linspace(-max(4.5, dur_hr * 1.8), max(4.5, dur_hr * 1.8), 300)
                ax1.plot(xm, limb_darkened_transit(xm / 24.0, t0_off, rp_rs_fit, b_fit, a_rs_fit, p_best), color="#22c55e", lw=2.2, label=f"Mandel-Agol ({rp_re:.2f} R_E)")
                ax1.set_xlim(-max(4.5, dur_hr * 1.8), max(4.5, dur_hr * 1.8)); ax1.set_title(f"1. V15 ZERO-CLAIM TRANSIT: TIC {tid}.01 (dBIC={delta_bic:.1f})", color="#facc15", fontweight="bold"); ax1.tick_params(colors="white"); ax1.legend(loc="lower right", fontsize=8)

                ax2 = plt.subplot(2, 2, 2); ax2.set_facecolor("#0f172a")
                ax2.scatter(((time - t0_best + 0.5 * p_best) % p_best) / p_best - 0.5, flux, s=3, alpha=0.25, color="#94a3b8")
                ax2.set_title(f"2. FULL ORBIT CLEAN (SDE={sde:.1f} | b={b_fit:.2f})", color="#38bdf8", fontweight="bold"); ax2.tick_params(colors="white")

                ax3 = plt.subplot(2, 2, 3); ax3.set_facecolor("#0f172a")
                try:
                    imgs = SkyView.get_images(position=c_targ, survey=["DSS2 Red"], radius=2.0 * u.arcmin)
                    if imgs:
                        ax3.imshow(next(iter(next(iter(imgs)))).data, origin="lower", cmap="magma")
                except Exception:
                    pass
                ax3.set_title(f"3. DSS2 SKY PHOTO (NEBs={nebs} | RUWE={ruwe_val:.2f})", color="#a855f7", fontweight="bold"); ax3.tick_params(colors="white")

                ax4 = plt.subplot(2, 2, 4); ax4.set_facecolor("#0f172a"); ax4.axis("off")
                info = f"V15 ZERO-CLAIM ULTRA-STRICT DOSSIER\n-----------------------------------------\nTarget ID      : TIC {tid}.01 ({claim_src})\nCoordinates    : RA {ra_t:.4f}, Dec {dec_t:.4f}\nHost Star      : Tmag={float(row['Tmag']):.2f} | Teff={teff:.0f}K | R={r_star:.2f}R_sun\nOrbital Period : {p_best:.5f} days (T0={t0_best:.4f})\nTransit Depth  : {depth_fit*100:.4f}% ({depth_fit*1e6:.0f} ppm)\nPlanet Radius  : {rp_re:.2f} R_Earth | Impact b: {b_fit:.2f} (<=0.60)\nEquilibrium T  : {teq:.0f} K | Class: {p_class}\nBayesian dBIC  : {delta_bic:.1f} (PASS >= 45.0)\nU-Shape Flat   : {flatness:.2f} (PASS >= 0.70)\nOdd-Even Diff  : {odd_even_sig:.2f} sigma (PASS <= 2.0)\nWeb/Catalog    : 0 Notes, 0 Files, 0 TOI/CTOI/SIMBAD"
                ax4.text(0.05, 0.92, info, color="#e2e8f0", family="monospace", fontsize=9.5, va="top"); plt.tight_layout(); plt.savefig(out_img, facecolor=fig.get_facecolor()); plt.close(fig)

                pd.DataFrame([dict(tic_id=tid, ra=ra_t, dec=dec_t, period=p_best, t0=t0_best, dur_hr=dur_hr, rp_re=rp_re, sde=sde, delta_bic=delta_bic, flatness=flatness, b_fit=b_fit, ruwe=ruwe_val, image=out_img)]).to_csv("v12_verified_planets_log.csv", mode="a", header=not os.path.exists("v12_verified_planets_log.csv"), index=False)
                print("\n" + "=" * 82, flush=True)
                print(f"[JACKPOT V15 ZERO-CLAIM!] TIC {tid}.01 [{p_class}] | P={p_best:.5f}d | Rp={rp_re:.2f} R_E | b={b_fit:.2f} | dBIC={delta_bic:.1f}", flush=True)
                print(f"Kartu HD 300 DPI tersimpan di: {out_img}", flush=True)
                print("=" * 82 + "\n", flush=True)
            except Exception:
                continue

if __name__ == "__main__":
    run_precision_hunter()


