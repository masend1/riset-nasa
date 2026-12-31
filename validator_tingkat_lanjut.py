import os, socket, warnings
warnings.filterwarnings("ignore")
socket.setdefaulttimeout(20)
import numpy as np, pandas as pd, lightkurve as lk
from scipy.ndimage import median_filter
from astroquery.simbad import Simbad
from astroquery.ipac.ned import Ned
from astroquery.vizier import Vizier
from astropy.coordinates import SkyCoord
import astropy.units as u

def compute_bic(n_pts, rss, k_params):
    return float(n_pts * np.log(max(float(rss), 1e-15) / n_pts) + k_params * np.log(n_pts))

def audit_all():
    if os.path.exists("v12_verified_planets_log.csv"):
        df = pd.read_csv("v12_verified_planets_log.csv")
        print(f"=== AUDIT EKSOPLANET V12 ({len(df)} KANDIDAT) ===")
        for i, r in df.iterrows():
            tid, p_val = int(r["tic_id"]), float(r["period"])
            coord = SkyCoord(ra=float(r["ra"])*u.deg, dec=float(r["dec"])*u.deg)
            alias = any(abs(p_val - k*13.7) < 0.25 or abs(p_val - 13.7/k) < 0.15 for k in (1,2,3))
            print(f"[#{i+1}] TIC {tid}.01 | P={p_val:.5f}d | SDE={float(r['sde']):.2f} | Alias TESS: {'TOLAK' if alias else 'LOLOS'}")
    if os.path.exists("extragalactic_v2_relativistik_log.csv"):
        df2 = pd.read_csv("extragalactic_v2_relativistik_log.csv")
        print(f"=== AUDIT EKSTRAGALAKTIK V2 ({len(df2)} KANDIDAT) ===")
        v_chk = Vizier(row_limit=5)
        for i, r in df2.iterrows():
            coord = SkyCoord(ra=float(r["ra"])*u.deg, dec=float(r["dec"])*u.deg)
            print(f"[#{i+1}] {r['galaxy_id']} | {r['event_class']} | DL={float(r['dist_mly']):.1f} Mly | R2={float(r['best_r2']):.3f}")
            for lbl, cid in [("IAU/TNS SN", "B/sn/sncat"), ("Milliquas AGN", "VII/294/catalog"), ("AAVSO VSX", "B/vsx/vsx")]:
                try:
                    vr = v_chk.query_region(coord, radius=15*u.arcsec, catalog=cid)
                    cnt = len(vr[0]) if len(vr) > 0 else 0
                    print(f"   -> {lbl}: {cnt} kecocokan {'(BERSIH)' if cnt==0 else '(TERCATAT!)'}")
                except Exception:
                    print(f"   -> {lbl}: Timeout")

if __name__ == "__main__":
    audit_all()
