import numpy as np 
from astropy.io import fits 
from pathlib import Path

def filter_gti(times, pha, gti_starts, gti_stops):
    times=np.asarray(times)
    pha=np.asarray(pha)
    mask=np.zeros(times.shape,dtype=bool)
    for start,stop in zip(gti_starts, gti_stops, strict=True):
        in_window=(times >= start) & (times <= stop)
        mask|=in_window
    return times[mask],pha[mask]


def filter_energy_band(times, pha, channels, e_min, e_max, e_low, e_high):
    times=np.asarray(times)
    pha=np.asarray(pha)
    channels=np.asarray(channels)
    e_min=np.asarray(e_min)
    e_max=np.asarray(e_max)
    e_mid=(e_min+e_max)/2
    channel_mask=(e_mid >= e_low) & (e_mid < e_high)
    valid_channels=channels[channel_mask] 
    valid_photons=np.isin(pha,valid_channels)
    return times[valid_photons]

root = Path("glg_tte_n9_bn090131090_v01.fit").resolve().parents[2]
def load_tte_file(filepath):
    with fits.open(filepath) as hdul:
        trigtime=float(hdul["PRIMARY"].header["TRIGTIME"])
        detector=hdul["PRIMARY"].header.get("DETNAM" , "UNKNOWN")
        obj_name=hdul["PRIMARY"].header.get("OBJECT" , "UNKNOWN")
        time=np.array(hdul["EVENTS"].data["TIME"],dtype=np.float64)
        pha=np.array(hdul["EVENTS"].data["PHA"],dtype=int)
        start=np.array(hdul["GTI"].data["START"],dtype=np.float64)
        stop=np.array(hdul["GTI"].data["STOP"],dtype=np.float64)
        channel=np.array(hdul["EBOUNDS"].data["CHANNEL"],dtype=int)
        e_min=np.array(hdul["EBOUNDS"].data["E_MIN"],dtype=np.float64)
        e_max=np.array(hdul["EBOUNDS"].data["E_MAX"],dtype=np.float64)
    clean_times,clean_pha = filter_gti(time,pha,start,stop)
    rel_time = clean_times-trigtime
    return {"trigtime":trigtime,
            "detector": detector,
            "object": obj_name ,
            "times": rel_time ,
            "pha": clean_pha , 
            "channels": channel ,
            "e_min": e_min , 
            "e_max": e_max}



if __name__ == "__main__":
   # Real NASA file check
    data = load_tte_file(root/"data"/"glg_tte_n9_bn090131090_v01.fit")
    real_soft = filter_energy_band(
        data["times"], data["pha"], data["channels"],
        data["e_min"], data["e_max"], 10.0, 50.0,)
    real_hard = filter_energy_band(
        data["times"], data["pha"], data["channels"],
        data["e_min"], data["e_max"], 50.0, 300.0,)
    print(f"Burst: {data['object']} | Detector: {data['detector']}")
    print(f"Total GTI-clean photons: {len(data['times'])}")
    print(f"Time span (s): {data['times'].min():.2f} to {data['times'].max():.2f}")
    print(f"Soft (10-50 keV): {len(real_soft)} | Hard (50-300 keV): {len(real_hard)}")