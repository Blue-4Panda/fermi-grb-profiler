import numpy as np 
from astropy.io import fits 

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

if __name__ == "__main__":
    # Synthetic test 1: filter_gti (exact edges, dead gap, and outside points)
    gti_times = np.array([-5.0, 0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0])
    gti_pha = np.array([12, 0, 45, 7, 99, 102, 3, 127, 64])
    gti_starts = [0.0, 20.0]
    gti_stops = [10.0, 30.0]

    clean_times, clean_pha = filter_gti(gti_times, gti_pha, gti_starts, gti_stops)
    print(f"GTI-filtered photon times: {clean_times}")
    print(f"GTI-filtered PHA channels: {clean_pha}")

    # Synthetic test 2: filter_energy_band (50.0 keV seam check)
    channels = np.array([0, 1, 2, 3, 4])
    e_min = np.array([5.0, 10.0, 40.0, 50.0, 40.0])
    e_max = np.array([10.0, 40.0, 50.0, 100.0, 60.0])
    band_times = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    band_pha = np.array([0, 1, 2, 3, 1, 4])

    soft = filter_energy_band(band_times, band_pha, channels, e_min, e_max, 10.0, 50.0)
    hard = filter_energy_band(band_times, band_pha, channels, e_min, e_max, 50.0, 300.0)
    print(f"Soft band (10-50 keV) photon times: {soft}")
    print(f"Hard band (50-300 keV) photon times: {hard}")

