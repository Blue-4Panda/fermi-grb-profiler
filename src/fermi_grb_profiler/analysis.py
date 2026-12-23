import numpy as np 
from astropy.io import fits 
import time
from pathlib import Path
#from fermi_grb_profiler.io import load_tte_file

def bin_photons(times ,t_min ,t_max ,bin_width ): 
    n_bins = int((t_max-t_min) / bin_width + 1e-9)
    bin_edges = np.arange(n_bins + 1)
    bin_edges = (bin_edges * bin_width) + t_min
    bin_centre = (bin_edges[:-1] + bin_edges[1:]) / 2
    count = np.histogram(times,bins=bin_edges)[0]
    rates = count/bin_width
    return bin_centre,count,rates

def bin_photons_loop(times, t_min, t_max, bin_width):
    n_bins = int((t_max-t_min) / bin_width + 1e-9)
    bin_edges = np.arange(n_bins + 1)
    bin_edges = (bin_edges * bin_width) + t_min
    bin_centre = (bin_edges[:-1] + bin_edges[1:]) / 2
    count = np.zeros(n_bins , dtype=int )
    for t in times:
        if t < bin_edges[0] or t > bin_edges[-1]:
            continue
        idx = int((t - t_min) / bin_width)
        if idx == n_bins:
            idx = n_bins - 1
        count[idx] += 1
    rates = count/bin_width
    return bin_centre,count,rates
    

if __name__ == "__main__":
    test_times = np.array([-1.0, 0.0, 0.5, 1.0, 1.8, 2.0, 3.0])
    print("Vec :", bin_photons(test_times, 0.0, 2.0, 1.0))
    print("Loop:", bin_photons_loop(test_times, 0.0, 2.0, 1.0))