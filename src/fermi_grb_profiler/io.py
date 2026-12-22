import numpy as np 
from astropy.io import fits 

def filter_gti(times,pha,gti_starts,gti_stops):
    times=np.asarray(times)
    pha=np.asarray(pha)
    a=np.zeros(times.shape,dtype=bool)
    for start,stop in zip(gti_starts,gti_stops,strict=True):
        in_window= (times>start) & (times<stop)
        a|=in_window
    return times[a],pha[a]

if __name__=="__main__":
    rng=np.random.default_rng(45)
    times=rng.uniform(-5,35,size=5)
    pha=rng.uniform(0,45, size=5)
    gti_starts=[0,20]
    gti_stops=[10,30]
    clean_times , clean_pha = filter_gti(times,pha,gti_starts,gti_stops)
    print(f'the time windows that work for us are {clean_times}')
    print(f'the clean energy values are {clean_pha}')

