"""Shared four-group score computation for batch and validation."""
import numpy as np
from bird_cbir.similarity import GLCM_BOUNDS, GLCM_WEIGHTS

GROUPS=("hsv","lbp","hu_moments","glcm")

def prepare_gallery(gallery):
    vectors={k:gallery[k].astype("float64") for k in GROUPS}
    for k in GROUPS[:2]:
        vectors[k]/=vectors[k].sum(axis=1,keepdims=True)
    lo,hi=np.array(GLCM_BOUNDS).T
    vectors["glcm"]=(np.clip(vectors["glcm"],lo,hi)-lo)/(hi-lo)
    return vectors

def score_groups(gallery,query):
    z={k:query[k].astype("float64") for k in GROUPS}
    for k in GROUPS[:2]:
        z[k]/=z[k].sum()
    lo,hi=np.array(GLCM_BOUNDS).T
    z["glcm"]=(np.clip(z["glcm"],lo,hi)-lo)/(hi-lo)
    dist=[np.abs(gallery[k]-z[k]).sum(axis=1) for k in GROUPS[:3]]
    glcm=np.average(np.abs(gallery["glcm"]-z["glcm"]),weights=GLCM_WEIGHTS,axis=1)
    return np.column_stack((1-dist[0]/2,1-dist[1]/2,1/(1+dist[2]),1-glcm))

