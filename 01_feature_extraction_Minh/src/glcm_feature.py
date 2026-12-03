import cv2
import numpy as np
import math
from .mask_utils import crop_black_padding, segment_bird_mask


def _offset(distance, angle_deg):
    angle = angle_deg % 180
    if angle == 0: return (0, distance)
    if angle == 45: return (-distance, distance)
    if angle == 90: return (distance, 0)
    if angle == 135: return (distance, distance)
    rad = math.radians(angle_deg)
    return (int(round(-distance * math.sin(rad))), int(round(distance * math.cos(rad))))


def extract_glcm_feature(image, mask=None):
    """GLCM 6 chiều, 32 gray levels, d=1,2,3; 4 hướng; mask-aware.
    Pair counts are symmetrized and normalized; each statistic is averaged over
    the 12 matrices, matching the Người 1 implementation.
    """
    if mask is None:
        roi, _ = crop_black_padding(image)
        mask = segment_bird_mask(roi)
    else:
        roi = image
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    levels = 32
    q = np.clip((gray.astype(np.int32) * levels) // 256, 0, levels-1)
    mask_bool = mask > 0 if mask is not None else None
    ii, jj = np.indices((levels, levels), dtype=np.float64)
    diff = ii-jj
    absdiff, sqdiff, invdiff = np.abs(diff), diff**2, 1/(1+diff**2)
    level_values = np.arange(levels, dtype=np.float64)
    lists = [[] for _ in range(6)]
    for d in (1,2,3):
        for angle in (0,45,90,135):
            dr, dc = _offset(d, angle)
            if abs(dr)>=h or abs(dc)>=w: continue
            rs = slice(0,h-dr) if dr>=0 else slice(-dr,h)
            rd = slice(dr,h) if dr>=0 else slice(0,h+dr)
            cs = slice(0,w-dc) if dc>=0 else slice(-dc,w)
            cd = slice(dc,w) if dc>=0 else slice(0,w+dc)
            a, b = q[rs,cs], q[rd,cd]
            if mask_bool is not None:
                valid = mask_bool[rs,cs] & mask_bool[rd,cd]
                if np.any(valid): a,b=a[valid],b[valid]
                else: a,b=a.ravel(),b.ravel()
            else: a,b=a.ravel(),b.ravel()
            if a.size==0: continue
            mat=np.bincount(a*levels+b,minlength=levels*levels).reshape(levels,levels).astype(np.float64)
            mat += mat.T
            total=mat.sum()
            if total<=0: continue
            p=mat/total
            contrast=float(np.sum(p*sqdiff))
            dissim=float(np.sum(p*absdiff))
            homog=float(np.sum(p*invdiff))
            asm=float(np.sum(p*p))
            energy=float(math.sqrt(max(asm,0)))
            px,py=p.sum(axis=1),p.sum(axis=0)
            mean_i,mean_j=float(np.sum(level_values*px)),float(np.sum(level_values*py))
            var_i=float(np.sum(((level_values-mean_i)**2)*px))
            var_j=float(np.sum(((level_values-mean_j)**2)*py))
            denom=math.sqrt(max(var_i,0)*max(var_j,0))
            corr=float(np.sum(p*(ii-mean_i)*(jj-mean_j))/denom) if denom>1e-12 else 1.0
            corr=max(-1.0,min(1.0,corr))
            vals=(max(0,contrast),max(0,dissim),max(0,min(1,homog)),max(0,min(1,asm)),max(0,min(1,energy)),corr)
            for lst,val in zip(lists,vals): lst.append(val)
    if not lists[0]: return np.array([0,0,1,1,1,1],dtype=np.float32)
    return np.array([np.mean(v) for v in lists],dtype=np.float32)


if __name__ == '__main__':
    path='dataset/Processed_Birds/bird_1.jpg'
    image=cv2.imread(path)
    if image is None: print('Khong doc duoc anh:',path)
    else:
        feat=extract_glcm_feature(image)
        print('GLCM:',len(feat),'chieu'); print(feat)
