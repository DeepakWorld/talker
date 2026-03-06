"""This script contains the image preprocessing code for Deep3DFaceRecon_pytorch
"""

import numpy as np
from scipy.io import loadmat
from PIL import Image
import cv2
import os
from skimage import transform as trans
import torch
import warnings

# NumPy 2.0 fix: Remove specific category filters that no longer exist
warnings.filterwarnings("ignore") 

# calculating least square problem for image alignment
def POS(xp, x):
    npts = xp.shape[1]
    A = np.zeros([2*npts, 8])
    A[0:2*npts-1:2, 0:3] = x.transpose()
    A[0:2*npts-1:2, 3] = 1
    A[1:2*npts:2, 4:7] = x.transpose()
    A[1:2*npts:2, 7] = 1
    b = np.reshape(xp.transpose(), [2*npts, 1])

    # NumPy 2.0 stability fix
    k, _, _, _ = np.linalg.lstsq(A, b, rcond=None)

    R1 = k[0:3]
    R2 = k[4:7]
    sTx = k[3]
    sTy = k[7]
    s = (np.linalg.norm(R1) + np.linalg.norm(R2))/2
    t = np.stack([sTx, sTy], axis=0)

    return t, s
    
# resize and crop images for face reconstruction
def resize_n_crop_img(img, lm, t, s, target_size=224., mask=None):
    w0, h0 = img.size
    w = int(w0 * s)
    h = int(h0 * s)
    
    # Python 3.13 + NumPy 2.0 fix: Ensure coordinates are standard Python ints
    # This prevents the "ndarray doesn't define __round__" error in PIL
   # Use .item() to ensure we get a standard Python float before calling int()
    left_val = int((w/2 - target_size/2 + ((t[0].item() - w0/2)*s)))
    up_val = int((h/2 - target_size/2 + ((h0/2 - t[1].item())*s)))
    
    right_val = int(left_val + target_size)
    below_val = int(up_val + target_size)

    img = img.resize((w, h), resample=Image.BICUBIC)
    img = img.crop((left_val, up_val, right_val, below_val))

    if mask is not None:
        mask = mask.resize((w, h), resample=Image.BICUBIC)
        mask = mask.crop((left_val, up_val, right_val, below_val))

    lm = np.stack([lm[:, 0] - t[0] + w0/2, lm[:, 1] -
                  t[1] + h0/2], axis=1)*s
    
    lm = lm - np.reshape(
            np.array([(w/2 - target_size/2), (h/2-target_size/2)]), [1, 2])

    return img, lm, mask

def extract_5p(lm):
    lm_idx = np.array([31, 37, 40, 43, 46, 49, 55]) - 1
    lm5p = np.stack([lm[lm_idx[0], :], np.mean(lm[lm_idx[[1, 2]], :], 0), np.mean(
        lm[lm_idx[[3, 4]], :], 0), lm[lm_idx[5], :], lm[lm_idx[6], :]], axis=0)
    lm5p = lm5p[[1, 2, 0, 3, 4], :]
    return lm5p

def align_img(img, lm, lm3D, mask=None, target_size=224., rescale_factor=102.):
    w0, h0 = img.size
    if lm.shape[0] != 5:
        lm5p = extract_5p(lm)
    else:
        lm5p = lm

    t, s = POS(lm5p.transpose(), lm3D.transpose())
    s = rescale_factor/s

    img_new, lm_new, mask_new = resize_n_crop_img(img, lm, t, s, target_size=target_size, mask=mask)
    
    # Use .item() to ensure values are native Python floats for the array
    trans_params = np.array([w0, h0, s, t[0].item(), t[1].item()])

    return trans_params, img_new, lm_new, mask_new