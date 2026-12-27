"""Render an sRGB travel photo. Coordinates refer to the upright image."""
import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageCms, ImageOps

# exposure EV, shadow lift, highlight reduction, contrast, saturation, warmth
LOOKS = dict(neutral=(0,0,0,1,1,0), clear=(.10,.23,.13,1.06,1.09,0),
             architecture=(.08,.27,.19,1.08,1.02,.01),
             film=(.02,.15,.18,1.04,.92,.045),
             dusk=(0,.19,.16,1.07,1.06,.035),
             neon=(-.05,.16,.21,1.09,1.12,-.016),
             gallery=(0,.12,.12,1.09,.78,.015),
             mono=(0,.16,.13,1.14,0,0))
SRGB = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB"))

def read(path):
    with Image.open(path) as f:
        if f.mode != "RGB" or f.format not in ("PNG","JPEG") or getattr(f,"is_animated",False):
            raise ValueError("Expected single RGB PNG/JPEG")
        im = ImageOps.exif_transpose(f)
        icc = im.info.get("icc_profile")
        if icc:
            im = ImageCms.profileToProfile(im, ImageCms.ImageCmsProfile(io.BytesIO(icc)), SRGB)
        return im

def mask(path, size):
    with Image.open(path) as m:
        if m.size != size or m.mode not in ("1","L"):
            raise ValueError("Use matching grayscale mask")
        return m.convert("L")

def geometry(im, quad):
    # Solve inverse homography from output canvas to a convex source quadrilateral.
    if quad is None:
        return im
    q = np.array(quad, float).reshape(4,2)
    d = np.roll(q,-1,axis=0)-q
    e = np.roll(d,-1,axis=0)
    if not ((q>=0)&(q<=1)).all() or not (d[:,0]*e[:,1]-d[:,1]*e[:,0] > 1e-5).all():
        raise ValueError("Invalid clockwise quad")
    w,h = im.size
    rows = []
    for (x,y),(u,v) in zip([(0,0),(w,0),(w,h),(0,h)],q*[w,h]):
        rows.extend([[x,y,1,0,0,0,-x*u,-y*u],[0,0,0,x,y,1,-x*v,-y*v]])
    coeff = np.linalg.solve(rows,(q*[w,h]).ravel())
    return im.transform(im.size, Image.Transform.PERSPECTIVE, coeff, Image.Resampling.BICUBIC)

def render(a):
    im = geometry(read(a.source), a.quad)
    ev,s,h,c,sat,t = LOOKS[a.look]
    x = np.asarray(im,dtype=np.float32)/255
    y = x @ np.array([.2126,.7152,.0722],np.float32)
    y = y[...,None]
    z = y + y*(1-y)*(s*(1-y)-h*y+(c-1)*4*(y-.5))
    rgb = z + (x-y)*sat
    warmth = t*(2*y-1) if a.look=="dusk" else t
    rgb += warmth*y*(1-y)*np.array([2,0,-2],np.float32)
    gain = np.full(y.shape, ev+a.ev, np.float32)
    for path,delta in a.zone:
        gain += np.asarray(mask(path,im.size),dtype=np.float32)[...,None]/255*float(delta)
    if not np.isfinite(gain).all() or np.max(np.abs(gain))>5:
        raise ValueError("Check exposure")
    rgb = x + a.strength*(rgb*2**(gain/2.2)-x)
    out = Image.fromarray(np.rint(np.clip(rgb,0,1)*255).astype('uint8'))
    if a.patch:
        patch = read(a.patch)
        m = mask(a.mask,out.size)
        if patch.size!=out.size or m.getextrema()!=(0,255):
            raise ValueError("Need aligned patch and local mask with black and white")
        base = out
        out = Image.composite(patch,base,m)
        outside = np.asarray(m)==0
        if not np.array_equal(np.asarray(out)[outside],np.asarray(base)[outside]):
            raise RuntimeError("Outside mask changed")
    return out

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source")
    p.add_argument("output",type=Path)
    p.add_argument("--look",choices=LOOKS,default="neutral")
    p.add_argument("--strength",type=float,default=1)
    p.add_argument("--ev",type=float,default=0)
    p.add_argument("--quad",type=float,nargs=8)
    p.add_argument("--zone",action="append",nargs=2,default=[],metavar=("MASK","EV"))
    p.add_argument("--patch")
    p.add_argument("--mask")
    a = p.parse_args()
    log = a.output.with_suffix(".json")
    if (bool(a.mask)!=bool(a.patch) or not 0<=a.strength<=1
            or a.output.suffix.lower()!=".png" or log.exists() or a.output.exists()):
        p.error("Use new PNG name, strength 0..1, patch and mask together")
    out = render(a)
    paths = [a.source,a.patch,a.mask]+[z[0] for z in a.zone]
    hashes = {f:hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in paths if f}
    with a.output.open("xb") as f:
        out.save(f,"PNG",icc_profile=SRGB.tobytes())
    with Image.open(a.output) as check:
        if check.tobytes()!=out.tobytes():
            raise RuntimeError("PNG verification failed")
    with log.open("x") as f:
        json.dump(dict(args=vars(a),size=out.size,sha256=hashes,
                       mode="Hybrid" if a.patch else "Original"),f,default=str,indent=2)
