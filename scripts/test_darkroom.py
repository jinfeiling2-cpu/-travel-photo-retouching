import subprocess
import sys
import tempfile
from pathlib import Path
from PIL import Image
import numpy as np

script = Path(__file__).with_name("darkroom.py").resolve()
with tempfile.TemporaryDirectory() as tmp:
    def run(name,*args,fail=False):
        r = subprocess.run([sys.executable,str(script),"src.png",name+".png",*args],
                           cwd=tmp,capture_output=True)
        assert (r.returncode != 0)==fail, r.stderr
        if not fail:
            return np.asarray(Image.open(Path(tmp)/(name+".png")))
    x = np.arange(96*64*3,dtype=np.uint8).reshape(64,96,3)
    Image.fromarray(x).save(Path(tmp)/"src.png")
    Image.fromarray(x).save(Path(tmp)/"input.jpg")
    subprocess.run([sys.executable,str(script),"input.jpg","jpeg.png"],cwd=tmp,check=True)
    Image.new("RGB",(96,64),"red").save(Path(tmp)/"patch.png")
    m = Image.new("L",(96,64))
    m.paste(255,(20,10,50,40))
    m.save(Path(tmp)/"m.png")
    assert np.array_equal(run("identity"),x)
    run("identity",fail=True)
    inside = np.asarray(m)>0
    h = run("hybrid","--patch","patch.png","--mask","m.png")
    assert np.array_equal(h[~inside],x[~inside]) and (h[inside]==[255,0,0]).all()
    z = run("zone","--zone","m.png","-.5")
    assert np.array_equal(z[~inside],x[~inside]) and z[inside].mean()<x[inside].mean()
    for look in "architecture clear film neon gallery dusk mono".split():
        y = run(look,"--look",look,"--quad",".05","0",".95","0","1","1","0","1")
        assert y.shape==x.shape and not np.array_equal(y,x)
    run("invalid","--quad",*(["0"]*8),fail=True)
    print("PASS")
