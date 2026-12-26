import json,io,urllib.request,concurrent.futures
from pathlib import Path
from PIL import Image
folder=Path(__file__).resolve().parents[1]/'public/models'
d=json.loads((folder/'Sponza.gltf').read_text())
def color(mat):
    p=mat["pbrMetallicRoughness"]
    src=d['images'][d['textures'][p['baseColorTexture']['index']]['source']]['uri']
    url='https://raw.githubusercontent.com/KhronosGroup/glTF-Sample-Assets/main/Models/Sponza/glTF/'+src
    with urllib.request.urlopen(url,timeout=20) as res:
        im=Image.open(io.BytesIO(res.read())).convert("RGB").resize((256,256))
        return im.tobytes()
with concurrent.futures.ThreadPoolExecutor(6) as pool:
    (folder/'sponza.rgb').write_bytes(b''.join(pool.map(color,d['materials'])))
