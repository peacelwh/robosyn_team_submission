import sys, glob, os, subprocess, json
from PIL import Image, ImageDraw
# frames.py <out_png> <video_dir> <times_s comma>
out, vdir, times = sys.argv[1], sys.argv[2], [float(t) for t in sys.argv[3].split(',')]
FF = '/workspace/RoboSynVLA/data/tools/bin/ffmpeg' if os.path.exists('/workspace/RoboSynVLA/data/tools/bin/ffmpeg') else 'ffmpeg'
vids = sorted(glob.glob(os.path.join(vdir, 'episode_*.mp4')))
rows = []
for v in vids:
    row = []
    for t in times:
        tmp = f'/tmp/lw_fr_{os.getpid()}.png'
        subprocess.run([FF, '-loglevel', 'error', '-y', '-ss', str(t), '-i', v, '-frames:v', '1', '-vf', 'scale=320:-1', tmp], check=False)
        if os.path.exists(tmp):
            im = Image.open(tmp).convert('RGB'); row.append(im.copy()); os.remove(tmp)
    if row: rows.append((os.path.basename(v), row))
W = max(len(r) for _, r in rows) * 320; H = sum(r[0].height + 14 for _, r in rows)
canvas = Image.new('RGB', (W, H), 'white'); y = 0; d = ImageDraw.Draw(canvas)
for name, row in rows:
    d.text((2, y), name, fill='black'); y += 14
    for i, im in enumerate(row): canvas.paste(im, (i * 320, y))
    y += row[0].height
canvas.save(out); print(out, len(rows))
