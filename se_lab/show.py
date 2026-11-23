import sys, json, glob
for f in sorted(sys.argv[1:]):
    rows = [json.loads(l) for l in open(f) if l.startswith('{"epoch"')]
    if not rows: print(f, 'no epochs yet'); continue
    r = rows[-1]
    print(f"{f:28s} ep {r['epoch']:3d}  {r['minutes']:6.1f} min  loss {r['train_loss']:.4f}  val {r['val_pesq']:.3f}  best {r['best']:.3f}  | last5 " + " ".join(f"{x['val_pesq']:.3f}" for x in rows[-5:]))
