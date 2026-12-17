"""Estrae dalla registrazione piu' recente un campione con i messaggi veri (salta i 0xFF iniziali).
Uso:  python3 estrai_campione.py      ->  crea ~/campione2.bin"""
import glob, os
files = glob.glob(os.path.expanduser('~/vf_analyst/data/serial_raw_*.bin'))
if not files:
    raise SystemExit('Nessuna registrazione trovata in ~/vf_analyst/data')
f = max(files, key=os.path.getmtime)
d = open(f, 'rb').read()
i = next((k for k, b in enumerate(d) if b != 0xFF), 0)
out = os.path.expanduser('~/campione2.bin')
open(out, 'wb').write(d[max(0, i - 200):i + 40000])
print('File:', f)
print('Dimensione:', len(d), 'byte; primo byte diverso da FF alla posizione', i)
print('Creato:', out)
