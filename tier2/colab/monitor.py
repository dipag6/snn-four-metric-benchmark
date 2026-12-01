"""Keep-alive monitor for the tmux drivers, run in a notebook cell:
    %run /content/kit/monitor.py A|B
Every 4 minutes it prints the driver status. When a driver step has written a new results
zip, it downloads that zip to this computer (one download per cycle; names already
downloaded are kept in /content/.downloaded so a restarted monitor does not repeat them)."""
import glob, json, os, subprocess, sys, time
from IPython.display import clear_output
W = sys.argv[1] if len(sys.argv) > 1 else 'B'
SEEN = '/content/.downloaded'


def sh(c):
    return subprocess.run(c, shell=True, capture_output=True, text=True).stdout.strip()


def seen():
    try:
        return set(json.load(open(SEEN)))
    except Exception:
        return set()


if not os.path.exists(SEEN):                      # first start: do not re-download old zips
    json.dump(sorted(os.path.basename(z) for z in glob.glob('/content/results_v1_1_*.zip')), open(SEEN, 'w'))

note = ''
while True:
    done = seen()
    new = sorted((z for z in glob.glob('/content/results_v1_1_*.zip')
                  if 'LATEST' not in z and 'FINAL' not in z and os.path.basename(z) not in done), key=os.path.getmtime)
    if new:
        z = new[0]
        try:
            from google.colab import files
            files.download(z)
            note = f'downloaded {os.path.basename(z)} at {time.strftime("%H:%M:%S", time.gmtime())} UTC'
        except Exception as e:
            note = f'download of {os.path.basename(z)} failed: {type(e).__name__}'
        done.add(os.path.basename(z))
        json.dump(sorted(done), open(SEEN, 'w'))
    sf = f'/content/out/status_{W}.txt'
    st = open(sf).read().splitlines()[-4:] if os.path.exists(sf) else []
    tl = sh(f"grep -a -v '^[[:space:]]*$' /content/out/logs/driver_{W}.log | tail -n 3 | cut -c1-160")
    clear_output(wait=True)
    print(time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime()), 'tmux: ' + sh('tmux ls 2>&1 | cut -c1-60'),
          *st, '--- driver tail:', tl, '--- ' + note, sep='\n', flush=True)
    time.sleep(240)
