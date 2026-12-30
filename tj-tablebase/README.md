# Twelve Janggi (Animal Janggi) Exact Tablebase

Exact retrograde-analysis tablebase (**487,007,307 canonical states**, **487 MB** on disk) matching the exact rules of **JW^2 Mini Games**:
- 3x4 board (Korean Twelve Janggi / The Genius rules)
- Drops **forbidden** on opponent's back row
- **Try rule**: Lion reaching enemy back row wins if it survives the opponent's next turn
- Chick promotes to Hen on enemy back row; captured Hen demotes to Chick

## 1. Copy to Your Oracle Cloud VM
From your Mac Terminal:
```bash
scp -r "/Users/Junwon/JW^2 Mini Games/tj-tablebase" <user>@<oracle-ip>:~/tj-tablebase
```

## 2. Compile & Self-Test on Oracle VM
```bash
ssh <user>@<oracle-ip>
cd ~/tj-tablebase
g++ -O3 -std=c++17 -pthread tj_tb.cpp -o gen_tb
g++ -O3 -std=c++17 -shared -fPIC -DTJ_SHARED_LIB tj_tb.cpp -o libtj_tb.so
./gen_tb --selftest
```

## 3. Generate the Exact Tablebase (~487 MB)
Run inside `tmux` or `screen` so it keeps running if SSH disconnects (~15-45 minutes on 4 ARM cores, ~600 MB RAM):
```bash
tmux new -s tjtb
./gen_tb tj_tb.bin 4
```
When it finishes, you'll have `tj_tb.bin` (487,007,323 bytes).

## 4. Run the API Server + HTTPS Proxy
Start the zero-dependency Python server (uses `mmap`, < 0.1 ms per query):
```bash
python3 server.py --tb ./tj_tb.bin --lib ./libtj_tb.so --host 127.0.0.1 --port 8787
```

Expose port `8787` over **HTTPS** (required because GitHub Pages is HTTPS) using a Cloudflare Tunnel (`cloudflared`) or Caddy/Nginx reverse proxy pointed at `127.0.0.1:8787`.

Test the endpoint with `curl` against `<your-https-endpoint>/tj-tb?pos=rkb.p..P.BKR|||p1|00`.

## 5. Connect to JW^2 Mini Games
1. Open **JW^2 Mini Games -> Settings**.
2. Paste your HTTPS `/tj-tb` endpoint into **Animal Janggi Tablebase API URL** and tap **Save**.
3. Open **Animal Janggi -> Analyze** to get exact WLD + DTM scores.
