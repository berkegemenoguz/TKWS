"""Canlı demo (ekran arayüzü).
  python demo.py                      (ayarlar demo_config.json'dan; en yeni model otomatik secilir)
  python demo.py --model kws_ref_model.tflite --device 1 --commands Stop,Go,Yes   (elle)
Mikrofonsuz deneme:  python demo.py --model kws_ref_model.tflite --wav ornek.wav
Tuslar:  F = yanlis kabul isaretle   Z = son isareti geri al   R = sayaclari sifirla   Q / Esc = cik
PROVA (kabul testi):  1/2/3 = "simdi 1./2./3. komutu soyleyecegim" (4 sn), 0 = "sessiz bekleme denemesi" (6 sn),
  U = son denemeyi iptal et.  Program sonucu kendisi sayar (dogru / yanlis kelime / kacirdi / yanlis kabul).
Ses kaydedilmez. Yalnizca olay gunlugu (zaman, etiket, guven, gecikme) rehearsal_log.csv'ye yazilir.
"""
import argparse, csv, os, queue, threading, time
import tkinter as tk
from tkinter import font as tkfont
import numpy as np
from pathlib import Path
import json
from engine import Detector, STEP, SR
from backends import add_backend_args, load_backend, resolve_device

BG, PANEL, FG, MUTED = "#0F1318", "#1A2029", "#E8EAED", "#8A94A0"
GREEN, RED, AMBER, BAR = "#3DDC84", "#FF5C5C", "#FFB020", "#4C8DFF"
LATENCY_LIMIT_MS = 1000


class App:
    def __init__(self, root, commands, threshold, gate, log_path, source_name):
        self.root, self.commands, self.gate = root, commands, gate
        self.threshold = threshold
        self.log_path = log_path
        self.q = queue.Queue()
        self.counts = {c: 0 for c in commands}
        self.fa_marks = []           # (zaman, etiket, guven)
        self.lat = []                # ms
        self.last_trigger = None     # (etiket, guven)
        self.big_until = 0.0
        self.near_ep = None          # (etiket, en yuksek guven, esik, son zaman)
        self.trial = None            # {"beklenen", "bitis", "tetikler"}
        self.trials = []             # (beklenen, sonuc); beklenen: komut adi ya da "bos"
        self.unplanned = 0
        root.title("Anahtar Söz Demosu")
        root.configure(bg=BG)
        root.geometry("980x640")
        root.minsize(760, 520)
        F = lambda size, bold=False: tkfont.Font(family="Segoe UI", size=size, weight="bold" if bold else "normal")
        self.f_big, self.f_mid, self.f_sm, self.f_xs = F(78, True), F(20, True), F(13), F(11)

        # ust: durum
        top = tk.Frame(root, bg=BG); top.pack(fill="x", padx=20, pady=(14, 0))
        tk.Label(top, text="Anahtar Söz Demosu", bg=BG, fg=FG, font=self.f_mid).pack(side="left")
        self.lbl_status = tk.Label(top, text=source_name, bg=BG, fg=MUTED, font=self.f_sm)
        self.lbl_status.pack(side="right")

        # orta: algilanan fiil
        mid = tk.Frame(root, bg=PANEL); mid.pack(fill="x", padx=20, pady=12)
        self.lbl_big = tk.Label(mid, text="—", bg=PANEL, fg=MUTED, font=self.f_big, pady=8)
        self.lbl_big.pack()
        self.lbl_big_sub = tk.Label(mid, text="dinleniyor", bg=PANEL, fg=MUTED, font=self.f_sm)
        self.lbl_big_sub.pack(pady=(0, 12))

        # canli satir: guven cubugu + seviye
        live = tk.Frame(root, bg=BG); live.pack(fill="x", padx=20)
        self.lbl_live = tk.Label(live, text="", bg=BG, fg=FG, font=self.f_sm, width=14, anchor="w")
        self.lbl_live.grid(row=0, column=0, sticky="w")
        self.cv_conf = tk.Canvas(live, height=22, bg=PANEL, highlightthickness=0)
        self.cv_conf.grid(row=0, column=1, sticky="ew", padx=10)
        tk.Label(live, text="Seviye", bg=BG, fg=MUTED, font=self.f_sm, width=14, anchor="w").grid(row=1, column=0, sticky="w", pady=(8, 0))
        self.cv_lvl = tk.Canvas(live, height=22, bg=PANEL, highlightthickness=0)
        self.cv_lvl.grid(row=1, column=1, sticky="ew", padx=10, pady=(8, 0))
        self.lbl_lvl = tk.Label(live, text="", bg=BG, fg=MUTED, font=self.f_sm, width=10, anchor="e")
        self.lbl_lvl.grid(row=1, column=2, pady=(8, 0))
        live.columnconfigure(1, weight=1)

        # alt: sayaclar + son hatalar
        bot = tk.Frame(root, bg=BG); bot.pack(fill="both", expand=True, padx=20, pady=12)
        left = tk.Frame(bot, bg=PANEL); left.pack(side="left", fill="both", expand=True, padx=(0, 8))
        tk.Label(left, text="Sayaçlar", bg=PANEL, fg=MUTED, font=self.f_xs).pack(anchor="w", padx=12, pady=(10, 0))
        self.lbl_counts = tk.Label(left, text="", bg=PANEL, fg=FG, font=self.f_sm, justify="left")
        self.lbl_counts.pack(anchor="w", padx=12, pady=4)
        self.lbl_fa = tk.Label(left, text="", bg=PANEL, fg=FG, font=self.f_mid)
        self.lbl_fa.pack(anchor="w", padx=12)
        self.lbl_lat = tk.Label(left, text="", bg=PANEL, fg=FG, font=self.f_sm, justify="left")
        self.lbl_lat.pack(anchor="w", padx=12, pady=(6, 4))
        tk.Label(left, text="Prova (kabul testi)", bg=PANEL, fg=MUTED, font=self.f_xs).pack(anchor="w", padx=12)
        self.lbl_trial = tk.Label(left, text="", bg=PANEL, fg=FG, font=self.f_sm, justify="left")
        self.lbl_trial.pack(anchor="w", padx=12, pady=(2, 10))
        right = tk.Frame(bot, bg=PANEL); right.pack(side="left", fill="both", expand=True, padx=(8, 0))
        tk.Label(right, text="Son hatalar (yanlış kabul)", bg=PANEL, fg=MUTED, font=self.f_xs).pack(anchor="w", padx=12, pady=(10, 0))
        self.lst = tk.Listbox(right, bg=PANEL, fg=RED, font=self.f_sm, bd=0, highlightthickness=0,
                              selectbackground=PANEL, activestyle="none", height=6)
        self.lst.pack(fill="both", expand=True, padx=12, pady=(4, 10))

        tk.Label(root, text="Prova: 1/2/3 = komut dene   0 = sessiz bekleme   U = son denemeyi iptal     |     F: yanlış kabul   R: sıfırla   Q: çık",
                 bg=BG, fg=MUTED, font=self.f_xs).pack(pady=(0, 10))

        for k in ("f", "F"): root.bind(k, lambda e: self.mark_fa())
        for k in ("z", "Z"): root.bind(k, lambda e: self.undo_fa())
        for k in ("r", "R"): root.bind(k, lambda e: self.reset())
        for i, c in enumerate(commands[:3]): root.bind(str(i + 1), lambda e, c=c: self.start_trial(c))
        root.bind("0", lambda e: self.start_trial("bos"))
        for k in ("u", "U"): root.bind(k, lambda e: self.cancel_trial())
        for k in ("q", "Q", "<Escape>"): root.bind(k, lambda e: self.root.event_generate("<<Quit>>"))
        self.refresh_counters()
        self.log("start", "", "", "")
        root.after(30, self.poll)

    # ---- gunluk (ses yok) ----
    def log(self, event, label, conf, lat):
        new = not os.path.exists(self.log_path)
        with open(self.log_path, "a", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            if new: w.writerow(["zaman", "olay", "etiket", "guven", "gecikme_ms"])
            w.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), event, label, conf, lat])

    # ---- tuslar ----
    def mark_fa(self):
        lab, p = self.last_trigger if self.last_trigger else ("?", 0.0)
        self.fa_marks.append((time.strftime("%H:%M:%S"), lab, p))
        self.log("yanlis_kabul", lab, f"{p:.2f}", "")
        self.refresh_counters()

    def undo_fa(self):
        if self.fa_marks:
            t, lab, p = self.fa_marks.pop()
            self.log("yanlis_kabul_geri_alindi", lab, f"{p:.2f}", "")
            self.refresh_counters()

    def reset(self):
        self.counts = {c: 0 for c in self.commands}
        self.fa_marks.clear(); self.lat.clear(); self.trials.clear(); self.unplanned = 0
        self.log("sifirla", "", "", "")
        self.refresh_counters()

    # ---- prova: 1/2/3 komut, 0 sessiz ----
    def start_trial(self, expected):
        if self.trial: return
        dur = 6.0 if expected == "bos" else 4.0
        self.trial = {"beklenen": expected, "bitis": time.perf_counter() + dur, "tetikler": []}
        self.lbl_big.config(text="SESSİZ" if expected == "bos" else expected.upper(), fg=AMBER)
        self.lbl_big_sub.config(text="sessiz kal..." if expected == "bos" else "şimdi söyle!", fg=AMBER)
        self.big_until = 0
        self.log("deneme_basla", expected, "", "")

    def cancel_trial(self):
        if self.trial:
            self.trial = None; self.log("deneme_iptal", "", "", "")
            self.lbl_big.config(text="—", fg=MUTED); self.lbl_big_sub.config(text="dinleniyor", fg=MUTED)
        elif self.trials:
            exp, res = self.trials.pop(); self.log("deneme_geri_alindi", exp, res, "")
        self.refresh_counters()

    def finish_trial(self):
        t = self.trial; self.trial = None
        exp, trg = t["beklenen"], t["tetikler"]
        if exp == "bos":
            res = "yanlis_kabul" if trg else "temiz"
        elif any(l == exp for l, _ in trg): res = "dogru"
        elif trg: res = "yanlis_kelime"
        else: res = "kacirdi"
        self.trials.append((exp, res))
        self.log("deneme_sonuc", exp, res, ",".join(f"{l}:{p:.2f}" for l, p in trg))
        good = res in ("dogru", "temiz")
        self.lbl_big.config(text={"dogru": "✓ DOĞRU", "temiz": "✓ TEMİZ", "kacirdi": "✗ KAÇIRDI",
                                  "yanlis_kelime": "✗ YANLIŞ KELİME", "yanlis_kabul": "✗ YANLIŞ KABUL"}[res],
                            fg=GREEN if good else RED)
        self.lbl_big_sub.config(text="sonraki denemeye hazır", fg=MUTED)
        self.big_until = time.perf_counter() + 1.5
        self.refresh_counters()

    def trial_summary(self):
        lines = []
        for c in self.commands:
            r = [x for e, x in self.trials if e == c]
            if r: lines.append(f"{c}: {r.count('dogru')}/{len(r)} doğru   (kaçırdı {r.count('kacirdi')}, yanlış kelime {r.count('yanlis_kelime')})")
        r = [x for e, x in self.trials if e == "bos"]
        if r: lines.append(f"sessiz: {r.count('yanlis_kabul')} yanlış kabul / {len(r)} deneme")
        return lines

    def refresh_counters(self):
        self.lbl_counts.config(text="   ".join(f"{c}: {n}" for c, n in self.counts.items()))
        n = len(self.fa_marks)
        self.lbl_fa.config(text=f"Yanlış kabul: {n}", fg=RED if n > 2 else FG)
        if self.lat:
            last, mean, mx = self.lat[-1], float(np.mean(self.lat)), max(self.lat)
            self.lbl_lat.config(text=f"Gecikme  son {last:.0f} ms · ort {mean:.0f} ms · en yüksek {mx:.0f} ms"
                                     f"{'   (>1 sn!)' if mx > LATENCY_LIMIT_MS else ''}",
                                fg=RED if mx > LATENCY_LIMIT_MS else FG)
        else:
            self.lbl_lat.config(text="Gecikme  —", fg=MUTED)
        ok = []
        for l in self.trial_summary(): ok.append(l)
        if self.unplanned: ok.append(f"denemesiz tetik: {self.unplanned}")
        self.lbl_trial.config(text="\n".join(ok) if ok else "1/2/3 ya da 0'a bas, sonra söyle / sessiz kal")
        self.lst.delete(0, "end")
        for t, lab, p in reversed(self.fa_marks[-6:]):
            self.lst.insert("end", f"{t}   {lab}   ({p:.2f})")

    # ---- olay dongusu ----
    def poll(self):
        frame = None
        try:
            while True:
                kind, *data = self.q.get_nowait()
                if kind == "frame": frame = data
                elif kind == "trigger": self.on_trigger(*data)
                elif kind == "near": self.on_near(*data)
        except queue.Empty:
            pass
        if frame: self.draw_live(*frame)
        if self.near_ep and time.perf_counter() - self.near_ep[3] > 0.5:   # eşik altı deneme bitti: tek satır yaz
            lab, peak, thr, _ = self.near_ep; self.near_ep = None
            self.log("esik_alti", lab, f"{peak:.2f}", "")
            self.lbl_big_sub.config(text=f"eşik altında kaldı: {lab} {peak:.2f} (eşik {thr:.2f})", fg=AMBER)
            self.big_until = time.perf_counter() + 1.5
        if self.trial and time.perf_counter() > self.trial["bitis"]: self.finish_trial()
        if self.big_until and time.perf_counter() > self.big_until:
            self.big_until = 0
            self.lbl_big.config(text="—", fg=MUTED); self.lbl_big_sub.config(text="dinleniyor", fg=MUTED)
        self.root.after(30, self.poll)

    def on_near(self, label, p, thr):
        now = time.perf_counter()
        if self.near_ep and self.near_ep[0] == label:
            self.near_ep = (label, max(self.near_ep[1], p), thr, now)
        else:
            self.near_ep = (label, p, thr, now)

    def on_trigger(self, label, p, t_block):
        self.near_ep = None
        self.lbl_big.config(text=label.upper(), fg=GREEN)
        self.root.update_idletasks()                      # ekrana ciz
        ms = (time.perf_counter() - t_block) * 1000       # son ses blogunun gelisinden ekrana
        self.lbl_big_sub.config(text=f"guven {p:.2f}  ·  gecikme {ms:.0f} ms", fg=FG)
        self.big_until = time.perf_counter() + 1.5
        self.last_trigger = (label, p)
        if self.trial: self.trial["tetikler"].append((label, p))
        else: self.unplanned += 1
        self.lat.append(ms)
        self.counts[label] = self.counts.get(label, 0) + 1
        self.log("tetik", label, f"{p:.2f}", f"{ms:.0f}")
        self.refresh_counters()

    def draw_live(self, label, p, rms):
        rms = max(rms, -90.0)
        w = self.cv_conf.winfo_width()
        self.cv_conf.delete("all")
        self.cv_conf.create_rectangle(0, 0, int(w * p), 22, fill=BAR, width=0)
        self.cv_conf.create_line(int(w * self.threshold), 0, int(w * self.threshold), 22, fill=AMBER, width=2)
        self.lbl_live.config(text=f"{label}  {p:.2f}")
        w2 = self.cv_lvl.winfo_width()
        self.cv_lvl.delete("all")
        norm = lambda d: min(1.0, max(0.0, (d + 90) / 80))        # -90..-10 dBFS
        self.cv_lvl.create_rectangle(0, 0, int(w2 * norm(rms)), 22, fill=GREEN if rms > self.gate else MUTED, width=0)
        self.cv_lvl.create_line(int(w2 * norm(self.gate)), 0, int(w2 * norm(self.gate)), 22, fill=AMBER, width=2)
        self.lbl_lvl.config(text=f"{rms:.0f} dBFS")


def start_audio(args, det, lock, new_block):
    """Mikrofon (veya wav) -> Detector. Donus: kapatma fonksiyonu."""
    if args.wav:
        import soundfile as sf
        from scipy.signal import resample_poly
        x, sr = sf.read(args.wav, dtype="float32")
        if x.ndim > 1: x = x.mean(axis=1)
        if sr != SR: x = resample_poly(x, SR, sr).astype(np.float32)
        x = np.concatenate([np.zeros(2 * SR, np.float32), x, np.zeros(2 * SR, np.float32)])
        stop = threading.Event()
        def feed():
            while not stop.is_set():
                for i in range(0, len(x) - STEP + 1, STEP):
                    if stop.is_set(): return
                    with lock: det.push(x[i:i + STEP])
                    new_block.set(); time.sleep(STEP / SR)        # gercek zamanli akis
        threading.Thread(target=feed, daemon=True).start()
        return stop.set
    import sounddevice as sd
    def cb(indata, frames, t, status):
        with lock: det.push(indata[:, 0].astype(np.float32) / 32768.0)
        new_block.set()
    stream = sd.InputStream(samplerate=SR, channels=1, dtype="int16", blocksize=STEP,
                            device=args.device, callback=cb)
    stream.start()
    return lambda: (stream.stop(), stream.close())


def main():
    ap = argparse.ArgumentParser()
    add_backend_args(ap)
    ap.add_argument("--device", default=None, help="mikrofon: numara ya da ad parcasi (ornek: \"Mikrofon Dizisi\")")
    ap.add_argument("--wav", help="mikrofon yerine bu wav dosyasini dongude cal (test)")
    ap.add_argument("--commands", help="virgulle ayrilmis komutlar (varsayilan: modele gore)")
    ap.add_argument("--threshold", type=float, default=None, help="tum siniflar icin tek esik; verilmezse modelin kendi esikleri (Turkce) ya da 0.8")
    ap.add_argument("--gate", type=float, default=-65.0, help="bu RMS dBFS altini sessiz say")
    ap.add_argument("--smooth", type=int, default=3, help="son kac pencerenin ortalamasi alinsin (1 = yumusatma yok)")
    ap.add_argument("--gain-db", type=float, default=0.0, help="kalibrasyondan gelen sabit kazanc (dB)")
    ap.add_argument("--dc", choices=["auto", "on", "off"], default="auto",
                    help="20 Hz DC giderme (A'nin egitim zinciri). auto: Turkce modelde acik, Ingilizcede kapali")
    ap.add_argument("--log", default="rehearsal_log.csv")
    here = Path(__file__).resolve().parent
    cfg_path = here / "demo_config.json"
    if cfg_path.exists():                                   # varsayilanlar ayar dosyasindan; arguman uzerine yazar
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        ap.set_defaults(**{k: v for k, v in cfg.items() if v is not None})
    args = ap.parse_args()
    if args.wav:
        args.model = args.model or "kws_ref_model.tflite"
        mic_name = "wav " + os.path.basename(args.wav)
    else:
        import sounddevice as sd
        args.device, mic_name = resolve_device(args.device, sd)
        mic_name = "mikrofon: " + mic_name
    log_path = Path(args.log) if Path(args.log).is_absolute() else here / args.log

    clf, default_cmds = load_backend(args, here)
    commands = (args.commands or default_cmds).split(",")
    dc = args.dc == "on" or (args.dc == "auto" and bool(args.bundle))
    det = Detector(clf, commands, args.threshold, args.gate, gain_db=args.gain_db, dc_remove=dc, smooth=args.smooth)
    clf.predict_window(np.random.default_rng(0).normal(0, .05, SR).astype(np.float32))   # isinma (ilk cagri yavas)

    root = tk.Tk()
    app = App(root, commands, args.threshold if args.threshold is not None else 0.8, args.gate, str(log_path), mic_name)
    lock, new_block, running = threading.Lock(), threading.Event(), threading.Event()
    running.set()

    def worker():
        while running.is_set():
            if not new_block.wait(0.5): continue
            new_block.clear()
            with lock:
                label, p, trig, rms, _ = det.step()
                t_block = det.t_block
            app.q.put(("frame", label, p, rms))
            if trig: app.q.put(("trigger", trig, p, t_block))
            elif det.near: app.q.put(("near",) + det.near)

    close_audio = start_audio(args, det, lock, new_block)
    threading.Thread(target=worker, daemon=True).start()

    def quit_():
        for l in app.trial_summary(): app.log("ozet", l, "", "")
        running.clear(); close_audio(); root.destroy()
    root.bind("<<Quit>>", lambda e: quit_())
    root.protocol("WM_DELETE_WINDOW", quit_)
    root.mainloop()


if __name__ == "__main__":
    main()
