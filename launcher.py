"""Hand Slides start window (Thai, minimal)."""
import os
import subprocess
import sys
import threading
from tkinter import filedialog, messagebox

import customtkinter as ctk

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import faces  # noqa: E402
from common import CLF_PATH  # noqa: E402
from slides import SUPPORTED  # noqa: E402

PY = sys.executable.replace("pythonw.exe", "python.exe")
NO_WINDOW = 0x08000000 if os.name == "nt" else 0  # hide the black console window

BG, SURFACE, LINE = "#FAF8F4", "#FFFFFF", "#ECE7DD"
INK, SOFT, FAINT = "#141A2E", "#6B7085", "#A3A7B5"
ACCENT, ACCENT_HOVER = "#FF7A45", "#F2672F"
GREEN, RED = "#22A05B", "#E0453A"
THAI = "Leelawadee UI" if os.name == "nt" else "Tahoma"

GESTURES = [
    ("ชี้นิ้วไปทางขวา ค้างครู่เดียว", "หน้าถัดไป"),
    ("ชี้นิ้วไปทางซ้าย ค้างครู่เดียว", "หน้าก่อนหน้า"),
    ("ปัดมือซ้าย / ขวา (ถ้าเปิดไว้)", "หน้าถัดไป / ก่อนหน้า"),
    ("ชูนิ้วชี้ขึ้น", "เลเซอร์"),
    ("จีบนิ้วโป้งกับนิ้วชี้", "วาดบนสไลด์"),
    ("ชูสองนิ้ว ค้าง 1 วิ", "ลบรอยวาด"),
    ("กำมือ ค้าง 1 วิ", "จอดำ"),
    ("แบมือ ค้าง 1 วิ", "ล็อก / ปลดล็อก"),
    ("← →  ·  e  ·  q", "เปลี่ยนหน้า · บันทึก PDF · ออก"),
]


MAX_PRESENTERS = 10
GESTURE_KEYS = ["open", "point", "pinch", "two", "fist", "other"]
GOAL = 120  # samples per gesture per person (= press each key twice)


def font(size, weight="normal"):
    return ctk.CTkFont(family=THAI, size=size, weight=weight)


def quiet_button(master, text, command, **kw):
    return ctk.CTkButton(master, text=text, command=command, fg_color="transparent", hover_color=LINE,
                         text_color=SOFT, font=font(14), height=32, corner_radius=8, width=0, **kw)


class Dialog(ctk.CTkToplevel):
    """App-styled replacement for message boxes: title, message, optional text box, buttons.
    Enter = OK, Esc = cancel."""

    def __init__(self, master, title, message, ok="ตกลง", cancel=None, entry=False,
                 placeholder="", tone="accent", icon="✋"):
        super().__init__(master)
        self.result = None
        self.title(title)
        self.configure(fg_color=BG)
        self.resizable(False, False)
        self.transient(master)
        color = {"accent": ACCENT, "ok": GREEN, "warn": RED}[tone]

        body = ctk.CTkFrame(self, fg_color="transparent")
        body.pack(fill="both", expand=True, padx=30, pady=(26, 22))
        head = ctk.CTkFrame(body, fg_color="transparent")
        head.pack(fill="x")
        badge = ctk.CTkLabel(head, text=icon, width=44, height=44, corner_radius=22, fg_color=color,
                             text_color="#FFFFFF", font=ctk.CTkFont(family="Segoe UI Emoji", size=20))
        badge.pack(side="left")
        ctk.CTkLabel(head, text=title, font=font(20, "bold"), text_color=INK, anchor="w").pack(
            side="left", padx=14, fill="x", expand=True)
        ctk.CTkLabel(body, text=message, font=font(15), text_color=SOFT, justify="left", anchor="w",
                     wraplength=380).pack(fill="x", pady=(14, 0))
        self.entry = None
        if entry:
            self.entry = ctk.CTkEntry(body, height=46, corner_radius=12, font=font(17), border_color=LINE,
                                      fg_color=SURFACE, text_color=INK, placeholder_text=placeholder)
            self.entry.pack(fill="x", pady=(16, 0))
            self.error = ctk.CTkLabel(body, text="", font=font(12), text_color=RED, anchor="w")
            self.error.pack(fill="x")
        row = ctk.CTkFrame(body, fg_color="transparent")
        row.pack(fill="x", pady=(18, 0))
        ctk.CTkButton(row, text=ok, height=44, corner_radius=12, font=font(16, "bold"), fg_color=color,
                      hover_color=ACCENT_HOVER if tone == "accent" else color, text_color="#FFFFFF",
                      command=self._ok).pack(side="right", fill="x", expand=bool(not cancel))
        if cancel:
            ctk.CTkButton(row, text=cancel, height=44, width=110, corner_radius=12, font=font(15),
                          fg_color="transparent", hover_color=LINE, text_color=SOFT, border_width=1,
                          border_color=LINE, command=self._cancel).pack(side="right", padx=(0, 10))
        self.bind("<Return>", lambda e: self._ok())
        self.bind("<Escape>", lambda e: self._cancel())
        self.protocol("WM_DELETE_WINDOW", self._cancel)

        self.update_idletasks()   # centre over the parent window
        w, h = max(440, self.winfo_reqwidth()), self.winfo_reqheight()
        px = master.winfo_rootx() + (master.winfo_width() - w) // 2
        py = master.winfo_rooty() + (master.winfo_height() - h) // 3
        self.geometry(f"{w}x{h}+{max(0, px)}+{max(0, py)}")
        self.after(30, self._focus)

    def _focus(self):
        self.lift()
        self.grab_set()
        (self.entry or self).focus_force()

    def _ok(self):
        if self.entry is not None:
            text = self.entry.get().strip()
            if not text:
                self.error.configure(text="กรุณาใส่ชื่อก่อน")
                return
            self.result = text
        else:
            self.result = True
        self.destroy()

    def _cancel(self):
        self.result = None if self.entry is not None else False
        self.destroy()

    def get(self):
        self.wait_window()
        return self.result


def ask_text(master, title, message, placeholder="", ok="ยืนยัน"):
    return Dialog(master, title, message, ok=ok, cancel="ยกเลิก", entry=True, placeholder=placeholder,
                  icon="✏️").get()


def confirm(master, title, message, ok="ตกลง", cancel="ยกเลิก", tone="accent", icon="✋"):
    return bool(Dialog(master, title, message, ok=ok, cancel=cancel, tone=tone, icon=icon).get())


def info(master, title, message, tone="ok", icon="✓"):
    Dialog(master, title, message, ok="ตกลง", tone=tone, icon=icon).get()


class Launcher(ctk.CTk):
    def __init__(self):
        super().__init__()
        ctk.set_appearance_mode("light")
        self.title("Hand Slides")
        sw, sh = self.winfo_screenwidth(), self.winfo_screenheight()
        w, h = 600, min(720, sh - 80)
        self.geometry(f"{w}x{h}+{(sw - w) // 2}+{max(0, (sh - h) // 2 - 20)}")
        self.minsize(560, 640)
        self.configure(fg_color=BG)
        self.cam_index = None
        self.train_win = None
        self.public_rows = 0

        # ---------------- top bar: name + camera status
        top = ctk.CTkFrame(self, fg_color="transparent")
        top.pack(fill="x", padx=36, pady=(32, 0))
        ctk.CTkLabel(top, text="Hand Slides", font=font(26, "bold"), text_color=INK).pack(side="left")
        self.cam_label = ctk.CTkLabel(top, text="● กำลังหากล้อง", font=font(13), text_color=FAINT,
                                      cursor="hand2")
        self.cam_label.pack(side="right")
        self.cam_label.bind("<Button-1>", lambda e: self.detect_camera())
        ctk.CTkLabel(self, text="นำเสนอสไลด์ด้วยท่ามือ", font=font(15), text_color=SOFT).pack(
            anchor="w", padx=36)

        # ---------------- main action
        ctk.CTkButton(self, text="เปิดไฟล์สไลด์", height=64, corner_radius=16, font=font(19, "bold"),
                      fg_color=ACCENT, hover_color=ACCENT_HOVER, text_color="#FFFFFF",
                      command=self.open_file).pack(fill="x", padx=36, pady=(40, 8))
        ctk.CTkLabel(self, text="PDF · PowerPoint · Keynote · รูปภาพ", font=font(13),
                     text_color=FAINT).pack()

        ctk.CTkLabel(self, text="หรือ", font=font(13), text_color=FAINT).pack(pady=(22, 6))
        row = ctk.CTkFrame(self, fg_color=SURFACE, corner_radius=14, border_width=1, border_color=LINE)
        row.pack(fill="x", padx=36)
        self.link = ctk.CTkEntry(row, height=44, border_width=0, fg_color=SURFACE, font=font(14),
                                 text_color=INK, placeholder_text="วางลิงก์ Google Slides",
                                 placeholder_text_color=FAINT)
        self.link.pack(side="left", fill="x", expand=True, padx=(12, 0), pady=2)
        self.link.bind("<Return>", lambda e: self.open_link())
        ctk.CTkButton(row, text="→", width=44, height=36, corner_radius=10, font=font(18, "bold"),
                      fg_color=INK, hover_color="#2A3350", command=self.open_link).pack(side="right", padx=4)

        # ---------------- swipe sensitivity + quick gesture card
        card = ctk.CTkFrame(self, fg_color=SURFACE, corner_radius=16, border_width=1, border_color=LINE)
        card.pack(fill="x", padx=36, pady=(28, 0))
        head = ctk.CTkFrame(card, fg_color="transparent")
        head.pack(fill="x", padx=20, pady=(16, 4))
        ctk.CTkLabel(head, text="เปลี่ยนหน้าด้วย", font=font(15, "bold"), text_color=INK).pack(side="left")
        modes = {"point": "ชี้ค้าง", "swipe": "ปัดมือ", "both": "ทั้งคู่"}
        back = {v: k for k, v in modes.items()}
        current = faces.load_settings().get("nav_mode", "point")
        self.nav = ctk.CTkSegmentedButton(
            head, values=list(modes.values()), font=font(13), height=30, corner_radius=10,
            fg_color=LINE, selected_color=ACCENT, selected_hover_color=ACCENT_HOVER,
            unselected_color=LINE, unselected_hover_color="#E2DCD0", text_color=INK,
            command=lambda v: (faces.save_settings(nav_mode=back[v]), self.show_tips(back[v]),
                               self.set_status(f"เปลี่ยนหน้าด้วย: {v}")))
        self.nav.set(modes.get(current, "ชี้ค้าง"))
        self.nav.pack(side="right")
        self.nav_hint = ctk.CTkLabel(card, text="", font=font(12), text_color=FAINT, justify="left", anchor="w")
        self.nav_hint.pack(fill="x", padx=20)
        self.tips = ctk.CTkFrame(card, fg_color="transparent")
        self.tips.pack(fill="x", padx=20, pady=(12, 16))
        self.show_tips(current)

        # ---------------- footer
        foot = ctk.CTkFrame(self, fg_color="transparent")
        foot.pack(side="bottom", fill="x", padx=28, pady=(0, 20))
        quiet_button(foot, "ท่ามือ", self.show_gestures).pack(side="left")
        quiet_button(foot, "ฝึกโมเดล", self.show_training).pack(side="left", padx=4)
        quiet_button(foot, "โฟลเดอร์", self.open_folder).pack(side="left")
        self.status = ctk.CTkLabel(self, text="", font=font(12), text_color=FAINT, wraplength=440)
        self.status.pack(side="bottom", pady=(0, 6))

        self.detect_camera()

    def show_tips(self, mode):
        hints = {
            "point": "ชี้นิ้วไปด้านข้างค้างไว้ครู่เดียว · ไม่ต้องขยับเร็ว กล้องช้าก็ติด\n"
                     "ชี้ค้างต่อ = เลื่อนอีกหน้าทุก ~1 วิ · ชี้ขึ้นข้างบน = เลเซอร์",
            "swipe": "ปัดมือเร็ว ๆ ประมาณ 2 ฝ่ามือ · กล้องต้องลื่น (30 fps)\n"
                     "ความไวปรับระหว่างพรีเซนต์ได้ด้วยปุ่ม [ และ ]",
            "both": "ใช้ได้ทั้งชี้ค้างและปัดมือ\nความไวการปัดปรับได้ด้วยปุ่ม [ และ ]",
        }
        cards = {
            "point": [("→", "ชี้ขวาค้าง", "หน้าถัดไป"), ("←", "ชี้ซ้ายค้าง", "หน้าก่อน")],
            "swipe": [("←", "ปัดซ้าย", "หน้าถัดไป"), ("→", "ปัดขวา", "หน้าก่อน")],
            "both": [("→", "ชี้ขวา / ปัดซ้าย", "หน้าถัดไป"), ("←", "ชี้ซ้าย / ปัดขวา", "หน้าก่อน")],
        }[mode] + [("↑", "ชี้ขึ้น", "เลเซอร์"), ("✎", "จีบนิ้ว", "วาด")]
        self.nav_hint.configure(text=hints[mode])
        for w in self.tips.winfo_children():
            w.destroy()
        for i, (sym, move, what) in enumerate(cards):
            cell = ctk.CTkFrame(self.tips, fg_color=BG, corner_radius=12)
            cell.grid(row=0, column=i, sticky="nsew", padx=(0 if i == 0 else 8, 0))
            self.tips.grid_columnconfigure(i, weight=1, uniform="tip")
            ctk.CTkLabel(cell, text=sym, font=ctk.CTkFont(family="Segoe UI Symbol", size=22, weight="bold"),
                         text_color=ACCENT).pack(pady=(10, 0))
            ctk.CTkLabel(cell, text=move, font=font(13, "bold"), text_color=INK).pack(padx=4)
            ctk.CTkLabel(cell, text=what, font=font(12), text_color=SOFT).pack(pady=(0, 10))

    # ---------------------------------------------------------------- camera
    def detect_camera(self):
        self.cam_label.configure(text="● กำลังหากล้อง", text_color=FAINT)

        def worker():
            from camera import find_camera
            idx = find_camera()
            self.after(0, self.show_camera, idx)

        threading.Thread(target=worker, daemon=True).start()

    def show_camera(self, idx):
        self.cam_index = idx
        if idx is None:
            self.cam_label.configure(text="● ไม่พบกล้อง (คลิกเพื่อหาใหม่)", text_color=RED)
        else:
            self.cam_label.configure(text="● กล้องพร้อม", text_color=GREEN)

    def camera_arg(self, required=False):
        if self.cam_index is not None:
            return str(self.cam_index)
        if required:
            info(self, "ไม่พบกล้อง", "คอมนี้ไม่มีกล้อง หรือกล้องถูกโปรแกรมอื่นใช้อยู่ (Zoom, Teams, LINE)\n"
                 "ต่อเว็บแคม / ปิดโปรแกรมนั้น แล้วคลิกสถานะกล้องมุมขวาบนเพื่อหาใหม่", tone="warn", icon="!")
            return None
        if confirm(self, "ไม่พบกล้อง", "จะคุมด้วยมือไม่ได้\nเปิดสไลด์แบบใช้คีย์บอร์ด (← →) แทนไหม?",
                   ok="เปิดแบบคีย์บอร์ด", tone="warn", icon="!"):
            return "auto"
        return None

    # ---------------------------------------------------------------- running scripts
    def run(self, args, title, done=None):
        """Run a script in the background; its last line shows in the status bar
        (and the full output in the training window when it is open)."""
        self.set_status(title)

        def worker():
            proc = subprocess.Popen([PY, *args], cwd=HERE, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                                    errors="replace", creationflags=NO_WINDOW,
                                    env={**os.environ, "PYTHONIOENCODING": "utf-8"})
            lines = []
            for line in proc.stdout:
                if any(k in line for k in ("INFO:", "W0000", "WARNING: Logging", "FutureWarning",
                                           "warnings.warn", "XNNPACK")):
                    continue
                lines.append(line)
                self.after(0, self.log_line, line)
            code = proc.wait()
            if code != 0:
                msg = "".join(lines[-6:]) or "unknown error"
                self.after(0, lambda: info(self, "เกิดข้อผิดพลาด", msg[-600:], tone="warn", icon="!"))
            self.after(0, self.set_status, "")
            if done:
                self.after(0, done)

        threading.Thread(target=worker, daemon=True).start()

    def set_status(self, text):
        self.status.configure(text=text)

    def log_line(self, line):
        if line.strip():
            self.set_status(line.strip()[:90])
        if self.train_win is not None and self.train_win.winfo_exists():
            self.train_win.log(line)

    # ---------------------------------------------------------------- actions
    def open_file(self):
        path = filedialog.askopenfilename(
            title="เลือกไฟล์สไลด์",
            filetypes=[("Slides", " ".join("*" + e for e in SUPPORTED)), ("All files", "*.*")])
        if not path:
            return
        self.present(path, f"กำลังเปิด {os.path.basename(path)} …  (กด q เพื่อออก)")

    def open_link(self):
        url = self.link.get().strip()
        if "docs.google.com/presentation" not in url:
            info(self, "ลิงก์ไม่ถูกต้อง", "วางลิงก์ Google Slides\n(ตั้งแชร์เป็น 'ทุกคนที่มีลิงก์')",
                 tone="warn", icon="!")
            return
        self.present(url, "กำลังเปิด Google Slides …  (กด q เพื่อออก)")

    def present(self, source, title):
        """Slides chosen -> ask how many presenters, scan them one by one -> open the slides."""
        cam = self.camera_arg()
        if cam is None:
            return
        args = ["app.py", source, "--camera", cam]
        if self.cam_index is None:                  # keyboard only: nobody to recognise
            self.run(args + ["--anyone"], title)
            return
        PresenterSetup(self, lambda extra: self.run(args + extra, title))

    def open_folder(self):
        if os.name == "nt":
            os.startfile(HERE)
        else:
            subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", HERE])

    def show_gestures(self):
        win = ctk.CTkToplevel(self)
        win.title("ท่ามือ")
        win.configure(fg_color=BG)
        win.resizable(False, False)
        win.transient(self)
        ctk.CTkLabel(win, text="ท่ามือ", font=font(20, "bold"), text_color=INK).pack(
            anchor="w", padx=28, pady=(24, 10))
        grid = ctk.CTkFrame(win, fg_color="transparent")
        grid.pack(padx=28, pady=(0, 24), fill="x")
        for i, (pose, action) in enumerate(GESTURES):
            ctk.CTkLabel(grid, text=pose, font=font(14), text_color=SOFT, anchor="w").grid(
                row=i, column=0, sticky="w", pady=4)
            ctk.CTkLabel(grid, text=action, font=font(14, "bold"), text_color=INK, anchor="w").grid(
                row=i, column=1, sticky="w", padx=(28, 0), pady=4)
        win.after(50, win.lift)

    def show_training(self):
        if self.train_win is not None and self.train_win.winfo_exists():
            self.train_win.lift()
            return
        self.train_win = TrainingWindow(self)

class PresenterSetup(ctk.CTkToplevel):
    """Shown after choosing the slides: how many people present? Scan them one by one,
    then the slides open. Everyone scanned gets a name above their head and can control."""

    def __init__(self, app, start):
        super().__init__(app)
        self.app, self.start = app, start
        self.title("ผู้นำเสนอ")
        self.geometry("520x400")
        self.resizable(False, False)
        self.configure(fg_color=BG)
        self.transient(app)
        self.protocol("WM_DELETE_WINDOW", self.destroy)
        self.total, self.i, self.names = 0, 0, []

        ctk.CTkLabel(self, text="กลุ่มนี้พรีเซนต์กี่คน?", font=font(22, "bold"), text_color=INK).pack(
            anchor="w", padx=32, pady=(28, 0))
        ctk.CTkLabel(self, text="สแกนหน้าทีละคน แล้วใส่ชื่อ ชื่อจะขึ้นบนหัว\n"
                                "ทุกคนที่มีชื่อสั่งสไลด์ได้ คนอื่นสั่งไม่ได้",
                     font=font(14), text_color=SOFT, justify="left").pack(anchor="w", padx=32, pady=(4, 18))

        existing = faces.list_people()
        self.count = ctk.CTkSegmentedButton(
            self, values=[str(n) for n in range(1, MAX_PRESENTERS + 1)], font=font(15, "bold"), height=40,
            selected_color=ACCENT, selected_hover_color=ACCENT_HOVER, unselected_color=SURFACE,
            unselected_hover_color=LINE, text_color=INK, fg_color=LINE)
        self.count.set(str(min(MAX_PRESENTERS, len(existing) or 3)))
        self.count.pack(fill="x", padx=32)

        ctk.CTkButton(self, text="เริ่มสแกนหน้าทีละคน", height=50, corner_radius=14, font=font(17, "bold"),
                      fg_color=ACCENT, hover_color=ACCENT_HOVER, command=self.begin).pack(
            fill="x", padx=32, pady=(18, 8))
        if existing:   # same group as last time: no need to scan again
            ctk.CTkButton(self, text=f"ใช้คนเดิม ({len(existing)} คน): {', '.join(existing)}", height=40,
                          corner_radius=12, font=font(14), fg_color=SURFACE, hover_color=LINE,
                          border_width=1, border_color=LINE, text_color=INK,
                          command=lambda: self.finish(["--presenters-only"])).pack(fill="x", padx=32)
        quiet_button(self, "ข้าม (ใครในกล้องก็สั่งได้)", lambda: self.finish(["--anyone"])).pack(pady=(8, 0))
        self.progress = ctk.CTkLabel(self, text="", font=font(13), text_color=SOFT)
        self.progress.pack(pady=(6, 0))
        self.after(50, self.lift)
        self.after(80, self.focus_force)

    def finish(self, extra):
        self.destroy()
        self.start(extra)

    def begin(self):
        self.total, self.i, self.names = int(self.count.get()), 1, []
        for n in faces.list_people():          # a new group replaces the old one
            faces.delete_person(n)
        self.ask_next()

    def ask_next(self):
        if not self.winfo_exists():
            return
        if self.i > self.total:
            info(self, "พร้อมพรีเซนต์แล้ว", f"สแกนครบ {self.total} คน: {', '.join(self.names)}\n"
                 "กด ตกลง เพื่อเปิดสไลด์")
            self.finish(["--presenters-only"])
            return
        # 1) scan the face first ...
        if not confirm(self, f"สแกนหน้าคนที่ {self.i} จาก {self.total}",
                       "ให้คนนี้มองกล้องคนเดียว\nหันหน้าซ้าย-ขวาเล็กน้อย ประมาณ 3 วินาที",
                       ok="เริ่มสแกน", icon="📷"):
            self.progress.configure(text="หยุดสแกนแล้ว กดเริ่มใหม่ได้")
            return
        self.progress.configure(text=f"กำลังสแกนคนที่ {self.i} จาก {self.total} …")
        faces.drop_pending()

        def scanned():
            if not self.winfo_exists():
                return
            if not faces.has_pending():
                if confirm(self, "สแกนไม่สำเร็จ", f"สแกนคนที่ {self.i} ไม่สำเร็จ\nลองใหม่ไหม?",
                           ok="ลองใหม่", tone="warn", icon="!"):
                    self.ask_next()
                else:
                    self.progress.configure(text="หยุดสแกนแล้ว กดเริ่มใหม่ได้")
                return
            # 2) ... then ask who that was
            name = faces.safe_name(ask_text(self, "สแกนเสร็จแล้ว ✓",
                                            f"คนที่ {self.i} จาก {self.total}\nคนนี้ชื่ออะไร? (ชื่อจะขึ้นบนหัว)",
                                            placeholder="เช่น โต๋") or "")
            if not name:
                faces.drop_pending()
                self.progress.configure(text="ยกเลิกแล้ว กดเริ่มใหม่ได้")
                return
            faces.name_pending(name)
            self.names.append(name)
            self.i += 1
            self.ask_next()

        self.app.run(["faces_register.py", "--camera", str(self.app.cam_index)],
                     f"กำลังสแกนหน้าคนที่ {self.i} …", done=scanned)


class TrainingWindow(ctk.CTkToplevel):
    """Collect gesture data and train - data lives in MongoDB (hand_slides)."""

    def __init__(self, app):
        super().__init__(app)
        self.app = app
        self.title("ฝึกโมเดล")
        self.geometry("520x760")
        self.public_rows = 0
        self.configure(fg_color=BG)
        self.transient(app)

        ctk.CTkLabel(self, text="ฝึกโมเดลท่ามือ", font=font(20, "bold"), text_color=INK).pack(
            anchor="w", padx=28, pady=(24, 0))
        self.info = ctk.CTkLabel(self, text="กำลังโหลด…", font=font(13), text_color=SOFT, justify="left")
        self.info.pack(anchor="w", padx=28, pady=(4, 16))

        ctk.CTkLabel(self, text="1  เก็บข้อมูล", font=font(14, "bold"), text_color=INK).pack(anchor="w", padx=28)
        row = ctk.CTkFrame(self, fg_color="transparent")
        row.pack(fill="x", padx=28, pady=(6, 14))
        self.person = ctk.CTkEntry(row, height=40, corner_radius=10, font=font(14), border_color=LINE,
                                   fg_color=SURFACE, placeholder_text="ชื่อคนทำท่ามือ")
        self.person.pack(side="left", fill="x", expand=True)
        ctk.CTkButton(row, text="เริ่มเก็บ", width=96, height=40, corner_radius=10, font=font(14, "bold"),
                      fg_color=INK, hover_color="#2A3350", command=self.collect).pack(side="left", padx=(8, 0))

        # people who collected data (with a delete button each)
        self.people = ctk.CTkFrame(self, fg_color=SURFACE, corner_radius=12, border_width=1, border_color=LINE)
        self.people.pack(fill="x", padx=28, pady=(0, 16))

        ctk.CTkLabel(self, text="2  เทรนและเทียบ 5 วิธี", font=font(14, "bold"), text_color=INK).pack(
            anchor="w", padx=28)
        trow = ctk.CTkFrame(self, fg_color="transparent")
        trow.pack(fill="x", padx=28, pady=(6, 10))
        ctk.CTkButton(trow, text="เทรนโมเดล", height=40, corner_radius=10, font=font(14, "bold"),
                      fg_color=ACCENT, hover_color=ACCENT_HOVER, command=self.train).pack(
            side="left", fill="x", expand=True)
        ctk.CTkButton(trow, text="Confusion matrix", height=40, width=150, corner_radius=10, font=font(13),
                      fg_color="transparent", border_width=1, border_color=LINE, text_color=INK,
                      hover_color=LINE, command=self.open_matrix).pack(side="left", padx=(8, 0))

        # latest results (filled from MongoDB training_runs)
        self.results = ctk.CTkFrame(self, fg_color="transparent")
        self.results.pack(fill="x", padx=28)

        self.out = ctk.CTkTextbox(self, corner_radius=12, font=ctk.CTkFont(family="Consolas", size=12),
                                  fg_color=SURFACE, text_color=SOFT, border_width=1, border_color=LINE)
        self.out.pack(fill="both", expand=True, padx=28, pady=(10, 24))
        self.refresh()
        self.after(50, self.lift)

    def log(self, line):
        self.out.insert("end", line)
        self.out.see("end")

    def refresh(self):
        def worker():
            import db
            counts = db.count_by_label()
            people = db.count_by_person()
            run = db.last_training_run()
            store = db.backend()
            from public_data import summary
            self.public_rows = summary()["rows"]
            self.after(0, self.show_info, store, counts, people, run)
        threading.Thread(target=worker, daemon=True).start()

    def show_info(self, store, counts, people, run):
        if not self.winfo_exists():
            return
        total = sum(counts.values())
        model = ("โมเดลที่เทรนแล้ว (" + ", ".join(run.get("classes", [])) + ")"
                 if os.path.exists(CLF_PATH) and run else
                 "โมเดลที่เทรนแล้ว" if os.path.exists(CLF_PATH) else "กฎนับนิ้ว (ยังไม่ได้เทรน)")
        self.info.configure(text=f"เก็บที่  {store}\nข้อมูลของเรา  {total:,} ตัวอย่าง  ·  {len(people)} คน  ·  "
                                 f"{len(counts)} ท่า\nข้อมูลสาธารณะ  {self.public_rows:,} ตัวอย่าง (kinivi, 4 ท่า) "
                                 f"ใช้เทรนด้วยอัตโนมัติ\nตอนนี้ใช้  {model}")

        # people list: name, how many per gesture (goal: 120 per gesture), delete
        for w in self.people.winfo_children():
            w.destroy()
        if not people:
            ctk.CTkLabel(self.people, text="ยังไม่มีข้อมูล  ใส่ชื่อแล้วกด 'เริ่มเก็บ'", font=font(13),
                         text_color=FAINT).pack(padx=14, pady=10)
        for name, per in sorted(people.items()):
            row = ctk.CTkFrame(self.people, fg_color="transparent")
            row.pack(fill="x", padx=12, pady=4)
            n = sum(per.values())
            done = sum(1 for g in GESTURE_KEYS if per.get(g, 0) >= GOAL)
            ctk.CTkLabel(row, text=name, font=font(14, "bold"), text_color=INK, width=90,
                         anchor="w").pack(side="left")
            ctk.CTkLabel(row, text=f"{n:,} ตัวอย่าง · ครบเป้า {done}/6 ท่า", font=font(13),
                         text_color=GREEN if done == 6 else SOFT).pack(side="left")
            ctk.CTkButton(row, text="ลบ", width=44, height=26, corner_radius=8, font=font(12),
                          fg_color="transparent", text_color=RED, hover_color="#FBE4E2",
                          command=lambda p=name, k=n: self.delete(p, k)).pack(side="right")

        # latest training results
        for w in self.results.winfo_children():
            w.destroy()
        if run:
            ctk.CTkLabel(self.results, text=f"ผลล่าสุด  (ทดสอบกับ {run.get('test_on', '-')})",
                         font=font(13), text_color=SOFT).pack(anchor="w")
            for name, acc in sorted(run["accuracy"].items(), key=lambda kv: -kv[1]):
                r = ctk.CTkFrame(self.results, fg_color="transparent")
                r.pack(fill="x")
                best = name == run["best"]
                ctk.CTkLabel(r, text=name, font=font(13, "bold" if best else "normal"),
                             text_color=INK, width=190, anchor="w").pack(side="left")
                bar = ctk.CTkProgressBar(r, height=8, progress_color=ACCENT if best else FAINT,
                                         fg_color=LINE)
                bar.set(acc)
                bar.pack(side="left", fill="x", expand=True, padx=8)
                ctk.CTkLabel(r, text=f"{acc:.1%}", font=font(13), text_color=INK, width=56).pack(side="left")
            if run.get("verdict"):   # "is it trained enough?" from the learning curve
                ok = run["verdict"].startswith("พอแล้ว")
                v = ctk.CTkFrame(self.results, fg_color="#E6F4EC" if ok else "#FFF1EA", corner_radius=10)
                v.pack(fill="x", pady=(8, 0))
                ctk.CTkLabel(v, text=run["verdict"], font=font(13, "bold"), text_color=GREEN if ok else "#B5481C",
                             wraplength=400, justify="left").pack(side="left", padx=12, pady=8)
                if run.get("learning_curve"):
                    ctk.CTkButton(v, text="กราฟ", width=50, height=26, corner_radius=8, font=font(12),
                                  fg_color="transparent", text_color=INK, hover_color=LINE,
                                  command=lambda: self.open_image("learning_curve.png")).pack(side="right", padx=8)

    def delete(self, person, n):
        if confirm(self, "ลบข้อมูล", f"ลบข้อมูลท่ามือของ '{person}' ทั้งหมด {n:,} ตัวอย่าง?\n"
                   "ลบแล้วกู้คืนไม่ได้ ต้องเก็บใหม่", ok="ลบ", tone="warn", icon="!"):
            import db
            removed = db.delete_person(person)
            self.log(f"ลบข้อมูลของ {person} แล้ว {removed:,} ตัวอย่าง\n")
            self.refresh()

    def open_matrix(self):
        self.open_image("confusion_matrix.png")

    def open_image(self, name):
        path = os.path.join(HERE, name)
        if not os.path.exists(path):
            info(self, "ยังไม่มีรูป", f"กด 'เทรนโมเดล' ก่อน แล้วจะได้รูป {name}", tone="accent", icon="i")
            return
        if os.name == "nt":
            os.startfile(path)
        else:
            subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", path])

    def collect(self):
        name = self.person.get().strip() or ask_text(self, "ใครจะทำท่ามือ?", "ใส่ชื่อคนที่จะเก็บข้อมูล",
                                                     placeholder="เช่น โต๋")
        if not name:
            return
        cam = self.app.camera_arg(required=True)
        if cam is None:
            return
        if not confirm(self, f"เก็บข้อมูลของ {name}",
                       "หน้าจอจะบอกท่าทีละท่า นับ 3-2-1 แล้วอัดให้เอง ไม่ต้องกดปุ่ม\n"
                       "6 ท่า × 2 รอบ (รอบสองใช้อีกมือ) ใช้เวลาประมาณ 2 นาที\n"
                       "ระหว่างอัดขยับ/หมุนมือเล็กน้อย · SPACE = พัก · ESC = จบ",
                       ok="เริ่มเก็บข้อมูล", icon="✋"):
            return
        self.app.run(["collect.py", "--person", name, "--camera", cam], f"เก็บข้อมูลท่ามือของ {name} …",
                     done=self.refresh)

    def train(self):
        self.out.delete("1.0", "end")
        self.app.run(["train.py"], "กำลังเทรน …", done=self.refresh)


if __name__ == "__main__":
    Launcher().mainloop()
