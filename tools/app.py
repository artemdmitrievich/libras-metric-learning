"""Графический интерфейс Libras. Алгоритм распознавания работает в C."""
import queue
import sys
import threading
import tkinter as tk
from datetime import datetime
from pathlib import Path
from time import perf_counter
from tkinter import filedialog, ttk

from PIL import Image, ImageTk


ROOT = (Path(sys.executable).resolve().parent if getattr(sys, "frozen", False)
        else Path(__file__).resolve().parent.parent)
DEFAULT_MODEL = ROOT / "build" / "model.txt"
RECORD_SECONDS = 3.0
MAX_VIDEO_SECONDS = 15.0
REFERENCE_FPS = 30.0

BG = "#101923"
PANEL = "#192633"
PREVIEW = "#0B121B"
TEXT = "#F2F5F7"
MUTED = "#A5B5C4"
ACCENT = "#62D4BA"
BORDER = "#2D3D4D"


class CaptureWorker(threading.Thread):
    """Единственный поток, работающий с камерой, MediaPipe и C-моделью."""

    def __init__(self, source, model_path, mirror, swap_hands, landmarks,
                 events, previews):
        super().__init__(daemon=True)
        self.source = source
        self.model_path = model_path
        self.mirror = mirror
        self.swap_hands = swap_hands
        self.landmarks = landmarks
        self.events = events
        self.previews = previews
        self.stop_event = threading.Event()
        self.commands = queue.Queue()

    def emit(self, event, value=None):
        self.events.put((event, value))

    def stop(self):
        self.stop_event.set()

    def toggle(self):
        self.commands.put("toggle")

    def publish(self, image):
        try:
            self.previews.get_nowait()
        except queue.Empty:
            pass
        try:
            self.previews.put_nowait(image)
        except queue.Full:
            pass

    def recognize(self, model, frames, rows):
        from camera import recognize

        try:
            class_id, label = recognize(model, frames, rows)
        except (ValueError, RuntimeError) as error:
            self.emit("notice", str(error))
            return

        self.emit("result", (class_id, label))

    def run(self):
        capture = None
        try:
            import cv2
            import mediapipe as mp
            from camera import coordinates, open_camera
            from predict import LibrasModel

            if not hasattr(mp, "solutions"):
                raise RuntimeError("Нужен MediaPipe Holistic из requirements.txt")

            self.emit("status", "Загрузка модели…")
            path = str(self.model_path)
            if sys.platform == "win32":
                path = path.encode("mbcs")

            with LibrasModel(path) as model:
                if self.stop_event.is_set():
                    return

                video = isinstance(self.source, Path)
                self.emit("status", "Открытие видео…" if video else "Открытие камеры…")

                if video:
                    capture = cv2.VideoCapture(str(self.source))
                    first_frame = None
                else:
                    capture, first_frame = open_camera(cv2, self.source)

                if not capture.isOpened():
                    raise RuntimeError("Не удалось открыть выбранный источник")

                fps = capture.get(cv2.CAP_PROP_FPS)
                if video:
                    if not fps > 0 or not float(fps) < float("inf"):
                        raise ValueError("Не удалось определить FPS видео")
                    count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
                    if count > 0 and count / fps > MAX_VIDEO_SECONDS:
                        raise ValueError("Выбери короткое видео с одним жестом (до 15 секунд)")

                drawing = mp.solutions.drawing_utils
                holistic = mp.solutions.holistic
                frames, rows = [], []
                recording = video
                begin = perf_counter()
                frame_index = 0
                last_ms = -1.0

                with holistic.Holistic(
                    model_complexity=1, smooth_landmarks=True,
                    min_detection_confidence=0.5,
                    min_tracking_confidence=0.5,
                ) as detector:
                    self.emit("phase", "video" if video else "ready")

                    while not self.stop_event.is_set():
                        if not video:
                            try:
                                command = self.commands.get_nowait()
                            except queue.Empty:
                                command = None

                            if command == "toggle":
                                if recording:
                                    recording = False
                                    self.emit("phase", "ready")
                                    self.recognize(model, frames, rows)
                                    frames, rows = [], []
                                else:
                                    frames, rows = [], []
                                    begin = perf_counter()
                                    recording = True
                                    self.emit("phase", "recording")

                        if first_frame is not None:
                            ok, image = True, first_frame
                            first_frame = None
                        else:
                            ok, image = capture.read()

                        if not ok or image is None:
                            if video:
                                break
                            raise RuntimeError("Камера перестала выдавать кадры")

                        if video:
                            ms = capture.get(cv2.CAP_PROP_POS_MSEC)
                            if not ms >= 0 or not ms < float("inf") or ms <= last_ms:
                                ms = max(frame_index * 1000 / fps, last_ms + 1000 / fps)
                            if not frames:
                                begin = ms / 1000
                            last_ms = ms
                            timestamp = ms / 1000
                            frame_index += 1
                            if timestamp - begin > MAX_VIDEO_SECONDS:
                                raise ValueError("Видео длиннее 15 секунд")
                        else:
                            timestamp = perf_counter()

                        if self.mirror:
                            image = cv2.flip(image, 1)
                        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                        rgb.flags.writeable = False
                        result = detector.process(rgb)

                        if recording:
                            frames.append((timestamp - begin) * REFERENCE_FPS)
                            rows.append(coordinates(result, self.swap_hands))
                            if not video:
                                elapsed = timestamp - begin
                                self.emit("elapsed", elapsed)
                                if elapsed >= RECORD_SECONDS:
                                    recording = False
                                    self.emit("phase", "ready")
                                    self.recognize(model, frames, rows)
                                    frames, rows = [], []

                        if self.landmarks:
                            for hand in (result.left_hand_landmarks, result.right_hand_landmarks):
                                drawing.draw_landmarks(image, hand, holistic.HAND_CONNECTIONS)
                            drawing.draw_landmarks(image, result.pose_landmarks, holistic.POSE_CONNECTIONS)

                        preview = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
                        preview.thumbnail((1280, 900))
                        self.publish(preview)

                    if video and not self.stop_event.is_set():
                        if not rows:
                            raise ValueError("В видео нет кадров для распознавания")
                        self.recognize(model, frames, rows)

        except (Exception, SystemExit) as error:
            self.emit("error", str(error))
        finally:
            if capture is not None:
                capture.release()
            self.emit("done")


class LibrasApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Libras — распознавание жестов")
        self.root.geometry("1100x720")
        self.root.minsize(890, 600)
        self.root.configure(bg=BG)
        self.root.protocol("WM_DELETE_WINDOW", self.close)

        self.model_path = DEFAULT_MODEL
        self.model_name = tk.StringVar(value=self.model_path.name)
        self.camera_index = tk.StringVar(value="0")
        self.mirror = tk.BooleanVar(value=False)
        self.swap_hands = tk.BooleanVar(value=False)
        self.landmarks = tk.BooleanVar(value=True)
        self.status = tk.StringVar(value="Выбери камеру или видео с одним жестом")
        self.result = tk.StringVar(value="—")
        self.class_id = tk.StringVar(value="Результат появится после записи")
        self.record_text = tk.StringVar(value="Записать жест")
        self.elapsed = tk.StringVar(value="")

        self.worker = None
        self.events = queue.Queue()
        self.previews = queue.Queue(maxsize=1)
        self.photo = None
        self.phase = "idle"
        self.closing = False
        self.close_started = 0

        self.configure_styles()
        self.build_ui()
        self.root.bind("<space>", self.space)
        self.root.after(30, self.poll)

    def configure_styles(self):
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure("TButton", font=("Segoe UI", 10), padding=(12, 9),
                        background=PANEL, foreground=TEXT, bordercolor=BORDER)
        style.map("TButton", background=[("active", BORDER), ("disabled", BG)],
                  foreground=[("disabled", MUTED)])
        style.configure("Accent.TButton", font=("Segoe UI", 11, "bold"),
                        background=ACCENT, foreground="#0C241F", padding=(14, 11))
        style.map("Accent.TButton",
                  background=[("active", "#8AE5D2"), ("disabled", BORDER)],
                  foreground=[("disabled", MUTED)])
        style.configure("TCheckbutton", background=PANEL, foreground=TEXT,
                        font=("Segoe UI", 9))
        style.map("TCheckbutton", background=[("active", PANEL)],
                  foreground=[("disabled", MUTED)])
        style.configure("TSpinbox", fieldbackground=BG, foreground=TEXT,
                        arrowcolor=TEXT, background=PANEL)
        style.configure("Treeview", background=PANEL, fieldbackground=PANEL,
                        foreground=TEXT, rowheight=31,
                        font=("Segoe UI", 10), borderwidth=0)
        style.configure("Treeview.Heading", background=BORDER, foreground=TEXT,
                        font=("Segoe UI", 9, "bold"))
        style.map("Treeview", background=[("selected", BORDER)])

    def label(self, parent, text=None, variable=None, size=10, color=TEXT,
              bold=False, background=PANEL, **kwargs):
        return tk.Label(parent, text=text, textvariable=variable,
                        font=("Segoe UI", size, "bold" if bold else "normal"),
                        fg=color, bg=background, anchor="w", **kwargs)

    def build_ui(self):
        header = tk.Frame(self.root, bg=BG)
        header.pack(fill="x", padx=24, pady=(20, 16))
        self.label(header, "Libras", size=26, bold=True, background=BG).pack(side="left")
        self.label(header, "Бразильский жестовый язык", size=11,
                   color=MUTED, background=BG).pack(side="left", padx=18, pady=(8, 0))

        body = tk.Frame(self.root, bg=BG)
        body.pack(fill="both", expand=True, padx=24, pady=(0, 14))
        body.columnconfigure(0, weight=3, uniform="panels")
        body.columnconfigure(1, weight=2, uniform="panels")
        body.rowconfigure(0, weight=1)

        left = tk.Frame(body, bg=PANEL, highlightthickness=1, highlightbackground=BORDER)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
        left.columnconfigure(0, weight=1)
        left.rowconfigure(1, weight=1)

        source = tk.Frame(left, bg=PANEL)
        source.grid(row=0, column=0, sticky="ew", padx=16, pady=14)
        self.camera_button = ttk.Button(source, text="Камера", command=self.start_camera)
        self.camera_button.pack(side="left")
        self.video_button = ttk.Button(source, text="Открыть видео", command=self.open_video)
        self.video_button.pack(side="left", padx=7)
        self.stop_button = ttk.Button(source, text="Стоп", command=self.stop, state="disabled")
        self.stop_button.pack(side="left")
        self.label(source, "№", color=MUTED).pack(side="left", padx=(10, 4))
        self.spin = ttk.Spinbox(source, from_=0, to=15, width=3,
                                textvariable=self.camera_index)
        self.spin.pack(side="left")

        preview_box = tk.Frame(left, bg=PREVIEW)
        preview_box.grid(row=1, column=0, sticky="nsew", padx=16)
        preview_box.pack_propagate(False)
        self.preview = tk.Label(preview_box, text="Камера не запущена",
                                font=("Segoe UI", 15), bg=PREVIEW, fg=MUTED)
        self.preview.pack(fill="both", expand=True)

        controls = tk.Frame(left, bg=PANEL)
        controls.grid(row=2, column=0, sticky="ew", padx=16, pady=15)
        self.record_button = ttk.Button(controls, textvariable=self.record_text,
                                        style="Accent.TButton", command=self.toggle,
                                        state="disabled")
        self.record_button.pack(fill="x")
        self.label(controls, variable=self.elapsed, color=ACCENT, size=10).pack(fill="x", pady=(5, 0))
        options = tk.Frame(controls, bg=PANEL)
        options.pack(fill="x", pady=(3, 0))
        self.option_buttons = []
        for label, variable in (("Ключевые точки", self.landmarks),
                                ("Зеркало", self.mirror),
                                ("Поменять руки", self.swap_hands)):
            button = ttk.Checkbutton(options, text=label, variable=variable)
            button.pack(side="left", padx=(0, 11))
            self.option_buttons.append(button)
        self.label(controls, "Покажи лицо, плечи и кисти. Space — начать/закончить запись.",
                   size=9, color=MUTED, wraplength=480, justify="left").pack(fill="x", pady=(10, 0))

        right = tk.Frame(body, bg=PANEL, highlightthickness=1, highlightbackground=BORDER)
        right.grid(row=0, column=1, sticky="nsew")
        right.columnconfigure(0, weight=1)
        right.rowconfigure(6, weight=1)

        self.label(right, "Распознанный жест", size=12, bold=True).grid(
            row=0, column=0, sticky="ew", padx=20, pady=(20, 8))
        result_label = self.label(right, variable=self.result, size=24,
                                  color=ACCENT, bold=True, wraplength=340,
                                  justify="left")
        result_label.grid(row=1, column=0, sticky="ew", padx=20)
        result_label.bind("<Configure>", lambda event: result_label.configure(
            wraplength=max(100, event.width - 6)))
        self.label(right, variable=self.class_id, color=MUTED, size=10).grid(
            row=2, column=0, sticky="ew", padx=20, pady=(6, 18))
        tk.Frame(right, bg=BORDER, height=1).grid(row=3, column=0, sticky="ew", padx=20)

        model_frame = tk.Frame(right, bg=PANEL)
        model_frame.grid(row=4, column=0, sticky="ew", padx=20, pady=(16, 18))
        self.label(model_frame, "Модель", bold=True).pack(anchor="w")
        model_line = tk.Frame(model_frame, bg=PANEL)
        model_line.pack(fill="x", pady=(7, 0))
        self.label(model_line, variable=self.model_name, color=MUTED,
                   wraplength=180, justify="left").pack(side="left", fill="x", expand=True)
        self.model_button = ttk.Button(model_line, text="Выбрать", command=self.select_model)
        self.model_button.pack(side="right")

        self.label(right, "История", size=12, bold=True).grid(
            row=5, column=0, sticky="ew", padx=20, pady=(0, 10))
        history_frame = tk.Frame(right, bg=PANEL)
        history_frame.grid(row=6, column=0, sticky="nsew", padx=20, pady=(0, 20))
        self.history = ttk.Treeview(history_frame, columns=("time", "label"),
                                    show="headings", selectmode="browse", height=5)
        self.history.heading("time", text="Время")
        self.history.heading("label", text="Жест")
        self.history.column("time", width=70, minwidth=65, stretch=False)
        self.history.column("label", width=200, minwidth=100)
        self.history.pack(side="left", fill="both", expand=True)
        scrollbar = ttk.Scrollbar(history_frame, orient="vertical", command=self.history.yview)
        scrollbar.pack(side="right", fill="y")
        self.history.configure(yscrollcommand=scrollbar.set)

        status_bar = tk.Frame(self.root, bg=BG)
        status_bar.pack(fill="x", padx=24, pady=(0, 16))
        self.label(status_bar, variable=self.status, color=MUTED, background=BG,
                   wraplength=960, justify="left").pack(fill="x")

    def set_phase(self, phase):
        self.phase = phase
        busy = phase != "idle"
        for widget in [self.camera_button, self.video_button, self.model_button,
                       self.spin, *self.option_buttons]:
            widget.configure(state="disabled" if busy else "normal")
        self.stop_button.configure(state="normal" if busy else "disabled")
        self.record_button.configure(
            state="normal" if phase in ("ready", "recording") else "disabled")
        self.record_text.set("Завершить запись" if phase == "recording" else "Записать жест")
        if phase != "recording":
            self.elapsed.set("")
        if phase == "ready":
            self.status.set("Камера готова. Запиши один жест.")
        elif phase == "recording":
            self.status.set("Идёт запись жеста…")
        elif phase == "video":
            self.status.set("Распознавание видео…")

    def select_model(self):
        selected = filedialog.askopenfilename(
            title="Выбор модели", initialdir=self.model_path.parent,
            filetypes=[("Файл модели", "*.txt"), ("Все файлы", "*.*")])
        if selected:
            self.model_path = Path(selected)
            self.model_name.set(self.model_path.name)
            self.status.set("Новая модель будет загружена при запуске камеры или видео")

    def start_camera(self):
        try:
            index = int(self.camera_index.get())
            if index < 0:
                raise ValueError
        except ValueError:
            self.status.set("Укажи неотрицательный номер камеры")
            return
        self.start(index)

    def open_video(self):
        selected = filedialog.askopenfilename(
            title="Выбрать видео с одним жестом (до 15 секунд)",
            filetypes=[("Видео", "*.mp4 *.avi *.mov *.mkv *.webm"), ("Все файлы", "*.*")])
        if selected:
            self.start(Path(selected))

    def start(self, source):
        if self.worker is not None:
            return
        self.events = queue.Queue()
        self.previews = queue.Queue(maxsize=1)
        self.set_phase("starting")
        self.status.set("Подготовка…")
        self.preview.configure(image="", text="Подготовка источника…")
        self.photo = None
        self.worker = CaptureWorker(source, self.model_path, self.mirror.get(),
                                    self.swap_hands.get(), self.landmarks.get(),
                                    self.events, self.previews)
        self.worker.start()

    def toggle(self):
        if (self.worker is not None and self.phase in ("ready", "recording")
                and "disabled" not in self.record_button.state()):
            self.record_button.configure(state="disabled")
            self.worker.toggle()

    def space(self, event):
        if self.phase in ("ready", "recording"):
            self.toggle()
            return "break"

    def stop(self):
        if self.worker is not None:
            self.worker.stop()
            self.set_phase("stopping")
            self.status.set("Остановка…")

    def handle(self, event, value):
        if event == "status":
            self.status.set(value)
        elif event == "phase" and self.phase != "stopping":
            self.set_phase(value)
        elif event == "elapsed" and self.phase == "recording":
            self.elapsed.set(f"Запись: {min(value, RECORD_SECONDS):.1f} / {RECORD_SECONDS:.0f} с")
        elif event == "result":
            class_id, label = value
            self.result.set(label)
            self.class_id.set(class_id)
            self.history.insert("", "end", values=(datetime.now().strftime("%H:%M:%S"), label))
            self.history.yview_moveto(1)
            self.status.set("Жест распознан")
        elif event == "notice":
            self.status.set("Не удалось распознать: " + value)
        elif event == "error":
            self.status.set("Ошибка: " + value)
        elif event == "done":
            self.worker = None
            self.set_phase("idle")
            self.preview.configure(image="", text="Камера не запущена")
            self.photo = None
            if self.status.get() == "Остановка…":
                self.status.set("Запись остановлена")

    def poll(self):
        while True:
            try:
                self.handle(*self.events.get_nowait())
            except queue.Empty:
                break

        try:
            image = self.previews.get_nowait()
        except queue.Empty:
            image = None

        if image is not None and self.worker is not None:
            size = max(1, self.preview.winfo_width()), max(1, self.preview.winfo_height())
            image.thumbnail(size)
            self.photo = ImageTk.PhotoImage(image)
            self.preview.configure(image=self.photo, text="")

        if self.closing and (self.worker is None or perf_counter() - self.close_started > 4):
            self.root.destroy()
            return
        self.root.after(30, self.poll)

    def close(self):
        self.closing = True
        self.close_started = perf_counter()
        if self.worker is not None:
            self.stop()
        else:
            self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = LibrasApp(root)
    root.mainloop()
