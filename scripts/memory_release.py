from __future__ import annotations

import time
import gc
import threading
import torch

from modules.script_callbacks import on_ui_settings
from modules.shared import opts, OptionInfo, state
from modules import scripts

import gradio as gr

# 可选：系统内存监控
try:
    import psutil
except ImportError:
    psutil = None

CHECK_INTERVAL = 5  # 后台守护线程检查间隔（秒）

# =========================
# 显存 & 系统内存工具
# =========================
def get_vram():
    if not torch.cuda.is_available():
        return 0, 0, 0
    device = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(device)
    used = torch.cuda.memory_allocated(device)
    reserved = torch.cuda.memory_reserved(device)
    total = props.total_memory
    return used, reserved, total

def get_ram_usage():
    if psutil is None:
        return 0
    return psutil.virtual_memory().percent

def format_gb(x):
    return x / 1024**3

# =========================
# 核心清理函数（force 模式）
# =========================
def full_cleanup(force=True):
    used_before, reserved_before, total = get_vram()
    ram_before = get_ram_usage()
    t0 = time.time()

    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
            if force:
                torch.cuda.synchronize()

        # Python 垃圾回收
        gc.collect()
        gc.collect()

        if force:
            for obj in gc.get_objects():
                try:
                    if torch.is_tensor(obj):
                        del obj
                except Exception:
                    pass
            gc.collect()

    except Exception as e:
        print(f"[MemDaemon] Cleanup Error: {e}")

    used_after, reserved_after, _ = get_vram()
    ram_after = get_ram_usage()

    # 日志
    print("\n[MemDaemon] ===== Cleanup Report =====")
    print(f"VRAM Before: {format_gb(used_before):.2f}G | After: {format_gb(used_after):.2f}G")
    print(f"VRAM Freed : {format_gb(used_before-used_after):.2f}G")
    if psutil:
        print(f"RAM Before : {ram_before:.1f}% | After: {ram_after:.1f}%")
    print(f"Mode       : {'FORCE' if force else 'SMART'}")
    print(f"Time       : {time.time()-t0:.2f}s")
    print("[MemDaemon] ===========================\n")

    return f"VRAM: {format_gb(used_after):.2f}/{format_gb(total):.2f}G | RAM: {ram_after:.1f}%"

# =========================
# 后台守护线程（可选）
# =========================
class MemoryDaemon:
    running = False

    @classmethod
    def start(cls):
        if cls.running:
            return
        cls.running = True
        threading.Thread(target=cls.loop, daemon=True).start()
        print("[MemDaemon] Started")

    @classmethod
    def loop(cls):
        while True:
            try:
                cls.tick()
            except Exception as e:
                print(f"[MemDaemon] Loop Error: {e}")
            time.sleep(CHECK_INTERVAL)

    @classmethod
    def tick(cls):
        # 正在生成中不清理
        if state.job != "":
            return

        used, reserved, total = get_vram()
        ram_usage = get_ram_usage()

        vram_percent = used/total*100 if total>0 else 0
        vram_threshold = getattr(opts,"memd_vram_threshold",75)
        ram_threshold = getattr(opts,"memd_ram_threshold",85)

        # 系统内存超高 → 强制清理
        if psutil and ram_usage > ram_threshold:
            print(f"[MemDaemon] RAM {ram_usage:.1f}% > {ram_threshold}% → FORCE CLEAN")
            full_cleanup(force=True)
            return

        # GPU显存策略
        if vram_percent > 90:
            print(f"[MemDaemon] VRAM {vram_percent:.1f}% → FORCE CLEAN")
            full_cleanup(force=True)
        elif vram_percent > vram_threshold:
            print(f"[MemDaemon] VRAM {vram_percent:.1f}% → SMART CLEAN")
            full_cleanup(force=False)

# =========================
# SD 插件，每次生成后都清理
# =========================
class MemDaemonUI(scripts.Script):
    def title(self):
        return "🧠 Memory Daemon (Auto Cleanup)"

    def show(self, is_img2img):
        return scripts.AlwaysVisible

    def ui(self, is_img2img):
        with gr.Accordion("🧠 Memory Daemon (Auto Cleanup)", open=False):
            info = gr.Markdown("Daemon Running...")

            with gr.Row():
                btn_refresh = gr.Button("🔄 Status")
                btn_force = gr.Button("💣 Force Clean")

            def status():
                used, _, total = get_vram()
                ram = get_ram_usage()
                return f"VRAM: {format_gb(used):.2f}/{format_gb(total):.2f}G | RAM: {ram:.1f}%"

            btn_refresh.click(fn=status, outputs=info)
            btn_force.click(fn=lambda: full_cleanup(force=True), outputs=info, queue=False)

    # ⚡ 核心，每次生成图片后都清理
    def postprocess(self, *args, **kwargs):
        threading.Thread(target=full_cleanup, kwargs={"force":True}).start()

# =========================
# 设置
# =========================
def on_settings():
    opts.add_option(
        "memd_vram_threshold",
        OptionInfo(75, "VRAM Threshold (%)", section=("system","System")),
    )
    opts.add_option(
        "memd_ram_threshold",
        OptionInfo(85, "RAM Threshold (%)", section=("system","System")),
    )

# 启动守护线程
def start_daemon():
    MemoryDaemon.start()

on_ui_settings(on_settings)
start_daemon()
