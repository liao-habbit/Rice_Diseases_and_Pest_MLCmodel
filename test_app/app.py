import gradio as gr
import storage as storage
from inference import predict
from model_registry import CLASS_NAMES, MODEL_CONFIGS
from pathlib import Path
from PIL import Image, ImageOps

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

def list_folder(files):
    paths = sorted(p for p in (files or []) if Path(p).suffix.lower() in EXTS)
    choices = [(f"{i}. {Path(p).name}", p) for i, p in enumerate(paths, 1)]
    first = paths[0] if paths else None
    return gr.update(choices=choices, value=first), paths

def load_image(path):
    if not path:
        return None
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert("RGB")

def next_image(current, paths):
    if not paths:
        raise gr.Error("請先上傳資料夾")
    i = paths.index(current) + 1 if current in paths else 0
    if i >= len(paths):
        gr.Info("已經是最後一張")
        return current
    return paths[i]

N = len(CLASS_NAMES)
def reset():
    return ([None, None, None, [], "", gr.update(value=[]), ""]
            + [gr.update(visible=False)] * N   # 各類別區塊
            + [None] * N * 4)                  # 影像、正確與否、CAM 評估

def run(image, model_name, threshold):
    if image is None:
        raise gr.Error("請先上傳影像")
    view, overlays, scores, picked = predict(image, model_name, threshold)
    cams = {name: img for name, (img, _) in zip(picked, overlays)}
    rid = storage.create_record(
        model_name, image, [(n, scores[n], cams[n]) for n in picked])

    info = (f"偵測到：{'、'.join(picked)}（門檻值 {threshold:.2f}）" if picked
            else "### 尚未偵測到病蟲害")
    shown = {n: scores[n] for n in picked} or "沒有類別達到門檻值"
    return (
        [view, shown, rid, picked, info, gr.update(value=[]), ""]
        + [gr.update(visible=n in cams) for n in CLASS_NAMES]
        + [image if n in cams else None for n in CLASS_NAMES]
        + [cams.get(n) for n in CLASS_NAMES]
        + [None] * N * 2
    )
def auto_run(image, model_name, threshold):
    if image is None:
        return reset()
    return run(image, model_name, threshold)

def submit(rid, picked, missed, note, *answers):
    if not rid:
        raise gr.Error("請先執行辨識")
    if set(missed) & set(picked):
        raise gr.Error("「漏掉的類別」不應包含已預測的標籤")

    results = {}
    for i, name in enumerate(CLASS_NAMES):
        if name in picked:
            is_correct, cam_eval = answers[i], answers[N + i]
            if not is_correct or not cam_eval:
                raise gr.Error(f"請完成「{name}」的兩項評估")
            results[name] = (is_correct, cam_eval)

    storage.save_feedback(rid, results, missed, note)
    gr.Info("已儲存評估結果")

with gr.Blocks(title="病蟲害影像辨識") as demo:
    gr.Markdown("# 水稻病蟲害影像辨識系統")
    record_id = gr.State()
    picked_state = gr.State([])

    with gr.Tab("辨識與評估"):
        with gr.Accordion("📁 批次上傳（多張影像或資料夾）", open=False):
            with gr.Row():
                    multi = gr.File(file_count="multiple", file_types=["image"],
                                    label="上傳多張影像", height=200)
                    folder = gr.File(file_count="directory",
                                    label="上傳資料夾", height=200)

        with gr.Row():
            file_list = gr.Dropdown(choices=[], value=None, label="已上傳的影像")
            next_btn = gr.Button("下一張")
        paths_state = gr.State([])

        with gr.Row():
            image = gr.Image(type="pil", label="上傳影像", height=400)
            with gr.Column():
                model_name = gr.Dropdown(list(MODEL_CONFIGS),
                                         value=next(iter(MODEL_CONFIGS)),
                                         label="選擇模型")
                threshold = gr.Slider(0.05, 0.95, value=0.5, step=0.05,
                                      label="判定門檻值")
                run_btn = gr.Button("開始辨識", variant="primary")
                label = gr.Label(label="各類別機率", num_top_classes=5)
        view = gr.Image(label="原始影像（模型實際輸入）", visible=False)
        info = gr.Markdown()

        boxes, originals, images, corrects, cam_evals = [], [], [], [], []
        for name in CLASS_NAMES:
            with gr.Column(visible=False) as box:
                gr.Markdown(f"### {name}")
                with gr.Row(equal_height=True, elem_classes="zoom-pair"):
                    originals.append(gr.Image(label="原始影像", height=450))
                    images.append(gr.Image(label=f"Grad-CAM：{name}", height=450))
                corrects.append(gr.Radio(["預測正確", "預測錯誤"],
                                         label="此標籤是否正確？"))
                cam_evals.append(gr.Radio(
                    ["有包含病徵", "部分包含", "未包含病徵", "無法判斷"],
                    label="熱區是否包含病徵？"))
            boxes.append(box)

        missed = gr.CheckboxGroup(CLASS_NAMES, label="模型漏掉的類別（沒有則不勾）")
        note = gr.Textbox(label="備註（選填）")
        submit_btn = gr.Button("送出評估")

    with gr.Tab("統計"):
        refresh = gr.Button("更新統計")
        table = gr.Dataframe()

    outputs = ([view, label, record_id, picked_state, info, missed, note]
               + boxes + originals + images + corrects + cam_evals)
    inputs = [image, model_name, threshold]

    run_btn.click(run, inputs, outputs)
    multi.upload(list_folder, multi, [file_list, paths_state])
    folder.upload(list_folder, folder, [file_list, paths_state])
    file_list.change(load_image, file_list, image)
    next_btn.click(next_image, [file_list, paths_state], file_list)

    image.change(reset, None, outputs).then(auto_run, inputs, outputs)
    model_name.change(reset, None, outputs).then(auto_run, inputs, outputs)
    threshold.release(reset, None, outputs).then(auto_run, inputs, outputs)

    submit_btn.click(submit, [record_id, picked_state, missed, note]
                     + corrects + cam_evals, None)
    refresh.click(storage.summary, None, table)

demo.launch(theme=gr.themes.Default(text_size=gr.themes.sizes.text_lg))