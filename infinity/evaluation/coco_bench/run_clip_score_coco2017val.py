import os


import json
import torch

# torch.cuda.set_device(0)
import torch.nn.functional as F
from tqdm import tqdm
from PIL import Image
from torch.utils.data import Dataset, DataLoader


# ===========================================================
# 🔹 Dataset 定义（根据文件名匹配 caption）
# ===========================================================
class CLIPDataset(Dataset):
    def __init__(self, img_folder, ann_id_to_caption, preprocess, resize_size=256):
        self.img_folder = img_folder
        self.ann_id_to_caption = ann_id_to_caption
        self.preprocess = preprocess
        self.resize_size = resize_size

        # 仅保留文件夹中存在的图片
        self.img_files = sorted([os.path.join(img_folder, f) for f in os.listdir(img_folder) if f.lower().endswith(".jpg")])
        print(f"找到 {len(self.img_files)} 张图片。")

        # 检查是否都能匹配 caption
        unmatched = []
        self.valid_entries = []
        for path in self.img_files:
            filename = os.path.basename(path)
            try:
                # 文件名形如 "139_382074.jpg"
                image_id_str, ann_id_str = filename.replace(".jpg", "").split("_")
                ann_id = int(ann_id_str)
                caption = ann_id_to_caption.get(ann_id, None)
                if caption is None:
                    unmatched.append(filename)
                else:
                    self.valid_entries.append((path, caption))
            except Exception as e:
                print(f"⚠️ 文件名格式错误: {filename}, 错误: {e}")

        if unmatched:
            print(f"⚠️ 有 {len(unmatched)} 张图片在 JSON 中找不到 caption，例如 {unmatched[:3]}")
        print(f"有效样本数: {len(self.valid_entries)}")

    def __len__(self):
        return len(self.valid_entries)

    def __getitem__(self, idx):
        img_path, caption = self.valid_entries[idx]
        try:
            img = Image.open(img_path).convert("RGB")
            img = img.resize((self.resize_size, self.resize_size), Image.LANCZOS)
            img_tensor = self.preprocess(img)
        except Exception as e:
            print(f"❌ 无法读取图像 {img_path}: {e}")
            img_tensor = torch.zeros(3, self.resize_size, self.resize_size)
        return img_tensor, caption, os.path.basename(img_path)


@torch.no_grad()
def compute_clip_score_from_coco2017(
    img_folder, json_file, output_dir, clip_model="ViT-B/32", device="cuda", batch_size=64, resize_size=256, cache_dir=None, num_workers=8
):
    """
    根据生成图片的文件名 ({image_id}_{ann_id}.jpg) 从 JSON 找 caption，
    计算 CLIP score。
    """
    import clip as openai_clip

    # =============================
    # 🧱 设置模型缓存目录
    # =============================
    if cache_dir is not None:
        os.makedirs(cache_dir, exist_ok=True)
        os.environ["TORCH_HOME"] = cache_dir
        os.environ["HF_HOME"] = cache_dir
        os.environ["TRANSFORMERS_CACHE"] = cache_dir
        os.environ["XDG_CACHE_HOME"] = cache_dir

    # =============================
    # 🧠 加载 CLIP 模型
    # =============================
    if clip_model == "ViT-B/32":
        model, preprocess = openai_clip.load("ViT-B/32", device=device, download_root=cache_dir)
    elif clip_model == "ViT-G/14":
        import open_clip

        model, _, preprocess = open_clip.create_model_and_transforms("ViT-g-14", pretrained="laion2b_s12b_b42k", cache_dir=cache_dir)
        model = model.to(device).float()
    else:
        raise ValueError(f"Unsupported clip_model: {clip_model}")
    model.eval()

    # =============================
    # 📖 读取 JSON captions
    # =============================
    print(f"读取 JSON 文件: {json_file}")
    with open(json_file, "r") as f:
        coco = json.load(f)
    annotations = coco["annotations"]
    print(f"共读取 {len(annotations)} 条 annotation")

    # 构建 ann_id → caption 映射
    ann_id_to_caption = {ann["id"]: ann["caption"] for ann in annotations}
    print(f"映射建立完成，共 {len(ann_id_to_caption)} 条。")

    # =============================
    # 📦 构建 Dataset & DataLoader
    # =============================
    dataset = CLIPDataset(img_folder, ann_id_to_caption, preprocess, resize_size)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    # =============================
    # 💾 输出路径准备
    # =============================
    os.makedirs(output_dir, exist_ok=True)
    detailed_txt = os.path.join(output_dir, "clip_score_val2017_all.txt")
    avg_txt = os.path.join(output_dir, "clip_score_val2017_avg.txt")

    all_sims = []

    # =============================
    # 🚀 批量计算
    # =============================
    with open(detailed_txt, "w") as f:
        f.write("image_name\tclip_similarity\n")

        for imgs, captions, img_names in tqdm(loader, desc="Computing CLIP score"):
            imgs = imgs.to(device, non_blocking=True)
            texts_token = openai_clip.tokenize(captions, truncate=True).to(device)

            img_embs = model.encode_image(imgs)
            txt_embs = model.encode_text(texts_token)

            sims = F.cosine_similarity(img_embs, txt_embs, dim=1)
            sims_list = sims.detach().cpu().tolist()

            for name, sim in zip(img_names, sims_list):
                f.write(f"{name}\t{sim:.6f}\n")
                all_sims.append(sim)

    # =============================
    # 📊 保存平均值
    # =============================
    avg_score = sum(all_sims) / len(all_sims)
    with open(avg_txt, "w") as f:
        f.write(f"{avg_score:.6f}\n")

    print(f"\n✨ 平均 CLIP score: {avg_score:.6f}")
    print(f"🔹 每样本结果文件: {detailed_txt}")
    print(f"🔹 平均结果文件:   {avg_txt}")

    return avg_score


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="CLIP Score (ViT-B/32) on COCO2017-5K generations named {image_id}_{ann_id}.jpg")
    p.add_argument("--img_folder", required=True)
    p.add_argument("--json_file", required=True, help="annotations/captions_val2017.json")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--cache_dir", default=None)
    p.add_argument("--batch_size", type=int, default=256)
    a = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    compute_clip_score_from_coco2017(img_folder=a.img_folder, json_file=a.json_file, output_dir=a.output_dir, clip_model="ViT-B/32",
                                     device=device, batch_size=a.batch_size, resize_size=256, cache_dir=a.cache_dir, num_workers=8)
