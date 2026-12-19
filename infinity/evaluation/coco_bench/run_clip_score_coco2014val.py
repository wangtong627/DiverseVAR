import os


import torch

# torch.cuda.set_device(0)
import torch.nn.functional as F
from tqdm import tqdm
from PIL import Image
from torch.utils.data import Dataset, DataLoader


# ===========================================================
# 🔹 Dataset 定义
# ===========================================================
class CLIPDataset(Dataset):
    def __init__(self, img_folder, captions, preprocess, resize_size=256):
        self.img_folder = img_folder
        self.captions = captions
        self.preprocess = preprocess
        self.resize_size = resize_size

    def __len__(self):
        return len(self.captions)

    def __getitem__(self, idx):
        img_path = os.path.join(self.img_folder, f"{idx+1:05d}.jpg")
        try:
            img = Image.open(img_path).convert("RGB")
            img = img.resize((self.resize_size, self.resize_size), Image.LANCZOS)
            img_tensor = self.preprocess(img)
        except Exception as e:
            print(f"❌ 无法读取图像 {img_path}: {e}")
            # 返回一个全 0 图像，避免中断
            img_tensor = torch.zeros(3, self.resize_size, self.resize_size)
        return img_tensor, self.captions[idx], os.path.basename(img_path)


@torch.no_grad()
def compute_clip_score_from_folder(
    img_folder, txt_file, output_dir, clip_model="ViT-B/32", device="cuda", batch_size=64, resize_size=256, cache_dir=None, num_workers=8
):
    """
    使用 DataLoader 异步加载图像，批量计算 CLIP Score。
    保存每个样本结果和平均值。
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
    # 📖 读取文本
    # =============================
    with open(txt_file, "r") as f:
        texts = [line.strip() for line in f.readlines() if line.strip()]
    print(f"读取到 {len(texts)} 条文本。")

    # =============================
    # 📦 构建 Dataset & DataLoader
    # =============================
    dataset = CLIPDataset(img_folder, texts, preprocess, resize_size)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    # =============================
    # 💾 输出路径准备
    # =============================
    os.makedirs(output_dir, exist_ok=True)
    detailed_txt = os.path.join(output_dir, "clip_score_val2014_all.txt")
    avg_txt = os.path.join(output_dir, "clip_score_val2014_avg.txt")

    all_sims = []

    # =============================
    # 🚀 批量计算（GPU 并行 + CPU 异步加载）
    # =============================
    with open(detailed_txt, "w") as f:
        f.write("image_name\tclip_similarity\n")

        for imgs, batch_texts, img_names in tqdm(loader, desc="Computing CLIP score"):
            imgs = imgs.to(device, non_blocking=True)
            texts_token = openai_clip.tokenize(batch_texts, truncate=True).to(device)

            img_embs = model.encode_image(imgs)
            txt_embs = model.encode_text(texts_token)

            sims = F.cosine_similarity(img_embs, txt_embs, dim=1)
            sims_list = sims.detach().cpu().tolist()

            # 写入每个样本的相似度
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
    p = argparse.ArgumentParser(description="CLIP Score (ViT-B/32) on COCO2014-30K generations: {idx:05d}.jpg <-> line idx of the caption file")
    p.add_argument("--img_folder", required=True)
    p.add_argument("--txt_file", required=True, help="captions_val2014.txt, one caption per line")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--cache_dir", default=None)
    p.add_argument("--batch_size", type=int, default=512)
    a = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    compute_clip_score_from_folder(img_folder=a.img_folder, txt_file=a.txt_file, output_dir=a.output_dir, clip_model="ViT-B/32",
                                   device=device, batch_size=a.batch_size, resize_size=256, cache_dir=a.cache_dir, num_workers=8)
