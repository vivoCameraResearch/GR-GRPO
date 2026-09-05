import io
import os
import pickle
import requests
from PIL import Image


class HPSv2:
    def __init__(self, args):
        # 允许用环境变量覆盖，方便多机/多端口
        self.url = getattr(args, "hps_url", None) or os.environ.get("HPS_REWARD_URL", "http://127.0.0.1:18087")
        self.timeout = float(os.environ.get("HPS_REWARD_TIMEOUT", "120"))
        self.batch_size = int(os.environ.get("HPS_REWARD_BATCH", "8"))

    @property
    def __name__(self):
        return "HPSv2"

    # Trainer 会调用它；客户端不需要加载任何模型，直接 no-op
    def load_to_device(self, load_device):
        return

    def __call__(self, prompts, images, good_image, num_generations, geneval_meta_data=None, **kwargs):
        # images: list[PIL.Image], prompts: list[str], len一致
        assert len(prompts) == len(images), f"len(prompts)={len(prompts)} != len(images)={len(images)}"

        results = []
        bs = self.batch_size
        for i in range(0, len(images), bs):
            batch_images = images[i : i + bs]
            batch_prompts = prompts[i : i + bs]

            jpeg_data = []
            for im in batch_images:
                if not isinstance(im, Image.Image):
                    raise TypeError(f"Expected PIL.Image, got {type(im)}")
                buf = io.BytesIO()
                im.save(buf, format="JPEG", quality=95)
                jpeg_data.append(buf.getvalue())

            payload = {
                "images": jpeg_data,
                "prompts": batch_prompts,
            }
            data_bytes = pickle.dumps(payload)

            resp = requests.post(self.url, data=data_bytes, timeout=self.timeout)
            resp.raise_for_status()
            out = pickle.loads(resp.content)
            print(out)

            # 兼容返回结构：优先 rewards，其次 scores
            if "rewards" in out:
                results.extend(out["rewards"])
            elif "scores" in out:
                results.extend(out["scores"])
            else:
                raise RuntimeError(f"Bad response keys: {list(out.keys())}")

        return results
