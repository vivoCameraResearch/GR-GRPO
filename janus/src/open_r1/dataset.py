import bisect
import json
from torch.utils.data import Dataset


class MultiHPSPromptDataset(Dataset):
    """
    把多个难度切分的 HPS 数据文件读入内存，形成一个"全局索引空间"的 map-style Dataset。
    与 MultiGenevalPromptDataset 类似，但支持 JSON 数组格式（level_X.json 是标准 JSON 数组）。
    同时记录每个文件的 start offset / length / label，供 WeightedSingleFileBatchSampler 使用。
    """
    def __init__(self, dataset_configs):
        # dataset_configs: [{"path": "...level_0.json", "label": "level_0"}, ...]
        self.labels = []
        self.file_starts = []   # 每个文件在全局索引中的起始 offset
        self.file_lens = []     # 每个文件长度
        self.prompts_by_file = []
        self.metas_by_file = []

        start = 0
        for cfg in dataset_configs:
            path = cfg["path"]
            label = cfg["label"]
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            # 兼容 JSON 数组与 jsonl（若为 list 直接使用）
            if isinstance(data, dict):
                metas = [data]
            else:
                metas = list(data)
            prompts = [m["prompt"] for m in metas]

            # 加载时写入标签，避免 __getitem__ 里 mutate 共享 dict
            metas = [dict(m, dataset_source=label) for m in metas]

            self.labels.append(label)
            self.file_starts.append(start)
            self.file_lens.append(len(prompts))
            self.prompts_by_file.append(prompts)
            self.metas_by_file.append(metas)

            start += len(prompts)

        self.total_len = start

    def __len__(self):
        return self.total_len

    def __getitem__(self, idx):
        fid = bisect.bisect_right(self.file_starts, idx) - 1
        local_idx = idx - self.file_starts[fid]

        prompt = self.prompts_by_file[fid][local_idx]
        meta = self.metas_by_file[fid][local_idx]

        return {
            "prompt": [
                {"role": "User", "content": prompt},
                {"role": "Assistant", "content": ""},
            ],
            "raw_prompt": prompt,
            "meta_datas": meta,
        }


class MultiGenevalPromptDataset(Dataset):
    """
    把多个 jsonl 读入内存，形成一个“全局索引空间”的 map-style Dataset。
    同时记录每个文件的 start offset / length / label，供 BatchSampler 使用。
    """
    def __init__(self, dataset_configs):
        # dataset_configs: [{"path": "...jsonl", "label": "acc0"}, ...]
        self.labels = []
        self.file_starts = []   # 每个文件在全局索引中的起始 offset
        self.file_lens = []     # 每个文件长度
        self.prompts_by_file = []
        self.metas_by_file = []

        start = 0
        for cfg in dataset_configs:
            path = cfg["path"]
            label = cfg["label"]
            with open(path, "r", encoding="utf-8") as f:
                metas = [json.loads(line) for line in f]
            prompts = [m["prompt"] for m in metas]

            # 建议：在加载时就写入标签，避免 __getitem__ 里 mutate 共享 dict
            metas = [dict(m, dataset_source=label) for m in metas]

            self.labels.append(label)
            self.file_starts.append(start)
            self.file_lens.append(len(prompts))
            self.prompts_by_file.append(prompts)
            self.metas_by_file.append(metas)

            start += len(prompts)

        self.total_len = start

    def __len__(self):
        return self.total_len

    def __getitem__(self, idx):
        # 找 idx 属于哪个文件
        fid = bisect.bisect_right(self.file_starts, idx) - 1
        local_idx = idx - self.file_starts[fid]

        prompt = self.prompts_by_file[fid][local_idx]
        meta = self.metas_by_file[fid][local_idx]

        return {
            "prompt": [
                {"role": "User", "content": prompt},
                {"role": "Assistant", "content": ""},
            ],
            "raw_prompt": prompt,
            "meta_datas": meta,
        }