import os
from PIL import Image
from torchvision.datasets import ImageFolder
from torch.utils.data import Dataset
from transformers import Blip2Processor

# 可选：把 WordNet ID 映射成简短英文，没有也能跑
IMAGENET_WNID_TO_WORD = {
    "n01440764": "tench",
    "n01443537": "goldfish",
    "n01484850": "great white shark",
    "n01491361": "tiger shark",
    "n01494475": "hammerhead",
    "n01496331": "electric ray",
    "n01498041": "stingray",
    # …… 按需补全，或者直接不用
}

class ImageNetCaptionDataset(Dataset):
    """
    无需任何 json 标签文件。
    继承 ImageFolder，利用 folder 名称(=synset)做 caption。
    返回格式：
        {
          'pixel_values': tensor,          # 预处理后的图像
          'input_ids': tensor,             # tokenized text
          'attention_mask': tensor,
          'labels': tensor                 # 与 input_ids 相同，用于 LM
        }
    """
    def __init__(self,
                 root: str,
                 processor: Blip2Processor,
                 max_length: int = 32,
                 prompt_template: str = "Describe this image.\n{}",
                 use_wnid_to_word: bool = True):
        """
        root             : ImageNet 根目录，下面全是 nXXXXXXXX/xxx.JPEG
        processor        : Blip2Processor
        max_length       : tokenizer 最大长度
        prompt_template  : 可以带 {} 占位符，后面填 caption
        use_wnid_to_word : 是否把 nXXXXXXXX 映射成简短英文，否则直接用 synset 当 caption
        """
        self.processor = processor
        self.max_length = max_length
        self.prompt_template = prompt_template
        self.use_wnid_to_word = use_wnid_to_word

        # 直接用 ImageFolder 扫描
        self.dataset = ImageFolder(root=root)

    def __len__(self):
        return len(self.dataset)

    def _synset_to_caption(self, wnid: str) -> str:
        if self.use_wnid_to_word and wnid in IMAGENET_WNID_TO_WORD:
            return IMAGENET_WNID_TO_WORD[wnid]
        #  fallback：把下划线变空格，也能用
        return wnid.replace("_", " ")

    def __getitem__(self, idx):
        image, class_idx = self.dataset[idx]          # image 已经是 PIL
        wnid = self.dataset.classes[class_idx]        # nXXXXXXXX
        caption = self._synset_to_caption(wnid)
        text = self.prompt_template.format(caption)

        # 统一用 processor 做预处理
        encoding = self.processor(
            images=image,
            text=text,
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt"
        )
        # 去掉 batch 维
        for k in encoding:
            encoding[k] = encoding[k].squeeze(0)
        encoding["labels"] = encoding["input_ids"].clone()
        return encoding