from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import ToTensor
import random
from utils.degradation import downscale


class DIV2KDataset(Dataset):
    
    def __init__(self, split = "Train"):

        # dataset folders
        data_dir = Path(__file__).resolve().parents[2] / "Data"

        # image paths
        self.hr_images = sorted((data_dir / split / "HR").glob("*.png"))
        self.lr_images = sorted((data_dir / split / "LR_X8").glob("*.png"))

        self.transform = ToTensor()

    def __len__(self):
        return len(self.hr_images)

    def __getitem__(self, index):

        # load LR and HR images that correspond to each other
        lr = Image.open(self.lr_images[index]).convert("RGB")
        hr = Image.open(self.hr_images[index]).convert("RGB")

        # match x8 scaling factor
        width, height = lr.size
        hr = hr.crop((0, 0, width * 8, height * 8))

        # convert to tensors
        lr = self.transform(lr)
        hr = self.transform(hr)

        return lr, hr


# DIV2K training dataset using corresponding LR and HR patches
class DIV2KPatchDataset(DIV2KDataset):

    def __init__(self, patch_size = 32, super_res_factor = 8):
        super().__init__(split = "Train")

        self.patch_size = patch_size
        self.super_res_factor = super_res_factor

    def __getitem__(self, index):

        # load the original LR and HR image pair
        lr, hr = super().__getitem__(index)

        # further downscale the LR image for x16 training
        if self.super_res_factor == 16:
            lr, hr = downscale(lr, hr)

        # get LR image dimensions
        height, width = lr.shape[1:]

        # randomly select the starting position of the LR patch
        top = random.randint(0, height - self.patch_size)
        left = random.randint(0, width - self.patch_size)

        # extract the LR patch
        lr_patch = lr[
            :,
            top:top + self.patch_size,
            left:left + self.patch_size
        ]

        # calculate the corresponding HR patch position and size
        hr_top = top * self.super_res_factor
        hr_left = left * self.super_res_factor
        hr_patch_size = self.patch_size * self.super_res_factor

        # extract the corresponding HR patch
        hr_patch = hr[
            :,
            hr_top:hr_top + hr_patch_size,
            hr_left:hr_left + hr_patch_size
        ]

        return lr_patch, hr_patch