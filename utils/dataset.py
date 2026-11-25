from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import ToTensor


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