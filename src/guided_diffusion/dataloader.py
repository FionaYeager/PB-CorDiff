import os
import torch
import numpy as np
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image, ImageOps
from data import data_transforms
import cv2
import logging


class MyTrainData(Dataset):
    def __init__(self, root, train=True, img_scale=0.5, transform=True):
        self.train = train
        self.root = root
        self.images_folder_path = os.path.join(self.root, "imgs")
        self.masks_folder_path = os.path.join(self.root, "masks")
        self.pre_edges_folder_path = os.path.join(self.root, "edge")

        # 初始化日志
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)

        # 获取文件路径并确保匹配（按文件名排序，忽略扩展名）
        self.images_path_list = sorted(self.read_files_path(self.images_folder_path),
                                   key=lambda x: self.get_filename_without_ext(x))
        self.masks_path_list = sorted(self.read_files_path(self.masks_folder_path),
                                  key=lambda x: self.get_filename_without_ext(x))
        self.pre_edges_path_list = sorted(self.read_files_path(self.pre_edges_folder_path),
                                   key=lambda x: self.get_filename_without_ext(x))

        # 验证文件匹配（基于文件名，忽略扩展名）
        self.validate_file_pairs()

        self.scale = img_scale
        self.transform = transform

        # 定义转换
        self.image_transforms = transforms.Compose([
            transforms.ToPILImage(),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        self.mask_transforms = transforms.Compose([
            transforms.ToPILImage(),
            transforms.ToTensor()
        ])

    def __getitem__(self, index):
        try:
            image_path = self.images_path_list[index]
            mask_path = self.masks_path_list[index]
            pre_edge_path = self.pre_edges_path_list[index]

            # 使用更健壮的图像读取方式
            image = self.load_image(image_path)
            mask = self.load_mask(mask_path)
            pre_edge = self.load_mask(pre_edge_path)

            # 预处理
            if self.transform:
                image, mask, pre_edge = self.train_transform(image, mask, pre_edge)
            else:
                image, mask, pre_edge = self.val_transform(image, mask, pre_edge)

            return image, mask, pre_edge

        except Exception as e:
            self.logger.error(f"Error loading index {index}: {str(e)}")
            # 返回空数据或跳过
            return self.__getitem__((index + 1) % len(self))  # 跳过错误样本

    @staticmethod
    def get_filename_without_ext(path):
        """提取文件名（不含扩展名）"""
        return os.path.splitext(os.path.basename(path))[0]

    def load_image(self, path):
        """更健壮的图像加载方法"""
        try:
            # 先尝试用PIL打开
            img = Image.open(path).convert('RGB')
            img = img.resize((256, 256))
            return np.array(img)
        except:
            # 如果PIL失败，尝试用OpenCV
            try:
                img = cv2.imread(path)
                if img is None:
                    raise ValueError(f"OpenCV无法读取图像: {path}")
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                img = cv2.resize(img, (256, 256))
                return img
            except Exception as e:
                raise ValueError(f"无法读取图像 {path}: {str(e)}")

    def load_mask(self, path):
        """更健壮的掩码加载方法"""
        try:
            # 先尝试用PIL打开
            mask = Image.open(path).convert('L')
            mask = mask.resize((256, 256))
            return np.array(mask)
        except:
            # 如果PIL失败，尝试用OpenCV
            try:
                mask = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
                if mask is None:
                    raise ValueError(f"OpenCV无法读取掩码: {path}")
                mask = cv2.resize(mask, (256, 256))
                return mask
            except Exception as e:
                raise ValueError(f"无法读取掩码 {path}: {str(e)}")

    def validate_file_pairs(self):
        """验证图像、掩码和边缘图的文件名匹配（忽略扩展名）"""
        img_bases = [self.get_filename_without_ext(p) for p in self.images_path_list]
        mask_bases = [self.get_filename_without_ext(p) for p in self.masks_path_list]
        edge_bases = [self.get_filename_without_ext(p) for p in self.pre_edges_path_list]

        # 确保文件名匹配（忽略扩展名）
        for img, mask, edge in zip(img_bases, mask_bases, edge_bases):
            if not (img == mask == edge):
                self.logger.warning(f"文件名不匹配: {img}, {mask}, {edge}")

        if len(self.images_path_list) != len(self.masks_path_list) or \
                len(self.images_path_list) != len(self.pre_edges_path_list):
            self.logger.warning("文件数量不匹配!")

    def __len__(self):
        return min(len(self.images_path_list),
                   len(self.masks_path_list),
                   len(self.pre_edges_path_list))

    @classmethod
    def preprocess(cls, pil_img, scale):
        img_nd = np.array(pil_img)
        if len(img_nd.shape) == 2:
            img_nd = np.expand_dims(img_nd, axis=2)
        return img_nd

    def train_transform(self, image, mask, pre_edge):
        # 添加数据增强
        if np.random.random() > 0.5:
            image = np.fliplr(image).copy()
            mask = np.fliplr(mask).copy()
            pre_edge = np.fliplr(pre_edge).copy()

        if np.random.random() > 0.5:
            image = np.flipud(image).copy()
            mask = np.flipud(mask).copy()
            pre_edge = np.flipud(pre_edge).copy()

        image = self.image_transforms(image)
        mask = self.mask_transforms(mask)
        pre_edge = self.mask_transforms(pre_edge)

        return image, mask, pre_edge

    def val_transform(self, image, mask, pre_edge):
        image = self.image_transforms(image)
        mask = self.mask_transforms(mask)
        pre_edge = self.mask_transforms(pre_edge)
        return image, mask, pre_edge

    def read_files_path(self, folder_path):
        """读取文件夹中的文件路径，并过滤非图像文件"""
        valid_ext = ('.tif', '.tiff', '.png', '.jpg', '.jpeg','.bmp')
        files = [os.path.join(folder_path, f)
                 for f in os.listdir(folder_path)
                 if f.lower().endswith(valid_ext)]
        return files


