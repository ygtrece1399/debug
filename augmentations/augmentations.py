import monai.transforms as transforms

def build_augmentations(train: bool = True) -> transforms.Compose:
    if train:
        train_transform = [
            transforms.RandSpatialCropSamplesd(
                keys=["image", "label"],
                roi_size=(96, 96, 96),
                num_samples=4,
                random_center=True,
                random_size=False,
            ),
            # 三轴翻转 (nnU-Net标配)
            transforms.RandFlipd(keys=["image", "label"], prob=0.50, spatial_axis=0),
            transforms.RandFlipd(keys=["image", "label"], prob=0.50, spatial_axis=1),
            transforms.RandFlipd(keys=["image", "label"], prob=0.50, spatial_axis=2),
            # 三轴旋转+缩放，一次插值
            transforms.RandAffined(
                keys=["image", "label"],
                prob=0.40,
                rotate_range=(0.52, 0.52, 0.52),
                scale_range=(0.15, 0.15, 0.15),
                mode=("bilinear", "nearest"),
                padding_mode="zeros",
            ),
            # 高斯噪声
            transforms.RandGaussianNoised(
                keys=["image"], prob=0.20, mean=0.0, std=0.10,
            ),
            # 高斯模糊
            transforms.RandGaussianSmoothd(
                keys=["image"], prob=0.20,
                sigma_x=(0.50, 1.15),
                sigma_y=(0.50, 1.15),
                sigma_z=(0.50, 1.15),
            ),
            # 亮度
            transforms.RandScaleIntensityd(keys=["image"], factors=0.30, prob=0.30),
            transforms.RandShiftIntensityd(keys=["image"], offsets=0.10, prob=0.30),
            # Gamma对比度
            transforms.RandAdjustContrastd(keys=["image"], prob=0.30, gamma=(0.65, 1.50)),
            # [BUG修复] dropout仅对image，不再破坏label；改为3D尺寸
            transforms.RandCoarseDropoutd(
                keys=["image"],
                holes=16,
                spatial_size=(8, 8, 8),
                fill_value=0,
                prob=0.30,
            ),
            # [BUG修复] Rand概率控制，不再100%注入伪影
            transforms.RandGibbsNoised(keys=["image"], prob=0.15, alpha=(0.0, 0.5)),
            transforms.EnsureTyped(keys=["image", "label"], track_meta=False),
        ]
        return transforms.Compose(train_transform)
    else:
        val_transform = [
            transforms.EnsureTyped(keys=["image", "label"], track_meta=False),
        ]
        return transforms.Compose(val_transform)
