"""RTMDet-Nano 单手检测推理配置。

基础网络定义来自已安装的 MMDetection；此处只覆盖手部检测模型规模、类别数
和推理流水线，不包含任何手部训练数据集。
"""

_base_ = "mmdet::rtmdet/rtmdet_l_8xb32-300e_coco.py"

default_scope = "mmdet"
input_size = 320

model = dict(
    backbone=dict(
        deepen_factor=0.33,
        widen_factor=0.25,
        use_depthwise=True,
    ),
    neck=dict(
        in_channels=[64, 128, 256],
        out_channels=64,
        num_csp_blocks=1,
        use_depthwise=True,
    ),
    bbox_head=dict(
        in_channels=64,
        feat_channels=64,
        share_conv=False,
        exp_on_reg=False,
        use_depthwise=True,
        num_classes=1,
    ),
    test_cfg=dict(
        nms_pre=1000,
        min_bbox_size=0,
        score_thr=0.05,
        nms=dict(type="nms", iou_threshold=0.6),
        max_per_img=100,
    ),
)

test_pipeline = [
    dict(type="LoadImageFromFile"),
    dict(type="Resize", scale=(input_size, input_size), keep_ratio=True),
    dict(
        type="Pad",
        size=(input_size, input_size),
        pad_val=dict(img=(114, 114, 114)),
    ),
    dict(
        type="PackDetInputs",
        meta_keys=(
            "img_id",
            "img_path",
            "ori_shape",
            "img_shape",
            "scale_factor",
        ),
    ),
]

test_dataloader = dict(dataset=dict(pipeline=test_pipeline))
