"""
YOLOv8改进模块：CBAM注意力 + C2f_CBAM + WIoU损失
参考: CFIPC-YOLO (2025), HM-YOLO (2025), ESFF+HSAFF (2025)
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ==================== CBAM 注意力模块 ====================
class ChannelAttention(nn.Module):
    """通道注意力"""
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, 1, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        return self.sigmoid(avg_out + max_out)


class SpatialAttention(nn.Module):
    """空间注意力"""
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        return self.sigmoid(self.conv(torch.cat([avg_out, max_out], dim=1)))


class CBAM(nn.Module):
    """CBAM: Convolutional Block Attention Module (Woo et al., ECCV 2018)"""
    def __init__(self, channels, reduction=16, kernel_size=7):
        super().__init__()
        self.channel_attention = ChannelAttention(channels, reduction)
        self.spatial_attention = SpatialAttention(kernel_size)

    def forward(self, x):
        x = x * self.channel_attention(x)
        x = x * self.spatial_attention(x)
        return x


# ==================== 带CBAM的C2f模块 ====================
# 直接继承ultralytics原生Bottleneck和C2f，仅增加CBAM，确保权重兼容

class Bottleneck_CBAM(nn.Module):
    """Bottleneck with CBAM — 与ultralytics Bottleneck结构全兼容，额外加CBAM"""
    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):
        super().__init__()
        from ultralytics.nn.modules import Conv
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, k[0], 1)
        self.cv2 = Conv(c_, c2, k[1], 1, g=g)
        self.add = shortcut and c1 == c2
        self.cbam = CBAM(c2)

    def forward(self, x):
        out = self.cv2(self.cv1(x))
        out = self.cbam(out)
        return x + out if self.add else out


class C2f_CBAM(nn.Module):
    """C2f + CBAM — 与ultralytics C2f结构全兼容，每个Bottleneck后加CBAM，最后再加全局CBAM"""
    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5):
        super().__init__()
        from ultralytics.nn.modules import Conv
        self.c = int(c2 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)
        self.m = nn.ModuleList(
            Bottleneck_CBAM(self.c, self.c, shortcut, g, k=(3, 3), e=1.0)
            for _ in range(n)
        )
        self.cbam = CBAM(c2)

    def forward(self, x):
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cbam(self.cv2(torch.cat(y, 1)))


# ==================== WIoU 损失函数 ====================
def bbox_iou_wiou(box1, box2, eps=1e-7):
    """
    Wise-IoU v3 计算 (用于替换CIoU)
    参考: Tong et al., "Wise-IoU: Bounding Box Regression Loss with Dynamic Focusing Mechanism"

    box1, box2: (N, 4) in xyxy format
    Returns: WIoU similarity score (higher = better, like IoU, not loss)
    """
    # 坐标分解
    b1_x1, b1_y1, b1_x2, b1_y2 = box1.chunk(4, -1)
    b2_x1, b2_y1, b2_x2, b2_y2 = box2.chunk(4, -1)
    w1, h1 = b1_x2 - b1_x1, b1_y2 - b1_y1 + eps
    w2, h2 = b2_x2 - b2_x1, b2_y2 - b2_y1 + eps

    # 交集
    inter = (b1_x2.minimum(b2_x2) - b1_x1.maximum(b2_x1)).clamp_(0) * \
            (b1_y2.minimum(b2_y2) - b1_y1.maximum(b2_y1)).clamp_(0)
    union = w1 * h1 + w2 * h2 - inter + eps
    iou = inter / union

    # 最小闭包
    cw = b1_x2.maximum(b2_x2) - b1_x1.minimum(b2_x1)
    ch = b1_y2.maximum(b2_y2) - b1_y1.minimum(b2_y1)
    c2 = cw.pow(2) + ch.pow(2) + eps

    # 中心点距离
    rho2 = ((b2_x1 + b2_x2 - b1_x1 - b1_x2).pow(2) +
            (b2_y1 + b2_y2 - b1_y1 - b1_y2).pow(2)) / 4

    # WIoU v1: distance-attention
    r1 = torch.exp(rho2 / c2)

    # WIoU v3: dynamic non-monotonic attention
    beta = iou.detach() / (WIoUState.iou_mean + eps)
    r3 = beta / (torch.exp(beta - 1).detach() + eps)

    # 更新IoU均值 (exponential moving average)
    with torch.no_grad():
        WIoUState.iou_mean = (1 - 0.01) * WIoUState.iou_mean + 0.01 * iou.mean()

    # WIoU分数 = IoU × attention (higher = better)
    wiou = iou / (r1 * r3 + eps)
    return wiou.clamp(0, 1)


class WIoUState:
    """WIoU全局状态：维护IoU均值的EMA"""
    iou_mean = 1.0


def patch_wiou_loss():
    """
    将ultralytics BboxLoss的IoU计算替换为WIoU
    通过monkey-patch实现，无需修改ultralytics源码
    """
    from ultralytics.utils import loss as loss_module
    from ultralytics.utils.metrics import bbox2dist

    original_forward = loss_module.BboxLoss.forward

    def wiou_forward(self, pred_dist, pred_bboxes, anchor_points,
                     target_bboxes, target_scores, target_scores_sum, fg_mask, imgsz, stride):
        """使用WIoU替代CIoU的BboxLoss forward"""
        weight = target_scores.sum(-1)[fg_mask].unsqueeze(-1)

        # 用WIoU替代原来的 CIoU=True
        iou = bbox_iou_wiou(pred_bboxes[fg_mask], target_bboxes[fg_mask])
        loss_iou = ((1.0 - iou) * weight).sum() / target_scores_sum

        # DFL loss 保持不变
        if self.dfl_loss:
            target_ltrb = bbox2dist(anchor_points, target_bboxes, self.dfl_loss.reg_max - 1)
            loss_dfl = self.dfl_loss(
                pred_dist[fg_mask].view(-1, self.dfl_loss.reg_max), target_ltrb[fg_mask]
            ) * weight
            loss_dfl = loss_dfl.sum() / target_scores_sum
        else:
            target_ltrb = bbox2dist(anchor_points, target_bboxes)
            target_ltrb = target_ltrb * stride
            target_ltrb[..., 0::2] /= imgsz[1]
            target_ltrb[..., 1::2] /= imgsz[0]
            pred_dist_aligned = pred_dist * stride
            pred_dist_aligned[..., 0::2] /= imgsz[1]
            pred_dist_aligned[..., 1::2] /= imgsz[0]
            loss_dfl = (
                F.l1_loss(pred_dist_aligned[fg_mask], target_ltrb[fg_mask], reduction="none")
                .mean(-1, keepdim=True) * weight
            )
            loss_dfl = loss_dfl.sum() / target_scores_sum

        return loss_iou, loss_dfl

    loss_module.BboxLoss.forward = wiou_forward
    # 重置WIoU状态
    WIoUState.iou_mean = 1.0
    print("  [WIoU] BboxLoss patched: CIoU → WIoU v3")


# ==================== 注册模块到ultralytics ====================
def convert_c2f_to_cbam(model):
    """
    将模型中所有C2f层替换为C2f_CBAM，复制已有权重
    用于加载预训练模型后、训练前调用
    """
    from ultralytics.nn.modules import C2f as UltralyticsC2f

    layers = model.model.model
    converted = 0

    for i, layer in enumerate(layers):
        if isinstance(layer, UltralyticsC2f):
            c1 = layer.cv1.conv.in_channels
            c2 = layer.cv2.conv.out_channels
            n = len(layer.m)
            shortcut = any(getattr(b, 'add', False) for b in layer.m)

            new_layer = C2f_CBAM(c1, c2, n=n, shortcut=shortcut)

            # 复制C2f已有权重到C2f_CBAM (CBAM部分保持随机初始化)
            new_layer.cv1.load_state_dict(layer.cv1.state_dict())
            new_layer.cv2.load_state_dict(layer.cv2.state_dict())
            for old_b, new_b in zip(layer.m, new_layer.m):
                new_b.load_state_dict(old_b.state_dict(), strict=False)
            # 复制ultralytics元数据 (f, i, type等forward依赖的属性)
            for attr in ['f', 'i', 'type', 'np']:
                if hasattr(layer, attr):
                    setattr(new_layer, attr, getattr(layer, attr))
            # CBAM权重保持随机初始化

            layers[i] = new_layer
            converted += 1

    print(f"[convert] {converted} C2f layers → C2f_CBAM")
    return model


# ==================== 注册模块到ultralytics ====================
def register_custom_modules():
    """
    将自定义模块注入ultralytics命名空间。
    YAML解析时parse_model通过globals()查找模块名，
    需要注入到ultralytics.nn.tasks和ultralytics.nn.modules两个命名空间。
    """
    import ultralytics.nn.modules as mod
    import ultralytics.nn.tasks as tasks

    for target in [tasks, mod]:
        target.CBAM = CBAM
        target.C2f_CBAM = C2f_CBAM
        target.Bottleneck_CBAM = Bottleneck_CBAM

    print("[custom_modules] CBAM, C2f_CBAM registered")


if __name__ == "__main__":
    # 测试所有模块
    x = torch.randn(2, 64, 80, 80)
    cbam = CBAM(64)
    print(f"CBAM: {x.shape} -> {cbam(x).shape}")

    c2f = C2f_CBAM(64, 64, n=3, shortcut=True)
    print(f"C2f_CBAM: {x.shape} -> {c2f(x).shape}")

    # 测试WIoU
    pred = torch.tensor([[10.0, 10.0, 50.0, 50.0], [20.0, 20.0, 60.0, 60.0]])
    target = torch.tensor([[12.0, 12.0, 48.0, 48.0], [22.0, 22.0, 62.0, 62.0]])
    wiou = bbox_iou_wiou(pred, target)
    print(f"WIoU: {wiou.tolist()}")

    print("All modules OK")
